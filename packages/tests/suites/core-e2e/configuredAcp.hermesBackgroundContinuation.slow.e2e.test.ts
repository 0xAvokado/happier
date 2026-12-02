import { afterEach, describe, expect, it } from 'vitest';
import { randomBytes, randomUUID } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';

import { upsertEncryptedAccountSettingsV2 } from '../../src/testkit/accountSettings';
import { createTestAuth } from '../../src/testkit/auth';
import { seedCliAuthForServer } from '../../src/testkit/cliAuth';
import { writeCliSessionAttachFile } from '../../src/testkit/cliAttachFile';
import { stopDaemonFromHomeDir } from '../../src/testkit/daemon/daemon';
import { writeTestManifestForServer } from '../../src/testkit/manifestForServer';
import { decryptLegacyBase64, encryptLegacyBase64 } from '../../src/testkit/messageCrypto';
import { repoRootDir } from '../../src/testkit/paths';
import { enqueuePendingQueueV2 } from '../../src/testkit/pendingQueueV2';
import { ensureCliDistBuilt } from '../../src/testkit/process/cliDist';
import { startServerLight, type StartedServer } from '../../src/testkit/process/serverLight';
import { spawnLoggedProcess, type SpawnedProcess } from '../../src/testkit/process/spawnProcess';
import { createRunDirs } from '../../src/testkit/runDir';
import { createSessionWithCiphertexts, fetchAllMessages } from '../../src/testkit/sessions';
import { waitFor } from '../../src/testkit/timing';

const run = createRunDirs({ runLabel: 'core' });

/**
 * Replays `hermes acp` (hermes-agent v0.23.3) for a background `delegate_task`, with the captured timing: the call
 * completes with its dispatch handle, the prompt ends, and the delegation result arrives about 2 s later as a model
 * turn Hermes runs on its own, with no prompt in flight and no start or end frame. Every turn ends `usage_update`
 * then `config_option_update`, followed by `message.complete`'s unstreamed remainder and failed open calls.
 * The prompt's last word picks how the resumed turn arrives.
 */
const FAKE_HERMES_SOURCE = `
const { appendFileSync } = require('node:fs');
const eventsPath = process.env.FAKE_HERMES_EVENTS;
const log = (event) => appendFileSync(eventsPath, JSON.stringify({ ts: Date.now(), ...event }) + '\\n');
let buffer = '';
let message = 0;
let calls = 0;
let sessionId = null;
const send = (value) => process.stdout.write(JSON.stringify(value) + '\\n');
const ok = (id, result) => send({ jsonrpc: '2.0', id, result });
const notify = (update) => send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId, update } });
const usage = () => notify({ sessionUpdate: 'usage_update', size: 200000, used: 12000 });
const config = () => notify({ sessionUpdate: 'config_option_update', configOptions: [] });
const text = (value) => [{ type: 'content', content: { type: 'text', text: value } }];
const reply = (parts) => {
  const messageId = 'msg-' + ++message;
  for (const part of parts) notify({ sessionUpdate: 'agent_message_chunk', messageId, content: { type: 'text', text: part } });
};
const resumedTurn = {
  // Streamed reply, as captured from Hermes.
  streamed: () => { reply(['RESULT ', 'STREAMED']); usage(); config(); },
  // A provider that does not stream: the text arrives with message.complete, after the turn end.
  unstreamed: () => { usage(); config(); reply(['RESULT UNSTREAMED']); },
  // A guard blocks a command: message.complete fails it after the turn end.
  blocked: () => {
    notify({ sessionUpdate: 'tool_call', toolCallId: 'call_blocked', title: 'terminal: rm -rf build', kind: 'execute', content: text('$ rm -rf build'), locations: [] });
    usage();
    reply(['RESULT ', 'BLOCKED']);
    usage(); config();
    notify({ sessionUpdate: 'tool_call_update', toolCallId: 'call_blocked', kind: 'execute', status: 'failed',
      content: text('This tool call ended without a result (blocked, denied, or interrupted).') });
  },
  // Written right after the prompt response, faster than Hermes can produce it.
  immediate: () => { reply(['RESULT ', 'IMMEDIATE']); usage(); config(); },
};
process.stdin.on('data', (chunk) => {
  buffer += chunk.toString();
  const lines = buffer.split('\\n'); buffer = lines.pop() || '';
  for (const line of lines) {
    if (!line.trim()) continue;
    const request = JSON.parse(line);
    if (request.method === 'initialize') ok(request.id, {
      protocolVersion: 1, authMethods: [], agentInfo: { name: 'hermes-agent', version: '0.0.0' },
      agentCapabilities: { loadSession: true },
    });
    else if (request.method === 'session/new') { sessionId = 'hermes-' + Date.now(); ok(request.id, { sessionId }); }
    else if (request.method === 'session/prompt') {
      const words = request.params.prompt.map((block) => block.text ?? '').join('').trim().split(' ');
      const scenario = words[words.length - 1];
      log({ kind: 'prompt', scenario });
      if (!resumedTurn[scenario]) {
        reply(['PLAIN ', 'OK']);
        usage(); config();
        ok(request.id, { stopReason: 'end_turn' });
        continue;
      }
      const toolCallId = 'call_' + ++calls;
      notify({ sessionUpdate: 'tool_call', toolCallId, title: 'delegate_task: Reply with exactly the word PONG', kind: 'execute',
        content: text('Delegating task:\\nReply with exactly the word PONG'), locations: [] });
      notify({ sessionUpdate: 'tool_call_update', toolCallId, kind: 'execute', status: 'completed',
        content: text('{"status": "dispatched", "mode": "background", "count": 1, "delegation_id": "deleg_' + calls + '", "goals": ["Reply with exactly the word PONG"]}') });
      usage();
      reply(['DISPATCHED ', scenario.toUpperCase()]);
      usage(); config();
      ok(request.id, { stopReason: 'end_turn' });
      log({ kind: 'promptReturn', scenario });
      const deliver = () => { resumedTurn[scenario](); log({ kind: 'continuationSent', scenario }); };
      if (scenario === 'immediate') setImmediate(deliver);
      else setTimeout(deliver, 2003);
    } else if (request.id !== undefined) ok(request.id, {});
  }
});
`;

function treeContainsText(value: unknown, text: string): boolean {
  if (typeof value === 'string') return value.includes(text);
  if (!value || typeof value !== 'object') return false;
  return Object.values(value as Record<string, unknown>).some((child) => treeContainsText(child, text));
}

async function decryptedMessages(baseUrl: string, token: string, sessionId: string, secret: Uint8Array): Promise<unknown[]> {
  const rows = await fetchAllMessages(baseUrl, token, sessionId);
  return rows.flatMap((row) => {
    try {
      return [decryptLegacyBase64(row.content.c, secret)];
    } catch {
      return [];
    }
  });
}

describe('core e2e: configured Hermes ACP backend background delegation', () => {
  let server: StartedServer | null = null;
  let proc: SpawnedProcess | null = null;

  afterEach(async () => {
    await proc?.stop().catch(() => {});
    proc = null;
    await server?.stop();
    server = null;
  });

  it('shows each reply Hermes sends after its prompt ended and ends that turn before the next message', async () => {
    const testDir = run.testDir('configured-acp-hermes-background-continuation');
    const startedAt = new Date().toISOString();
    server = await startServerLight({ testDir, dbProvider: 'sqlite' });
    const auth = await createTestAuth(server.baseUrl);

    const cliHome = resolve(join(testDir, 'cli-home'));
    const workspaceDir = resolve(join(testDir, 'workspace'));
    await mkdir(cliHome, { recursive: true });
    await mkdir(workspaceDir, { recursive: true });
    const fakeHermesPath = resolve(join(testDir, 'fake-hermes-acp.cjs'));
    const fakeEventsPath = resolve(join(testDir, 'fake-hermes-events.jsonl'));
    await writeFile(fakeHermesPath, FAKE_HERMES_SOURCE, 'utf8');
    await writeFile(fakeEventsPath, '', 'utf8');

    const secret = Uint8Array.from(randomBytes(32));
    await seedCliAuthForServer({ cliHome, serverUrl: server.baseUrl, token: auth.token, secret });
    const now = Date.now();
    await upsertEncryptedAccountSettingsV2({
      baseUrl: server.baseUrl, token: auth.token, secret,
      settings: {
        acpCatalogSettingsV1: {
          v: 2,
          backends: [{
            id: 'hermes', name: 'hermes', title: 'Hermes', command: process.execPath, args: [fakeHermesPath],
            env: {}, transportProfile: 'generic',
            capabilities: {
              supportsLoadSession: false, supportsModes: 'unknown', supportsModels: 'unknown',
              supportsConfigOptions: 'unknown', promptImageSupport: 'unknown',
            },
            createdAt: now, updatedAt: now,
          }],
        },
      },
    });

    const { sessionId } = await createSessionWithCiphertexts({
      baseUrl: server.baseUrl,
      token: auth.token,
      tag: `e2e-configured-acp-hermes-${randomUUID()}`,
      metadataCiphertextBase64: encryptLegacyBase64({ path: workspaceDir, host: 'e2e', name: 'hermes', createdAt: now }, secret),
      agentStateCiphertextBase64: null,
    });
    const attachFile = await writeCliSessionAttachFile({ cliHome, sessionId, secret, encryptionVariant: 'legacy' });
    writeTestManifestForServer({
      testDir, server, startedAt, runId: run.runId, testName: 'configured-acp-hermes-background-continuation',
      sessionIds: [sessionId], env: {},
    });

    const cliDistEntrypoint = await ensureCliDistBuilt({ testDir, env: { ...process.env, CI: '1' } });
    proc = spawnLoggedProcess({
      command: process.execPath,
      args: [cliDistEntrypoint, 'acp-catalog', '--backend', 'hermes', '--existing-session', sessionId, '--started-by', 'terminal', '--happy-starting-mode', 'remote'],
      cwd: repoRootDir(),
      env: {
        ...process.env,
        CI: '1',
        HAPPIER_VARIANT: 'dev',
        HAPPIER_HOME_DIR: cliHome,
        HAPPIER_SERVER_URL: server.baseUrl,
        HAPPIER_WEBAPP_URL: server.baseUrl,
        HAPPIER_SESSION_ATTACH_FILE: attachFile,
        HAPPIER_DISABLE_CAFFEINATE: '1',
        FAKE_HERMES_EVENTS: fakeEventsPath,
      },
      stdoutPath: resolve(join(testDir, 'cli.stdout.log')),
      stderrPath: resolve(join(testDir, 'cli.stderr.log')),
    });

    const send = async (text: string) => {
      const localId = randomUUID();
      const prompt = { role: 'user', content: { type: 'text', text }, localId, meta: { source: 'ui', sentFrom: 'e2e' } };
      const enqueued = await enqueuePendingQueueV2({
        baseUrl: server!.baseUrl, token: auth.token, sessionId, localId, ciphertext: encryptLegacyBase64(prompt, secret),
      });
      expect(enqueued.status).toBe(200);
    };
    const transcriptShows = async (text: string) => treeContainsText(
      await decryptedMessages(server!.baseUrl, auth.token, sessionId, secret), text);

    try {
      // Each resumed turn must end before Happier runs the next queued message; a turn that never ends holds it.
      for (const scenario of ['streamed', 'unstreamed', 'blocked', 'immediate']) {
        await send(`Diagnostic test. Call delegate_task once. ${scenario}`);
        await waitFor(async () => (await readFile(fakeEventsPath, 'utf8')).includes(`"continuationSent","scenario":"${scenario}"`), { timeoutMs: 120_000 });
        await waitFor(() => transcriptShows(`RESULT ${scenario.toUpperCase()}`), { timeoutMs: 30_000 });
      }
      await send('Diagnostic test. Reply plainly.');
      await waitFor(() => transcriptShows('PLAIN OK'), { timeoutMs: 30_000 });

      const messages = await decryptedMessages(server.baseUrl, auth.token, sessionId, secret);
      for (const scenario of ['STREAMED', 'UNSTREAMED', 'BLOCKED', 'IMMEDIATE']) {
        const dispatched = messages.findIndex((message) => treeContainsText(message, `DISPATCHED ${scenario}`));
        const result = messages.findIndex((message) => treeContainsText(message, `RESULT ${scenario}`));
        expect(dispatched).toBeGreaterThanOrEqual(0);
        expect(result).toBeGreaterThan(dispatched);
      }
    } finally {
      await proc.stop().catch(() => {});
      proc = null;
      await stopDaemonFromHomeDir(cliHome).catch(() => {});
    }
  }, 240_000);
});

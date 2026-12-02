import { setTimeout as delay } from 'node:timers/promises';
import { describe, expect, it } from 'vitest';

import type { AcpBackend } from '@/agent/acp/AcpBackend';
import { createConfiguredAcpBackend } from '@/agent/acp/catalog/configured/createConfiguredAcpBackend';
import type { ResolvedConfiguredAcpBackend } from '@/agent/acp/catalog/configured/resolveConfiguredAcpBackendFromAccountSettings';
import { createAcpBackend } from '@/agent/acp/createAcpBackend';
import { writeAcpTestAgentScript } from '@/agent/acp/testkit/subprocessHarness';
import type { AgentMessage } from '@/agent/core';
import { ProviderEnforcedPermissionHandler } from '@/agent/permissions/ProviderEnforcedPermissionHandler';
import type { PermissionMode } from '@/api/types';
import { FakePermissionSession } from '@/testkit/backends/permissionHandler';
import { withTempDir } from '@/testkit/fs/tempDir';
import { isPidAlive } from '@/testkit/process/spawn';

import { createHermesBackgroundContinuationSource, HERMES_ACP_AGENT_NAME } from './hermesBackgroundContinuationSource';

const SESSION_ID = 'hermes-session';
const TEST_TIMING = { generationSettleMs: 50, stallMs: 10_007 } as const;
const IDLE_AFTER_TURN = { type: 'status', status: 'idle', turnFinished: true } as const;

/**
 * Replays the frames `hermes acp` (hermes-agent v0.23.3, gateway ACP server) sent for a background `delegate_task`:
 * the call completes at once with its dispatch handle, the prompt ends, and the injected result runs a model turn
 * later with no prompt in flight and no start or end frame.
 */
function hermesAgent(directory: string, agentName: string): string {
  return writeAcpTestAgentScript({
    dir: directory, fileName: 'hermes-background.mjs',
    source: `
      let buffer = '';
      let message = 0;
      let calls = 0;
      let holdSecond = null;
      const pendingPermissions = new Map();
      const send = value => process.stdout.write(JSON.stringify(value) + '\\n');
      const ok = (id, result) => send({ jsonrpc: '2.0', id, result });
      const notify = (update, sessionId = '${SESSION_ID}') => send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId, update } });
      const usage = sessionId => notify({ sessionUpdate: 'usage_update', size: 200000, used: 12000 }, sessionId);
      const config = sessionId => notify({ sessionUpdate: 'config_option_update', configOptions: [] }, sessionId);
      const reply = (parts, sessionId) => {
        const messageId = 'msg-' + ++message;
        for (const text of parts) notify({ sessionUpdate: 'agent_message_chunk', messageId, content: { type: 'text', text } }, sessionId);
      };
      const delegate = units => {
        const toolCallId = 'call_' + ++calls;
        notify({ sessionUpdate: 'tool_call', toolCallId, title: 'delegate_task: Reply with exactly the word PONG', kind: 'execute',
          content: [{ type: 'content', content: { type: 'text', text: 'Delegating task:\\nReply with exactly the word PONG' } }], locations: [] });
        const handle = { status: 'dispatched', mode: 'background', count: units, delegation_id: 'deleg_' + calls, goals: ['PONG'], note: 'running' };
        if (units > 1) handle.units = Array.from({ length: units }, (_, i) => ({ delegation_id: 'unit_' + i, group: 'g' + i, task_indexes: [i] }));
        // json.dumps separators, as Hermes writes the handle.
        const text = JSON.stringify(handle).replace(/","/g, '", "').replace(/":/g, '": ').replace(/,"/g, ', "');
        notify({ sessionUpdate: 'tool_call_update', toolCallId, kind: 'execute', status: 'completed',
          content: [{ type: 'content', content: { type: 'text', text } }] });
        usage();
      };
      const endTurn = id => { usage(); config(); ok(id, { stopReason: 'end_turn', usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 } }); };
      process.stdin.on('data', chunk => {
        buffer += chunk.toString();
        const lines = buffer.split('\\n'); buffer = lines.pop() || '';
        for (const line of lines) {
          if (!line.trim()) continue;
          const request = JSON.parse(line);
          if (!request.method && pendingPermissions.has(request.id)) {
            const resolvePermission = pendingPermissions.get(request.id);
            pendingPermissions.delete(request.id);
            resolvePermission(request.result);
            continue;
          }
          if (request.method === 'initialize') ok(request.id, {
            protocolVersion: 1, authMethods: [],
            agentInfo: { name: '${agentName}', version: '0.23.3' },
            agentCapabilities: { loadSession: true },
          });
          else if (request.method === 'session/new') ok(request.id, { sessionId: '${SESSION_ID}' });
          else if (request.method === 'session/prompt') {
            const text = request.params.prompt.map(block => block.text ?? '').join('');
            if (text.startsWith('delegate')) {
              notify({ sessionUpdate: 'session_info_update', title: 'Diagnostic test' });
              delegate(Number(text.split(' ')[1] ?? 1));
              reply(['DIS', 'PATCH', 'ED']);
              endTurn(request.id);
            } else if (text === 'hold the second prompt') {
              reply(['SECOND']);
              holdSecond = request.id;
            } else {
              reply(['OK']);
              endTurn(request.id);
            }
          } else if (request.method === 'test/finish-second-and-deliver') {
            // Hermes delivers a finished delegation only once the running prompt ended: its gateway drains
            // completions on a 2 s tick (gateway/run_notifications.py _async_delegation_watcher) and then runs a
            // model request, so the reply never shares the instant of the prompt's response.
            endTurn(holdSecond);
            holdSecond = null;
            setTimeout(() => { reply(['RESULT', ' RECE', 'IVED']); usage(); config(); ok(request.id, {}); }, 101);
          } else if (request.method === 'test/deliver') {
            const { sessionId, thought } = request.params ?? {};
            if (thought) notify({ sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Thinking.' } }, sessionId);
            reply(['RESULT', ' RECE', 'IVED'], sessionId); usage(sessionId); config(sessionId);
            ok(request.id, {});
          } else if (request.method === 'test/deliver-with-permission') {
            const toolCallId = 'call_terminal';
            notify({ sessionUpdate: 'tool_call', toolCallId, title: 'terminal: ls', kind: 'execute',
              content: [{ type: 'content', content: { type: 'text', text: '$ ls' } }], locations: [] });
            const id = 'permission-' + toolCallId;
            pendingPermissions.set(id, result => {
              const allowed = result?.outcome?.outcome === 'selected' && result.outcome.optionId === 'allow';
              notify({ sessionUpdate: 'tool_call_update', toolCallId, kind: 'execute', status: allowed ? 'completed' : 'failed',
                content: [{ type: 'content', content: { type: 'text', text: allowed ? 'README.md' : 'denied' } }] });
              usage();
              reply([allowed ? 'Listed the files.' : 'Could not list the files.']); usage(); config();
              ok(request.id, { permission: result });
            });
            send({ jsonrpc: '2.0', id, method: 'session/request_permission', params: {
              sessionId: '${SESSION_ID}',
              toolCall: { toolCallId, title: 'terminal: ls', kind: 'execute', status: 'pending', rawInput: { command: 'ls' } },
              options: [{ optionId: 'allow', kind: 'allow_once', name: 'Allow' }, { optionId: 'deny', kind: 'reject_once', name: 'Deny' }],
            } });
          } else if (request.method === 'test/status') ok(request.id, { pid: process.pid });
          else if (request.id !== undefined) ok(request.id, {});
        }
      });
    `,
  });
}

type Fixture = Readonly<{
  backend: AcpBackend;
  events: AgentMessage[];
  permissionSession: FakePermissionSession;
}>;

type FixtureOptions = Readonly<{
  agentName?: string;
  /** The production configured-backend path, with the source's own timing. */
  configured?: boolean;
  getPermissionMode?: () => PermissionMode;
}>;

function configuredBackend(command: string, script: string): ResolvedConfiguredAcpBackend {
  return {
    backendId: 'hermes', name: 'hermes', title: 'Hermes', command, args: [script], env: {},
    transportProfile: 'generic',
    capabilities: {
      supportsLoadSession: true,
      supportsModes: 'unknown', supportsModels: 'unknown', supportsConfigOptions: 'unknown', promptImageSupport: 'unknown',
    },
  };
}

async function fixture(run: (input: Fixture) => Promise<void>, options: FixtureOptions = {}): Promise<void> {
  await withTempDir('hermes-background-continuation-', async (directory) => {
    const permissionSession = new FakePermissionSession();
    const permissionHandler = new ProviderEnforcedPermissionHandler(permissionSession.asApiSessionClient(), { logPrefix: '[fixture]' });
    const getPermissionMode = options.getPermissionMode ?? (() => 'default');
    const script = hermesAgent(directory, options.agentName ?? HERMES_ACP_AGENT_NAME);
    const events: AgentMessage[] = [];
    const backend = options.configured
      ? createConfiguredAcpBackend({
        cwd: directory, backend: configuredBackend(process.execPath, script), launchEnv: {}, permissionHandler, getPermissionMode,
      })
      : createAcpBackend({
        agentName: 'hermes-fixture', cwd: directory, command: process.execPath, args: [script], permissionHandler, getPermissionMode,
        providerTurnSourceForAgent: ({ name }) => name === HERMES_ACP_AGENT_NAME
          ? createHermesBackgroundContinuationSource(TEST_TIMING)
          : undefined,
      });
    backend.onMessage((event) => { events.push(event); });
    let pid: number | undefined;
    try {
      await backend.startSession();
      pid = (await backend.requestExtension<{ pid: number }>('test/status', {})).pid;
      await run({ backend, events, permissionSession });
    } finally {
      try { await backend.dispose(); }
      finally { if (pid && isPidAlive(pid)) process.kill(pid, 'SIGKILL'); }
    }
  });
}

async function prompt(backend: AcpBackend, text: string): Promise<void> {
  await backend.sendPrompt(SESSION_ID, text);
  await backend.waitForResponseComplete();
}

function assistantText(events: AgentMessage[]): string {
  return events.map((event) => event.type === 'model-output' ? event.textDelta ?? '' : '').join('');
}

function finishedTurns(events: AgentMessage[]): AgentMessage[] {
  return events.filter((event) => event.type === 'status' && event.turnFinished);
}

function pendingPermissionIds(session: FakePermissionSession): string[] {
  return Object.keys(session.snapshot().requests ?? {});
}

describe('createHermesBackgroundContinuationSource', () => {
  it('shows the turn a configured Hermes backend runs on its own once a background delegation finishes', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate');
      expect(assistantText(events)).toBe('DISPATCHED');
      events.length = 0;

      await backend.requestExtension('test/deliver', {});

      await expect.poll(() => finishedTurns(events), { timeout: 7_919 }).toEqual([IDLE_AFTER_TURN]);
      expect(events[0]).toEqual({ type: 'status', status: 'running' });
      expect(assistantText(events)).toBe('RESULT RECEIVED');
      expect(events.at(-1)).toEqual(IDLE_AFTER_TURN);
    }, { configured: true });
  });

  it('shows thoughts and settles each async unit a delegation dispatched as its own turn', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate 2');
      events.length = 0;

      await backend.requestExtension('test/deliver', { thought: true });
      await expect.poll(() => finishedTurns(events)).toHaveLength(1);
      expect(events).toContainEqual({ type: 'event', name: 'thinking', payload: { text: 'Thinking.' } });
      await backend.requestExtension('test/deliver', {});
      await expect.poll(() => finishedTurns(events)).toHaveLength(2);
      expect(assistantText(events)).toBe('RESULT RECEIVEDRESULT RECEIVED');
    });
  });

  it('rejects unprompted updates no admitted delegation owes, and updates for another session', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'plain prompt');
      events.length = 0;
      await backend.requestExtension('test/deliver', {});
      await delay(TEST_TIMING.generationSettleMs * 5);
      expect(assistantText(events)).toBe('');
      expect(finishedTurns(events)).toEqual([]);

      await prompt(backend, 'delegate');
      events.length = 0;
      await backend.requestExtension('test/deliver', { sessionId: 'foreign-session' });
      await delay(TEST_TIMING.generationSettleMs * 5);
      expect(assistantText(events)).toBe('');

      await backend.requestExtension('test/deliver', {});
      await expect.poll(() => finishedTurns(events)).toHaveLength(1);
      events.length = 0;
      // The one result that delegation owed has been shown; a further unprompted turn has no owner.
      await backend.requestExtension('test/deliver', {});
      await delay(TEST_TIMING.generationSettleMs * 5);
      expect(assistantText(events)).toBe('');
      expect(finishedTurns(events)).toEqual([]);
    });
  });

  it('leaves agents other than Hermes on generic prompt-turn handling', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate');
      events.length = 0;
      await backend.requestExtension('test/deliver', {});
      await delay(TEST_TIMING.generationSettleMs * 5);
      expect(assistantText(events)).toBe('');
    }, { agentName: 'other-agent' });
  });

  it('keeps the running prompt its own and shows the delegation result Hermes delivers after it ends', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate');
      events.length = 0;

      const second = backend.sendPrompt(SESSION_ID, 'hold the second prompt');
      await expect.poll(() => assistantText(events)).toBe('SECOND');
      await backend.requestExtension('test/finish-second-and-deliver', {});
      await second;
      await expect.poll(() => finishedTurns(events)).toHaveLength(2);
      expect(assistantText(events)).toBe('SECONDRESULT RECEIVED');
      const [promptTurnEnd, continuationTurnEnd] = finishedTurns(events).map((event) => events.indexOf(event));
      const resultChunk = events.findIndex((event) => event.type === 'model-output' && event.textDelta === 'RESULT');
      expect(promptTurnEnd).toBeLessThan(resultChunk);
      expect(resultChunk).toBeLessThan(continuationTurnEnd!);
    });
  });

  it('asks for permission inside the resumed turn under the session policy instead of withdrawing it', async () => {
    await fixture(async ({ backend, events, permissionSession }) => {
      await prompt(backend, 'delegate');
      events.length = 0;

      const resumed = backend.requestExtension<{ permission: unknown }>('test/deliver-with-permission', {});
      await expect.poll(() => pendingPermissionIds(permissionSession)).toEqual(['call_terminal']);
      await permissionSession.rpcHandlerManager.dispatchPermission({ id: 'call_terminal', approved: true, decision: 'approved' });

      expect(await resumed).toEqual({ permission: { outcome: { outcome: 'selected', optionId: 'allow' } } });
      await expect.poll(() => finishedTurns(events)).toEqual([IDLE_AFTER_TURN]);
      expect(assistantText(events)).toBe('Listed the files.');
    });
  });

  it('approves requests in the resumed turn without asking when the delegation was admitted in YOLO', async () => {
    await fixture(async ({ backend, events, permissionSession }) => {
      await prompt(backend, 'delegate');
      events.length = 0;

      expect(await backend.requestExtension('test/deliver-with-permission', {}))
        .toEqual({ permission: { outcome: { outcome: 'selected', optionId: 'allow' } } });
      expect(pendingPermissionIds(permissionSession)).toEqual([]);
      await expect.poll(() => finishedTurns(events)).toEqual([IDLE_AFTER_TURN]);
    }, { getPermissionMode: () => 'yolo' });
  });
});

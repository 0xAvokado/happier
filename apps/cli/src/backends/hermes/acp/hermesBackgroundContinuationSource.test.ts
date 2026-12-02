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
const TEST_TIMING = { generationSettleMs: 50, stallMs: 10_000, registrationTtlMs: 1_000 } as const;
const IDLE_AFTER_TURN = { type: 'status', status: 'idle', turnFinished: true } as const;
const QUIET = TEST_TIMING.generationSettleMs * 5;

type DispatchedTurn = Readonly<{ status: number; dispatched: number; delivered: number }>;
type AgentStatus = Readonly<{ pid: number; loads: number; cancels: number; queued: boolean }>;

/**
 * Replays the frames `hermes acp` (hermes-agent v0.23.3, gateway ACP server) sends. A background `delegate_task`
 * completes at once with its dispatch handle and the prompt ends; the injected result later runs a model turn with
 * no prompt in flight and no start or end frame. Every turn ends `usage_update` then `config_option_update`
 * (gateway/run_turn_runner.py publish_usage + publish_settled_info), then `message.complete` adds the unstreamed
 * remainder and fails tool calls left open (acp_adapter/gateway_reply.py _finish_reply).
 */
function hermesAgent(directory: string, agentName: string): string {
  return writeAcpTestAgentScript({
    dir: directory, fileName: 'hermes-background.mjs',
    source: `
      let buffer = '';
      let message = 0;
      let calls = 0;
      let permissions = 0;
      let loads = 0;
      let cancels = 0;
      let held = null;
      // Hermes runs one turn at a time per session (gateway/session_authority.py _drain): a prompt sent while its
      // own turn runs waits until that turn ended.
      let ownTurnRunning = false;
      let queuedPrompt = null;
      const pendingPermissions = new Map();
      const send = value => process.stdout.write(JSON.stringify(value) + '\\n');
      const ok = (id, result) => send({ jsonrpc: '2.0', id, result });
      const notify = (update, sessionId = '${SESSION_ID}') => send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId, update } });
      const usage = sessionId => notify({ sessionUpdate: 'usage_update', size: 200000, used: 12000 }, sessionId);
      const config = sessionId => notify({ sessionUpdate: 'config_option_update', configOptions: [] }, sessionId);
      const turnEnd = sessionId => { usage(sessionId); config(sessionId); };
      const text = content => [{ type: 'content', content: { type: 'text', text: content } }];
      const reply = (parts, sessionId) => {
        const messageId = 'msg-' + ++message;
        for (const part of parts) notify({ sessionUpdate: 'agent_message_chunk', messageId, content: { type: 'text', text: part } }, sessionId);
      };
      // json.dumps with its default separators, as Hermes writes the dispatch handle.
      const pyJson = value => Array.isArray(value) ? '[' + value.map(pyJson).join(', ') + ']'
        : value && typeof value === 'object' ? '{' + Object.entries(value).map(([k, v]) => JSON.stringify(k) + ': ' + pyJson(v)).join(', ') + '}'
        : JSON.stringify(value);
      // acp_adapter/tools.py _truncate_text: ACP tool content stops at 5000 characters.
      const truncate = value => value.length <= 5000 ? value : value.slice(0, 4900) + '\\n... (' + value.length + ' chars total, truncated)';
      const delegate = (units, goalLength) => {
        const toolCallId = 'call_' + ++calls;
        notify({ sessionUpdate: 'tool_call', toolCallId, title: 'delegate_task: Reply with exactly the word PONG', kind: 'execute',
          content: text('Delegating task:\\nReply with exactly the word PONG'), locations: [] });
        const goals = Array.from({ length: units }, (_, i) => 'Goal ' + i + ' ' + 'x'.repeat(goalLength));
        // tools/delegate_tool_dispatch.py _dispatched_payload, in its key order.
        const handle = { status: 'dispatched', mode: 'background', count: units, delegation_id: 'deleg_' + calls, goals,
          note: units === 1 ? 'Subagent is running in the background.'
            : units + ' subagents are running in parallel in the background as ' + units + ' completion unit(s); each unit\\'s results re-enter the conversation as their own new message when THAT unit finishes.' };
        if (units > 1) handle.units = goals.map((_, i) => ({ delegation_id: 'deleg_' + calls + '-' + (i + 1), group: null, task_indexes: [i] }));
        handle.subagent_ids = goals.map((_, i) => 'sa-' + calls + '-' + i);
        handle.control_hint = 'While a child runs you can orchestrate it live with this same tool: delegate_task(action=\\'list\\') to see live children, action=\\'steer\\' with subagent_id + message to redirect one, action=\\'stop\\' with subagent_id to end one early.';
        handle.live_transcripts = goals.map((_, i) => '/home/user/.hermes/cache/delegation/live/deleg_' + calls + '/task-' + i + '.log');
        notify({ sessionUpdate: 'tool_call_update', toolCallId, kind: 'execute', status: 'completed', content: text(truncate(pyJson(handle))) });
        usage();
      };
      const respondPrompt = (id, stopReason = 'end_turn') => ok(id, { stopReason, usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 } });
      const deliver = ({ sessionId, thought, streamed = true, midTurnGapMs, blocked }) => new Promise(resolve => {
        if (thought) notify({ sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Thinking.' } }, sessionId);
        if (blocked) {
          // A guard blocks the command: no tool.complete, so message.complete fails it after the turn end.
          notify({ sessionUpdate: 'tool_call', toolCallId: 'call_blocked', title: 'terminal: rm -rf build', kind: 'execute', content: text('$ rm -rf build'), locations: [] }, sessionId);
          usage(sessionId);
          reply(['RESULT', ' RECE', 'IVED'], sessionId);
          turnEnd(sessionId);
          notify({ sessionUpdate: 'tool_call_update', toolCallId: 'call_blocked', kind: 'execute', status: 'failed',
            content: text('This tool call ended without a result (blocked, denied, or interrupted).') }, sessionId);
          return resolve();
        }
        const finish = () => {
          if (streamed) { reply(['RESULT', ' RECE', 'IVED'], sessionId); turnEnd(sessionId); }
          // A provider that does not stream: the final text arrives with message.complete, after the turn's usage.
          else { turnEnd(sessionId); reply(['RESULT RECEIVED'], sessionId); }
          resolve();
        };
        if (midTurnGapMs === undefined) return finish();
        // Commentary, then the next iteration's usage (agent/turn_iteration_prep.py step_callback) before a slow model request.
        reply(['Checking. '], sessionId);
        usage(sessionId);
        setTimeout(() => {
          notify({ sessionUpdate: 'tool_call', toolCallId: 'call_read', title: 'read_file: notes.md', kind: 'read', locations: [] }, sessionId);
          notify({ sessionUpdate: 'tool_call_update', toolCallId: 'call_read', kind: 'read', status: 'completed', content: text('notes') }, sessionId);
          usage(sessionId);
          finish();
        }, midTurnGapMs);
      });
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
            agentInfo: { name: '${agentName}', version: '0.0.0' },
            agentCapabilities: { loadSession: true, sessionCapabilities: { fork: {}, list: {}, resume: {} } },
          });
          else if (request.method === 'session/new') ok(request.id, { sessionId: '${SESSION_ID}' });
          else if (request.method === 'session/load') { loads++; ok(request.id, {}); }
          else if (request.method === 'session/cancel') {
            // acp_adapter/gateway_server.py cancel: only the editor's own admission is interrupted.
            cancels++;
            // The interrupted turn still ends through gateway/run_turn_runner.py's finally: usage, then settled info.
            if (held !== null) { turnEnd(); respondPrompt(held, 'cancelled'); held = null; }
          } else if (request.method === 'session/prompt' && ownTurnRunning) {
            queuedPrompt = request;
          } else if (request.method === 'session/prompt') {
            const words = request.params.prompt.map(block => block.text ?? '').join('').split(' ');
            if (words[0] === 'delegate') {
              delegate(Number(words[1] ?? 1), words[2] === 'long' ? 2_100 : 4);
              reply(['DIS', 'PATCH', 'ED']);
              if (words.includes('hold')) { held = request.id; continue; }
              turnEnd();
              respondPrompt(request.id);
            } else if (words[0] === 'hold') {
              reply(['SECOND']);
              held = request.id;
            } else {
              reply(['OK']);
              turnEnd();
              respondPrompt(request.id);
            }
          } else if (request.method === 'test/finish-held-and-deliver') {
            // Hermes delivers a finished delegation only once the running prompt ended: its gateway drains
            // completions on a 2 s tick (gateway/run_notifications.py _async_delegation_watcher) and then runs a
            // model request, so the reply never shares the instant of the prompt's response.
            turnEnd();
            respondPrompt(held);
            held = null;
            setTimeout(() => deliver({}).then(() => ok(request.id, {})), 101);
          } else if (request.method === 'test/finish-held-and-deliver-now') {
            // The next turn written right after the prompt response, faster than Hermes can produce it.
            turnEnd();
            respondPrompt(held);
            held = null;
            setImmediate(() => deliver({}).then(() => ok(request.id, {})));
          } else if (request.method === 'test/deliver') {
            deliver(request.params ?? {}).then(() => ok(request.id, {}));
          } else if (request.method === 'test/deliver-start') {
            ownTurnRunning = true;
            reply(['RESULT']);
            ok(request.id, {});
          } else if (request.method === 'test/deliver-rest') {
            reply([' RECEIVED']);
            turnEnd();
            ownTurnRunning = false;
            if (queuedPrompt !== null) {
              // The prompt queued behind Hermes's own turn runs now: a thought and a tool before its reply.
              const promptId = queuedPrompt.id;
              queuedPrompt = null;
              notify({ sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Correcting.' } });
              notify({ sessionUpdate: 'tool_call', toolCallId: 'call_fix', title: 'read_file: notes.md', kind: 'read', locations: [] });
              notify({ sessionUpdate: 'tool_call_update', toolCallId: 'call_fix', kind: 'read', status: 'completed', content: text('notes') });
              usage();
              reply(['OK']);
              turnEnd();
              respondPrompt(promptId);
            }
            ok(request.id, {});
          } else if (request.method === 'test/deliver-then-silent') {
            // A streamed turn, then a whole turn with no output inside the quiet period after it.
            deliver({}).then(() => { turnEnd(); ok(request.id, {}); });
          } else if (request.method === 'test/deliver-with-permission') {
            const toolCallId = 'call_terminal';
            notify({ sessionUpdate: 'tool_call', toolCallId, title: 'terminal: ls', kind: 'execute', content: text('$ ls'), locations: [] });
            // acp_adapter/permissions.py _build_permission_tool_call: the approval card has its own id.
            const cardId = 'perm-check-' + ++permissions;
            const id = 'permission-' + cardId;
            pendingPermissions.set(id, result => {
              const allowed = result?.outcome?.outcome === 'selected' && result.outcome.optionId === 'allow_once';
              notify({ sessionUpdate: 'tool_call_update', toolCallId: cardId, status: allowed ? 'completed' : 'failed' });
              if (allowed) notify({ sessionUpdate: 'tool_call_update', toolCallId, kind: 'execute', status: 'completed', content: text('README.md') });
              usage();
              reply([allowed ? 'Listed the files.' : 'Could not list the files.']);
              turnEnd();
              // A denied command never completes: message.complete fails it (gateway_reply.py _flush_open_tools).
              if (!allowed) notify({ sessionUpdate: 'tool_call_update', toolCallId, kind: 'execute', status: 'failed',
                content: text('This tool call ended without a result (blocked, denied, or interrupted).') });
              ok(request.id, { permission: result });
            });
            send({ jsonrpc: '2.0', id, method: 'session/request_permission', params: {
              sessionId: '${SESSION_ID}',
              toolCall: { toolCallId: cardId, title: 'ls', kind: 'execute', status: 'pending', rawInput: { command: 'ls', description: '' } },
              options: [{ optionId: 'allow_once', kind: 'allow_once', name: 'Allow once' }, { optionId: 'deny', kind: 'reject_once', name: 'Deny' }],
            } });
          } else if (request.method === 'test/status') ok(request.id, { pid: process.pid, loads, cancels, queued: queuedPrompt !== null });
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
  status(): Promise<AgentStatus>;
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
    const status = () => backend.requestExtension<AgentStatus>('test/status', {});
    let pid: number | undefined;
    try {
      await backend.startSession();
      pid = (await status()).pid;
      await run({ backend, events, permissionSession, status });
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

async function answerPermission(session: FakePermissionSession, id: string, approved: boolean): Promise<void> {
  await expect.poll(() => pendingPermissionIds(session)).toEqual([id]);
  await session.rpcHandlerManager.dispatchPermission(approved
    ? { id, approved: true, decision: 'approved' }
    : { id, approved: false, decision: 'denied' });
}

/** Status events of finished turns and assistant text, for asserting that nothing more arrives. */
function turnSnapshot(events: AgentMessage[]): DispatchedTurn {
  return {
    status: finishedTurns(events).length,
    dispatched: assistantText(events).split('DISPATCHED').length - 1,
    delivered: assistantText(events).split('RESULT RECEIVED').length - 1,
  };
}

describe('createHermesBackgroundContinuationSource', () => {
  it('shows the turn a configured Hermes backend runs on its own once a background delegation finishes', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate');
      expect(assistantText(events)).toBe('DISPATCHED');
      events.length = 0;

      await backend.requestExtension('test/deliver', {});

      await expect.poll(() => finishedTurns(events), { timeout: 7_000 }).toEqual([IDLE_AFTER_TURN]);
      expect(events[0]).toEqual({ type: 'status', status: 'running' });
      expect(assistantText(events)).toBe('RESULT RECEIVED');
      expect(events.at(-1)).toEqual(IDLE_AFTER_TURN);
    }, { configured: true });
  });

  it('ends a resumed turn whose reply Hermes did not stream once the final text follows the turn end', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate');
      events.length = 0;

      await backend.requestExtension('test/deliver', { streamed: false });

      await expect.poll(() => finishedTurns(events)).toEqual([IDLE_AFTER_TURN]);
      expect(assistantText(events)).toBe('RESULT RECEIVED');
      expect(events.at(-1)).toEqual(IDLE_AFTER_TURN);
    });
  });

  it('keeps a resumed turn open across a usage report that precedes a slow model request', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate');
      events.length = 0;

      await backend.requestExtension('test/deliver', { midTurnGapMs: TEST_TIMING.generationSettleMs * 6 });

      await expect.poll(() => finishedTurns(events)).toEqual([IDLE_AFTER_TURN]);
      expect(assistantText(events)).toBe('Checking. RESULT RECEIVED');
      expect(events).toContainEqual(expect.objectContaining({ type: 'tool-result', callId: 'call_read' }));
    });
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

  it('reads the async unit count from a dispatch handle Hermes truncated', async () => {
    await fixture(async ({ backend, events }) => {
      // Two 2_100-character goals push the handle past the 5_000-character ACP content cut, inside units[].
      await prompt(backend, 'delegate 2 long');
      events.length = 0;

      await backend.requestExtension('test/deliver', {});
      await expect.poll(() => finishedTurns(events)).toHaveLength(1);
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
      await delay(QUIET);
      expect(turnSnapshot(events)).toEqual({ status: 0, dispatched: 0, delivered: 0 });

      await prompt(backend, 'delegate');
      events.length = 0;
      await backend.requestExtension('test/deliver', { sessionId: 'foreign-session' });
      await delay(QUIET);
      expect(assistantText(events)).toBe('');

      await backend.requestExtension('test/deliver', {});
      await expect.poll(() => finishedTurns(events)).toHaveLength(1);
      events.length = 0;
      // The one result that delegation owed has been shown; a further unprompted turn has no owner.
      await backend.requestExtension('test/deliver', {});
      await delay(QUIET);
      expect(turnSnapshot(events)).toEqual({ status: 0, dispatched: 0, delivered: 0 });
    });
  });

  it('retires dispatches Hermes may have answered in one batch at its completion replay limit', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate');
      await prompt(backend, 'delegate');
      events.length = 0;
      // Both completions landed in one drain: Hermes runs one turn for the batch (run_notifications.py).
      await backend.requestExtension('test/deliver', {});
      await expect.poll(() => finishedTurns(events)).toHaveLength(1);

      await delay(TEST_TIMING.registrationTtlMs + QUIET);
      events.length = 0;
      await backend.requestExtension('test/deliver', {});
      await delay(QUIET);
      expect(turnSnapshot(events)).toEqual({ status: 0, dispatched: 0, delivered: 0 });
    });
  });

  it('leaves agents other than Hermes on generic prompt-turn handling', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate');
      events.length = 0;
      await backend.requestExtension('test/deliver', {});
      await delay(QUIET);
      expect(assistantText(events)).toBe('');
    }, { agentName: 'other-agent' });
  });

  it('keeps the running prompt its own and shows the delegation result Hermes delivers after it ends', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate');
      events.length = 0;

      const second = backend.sendPrompt(SESSION_ID, 'hold');
      await expect.poll(() => assistantText(events)).toBe('SECOND');
      await backend.requestExtension('test/finish-held-and-deliver', {});
      await second;
      await expect.poll(() => finishedTurns(events)).toHaveLength(2);
      expect(assistantText(events)).toBe('SECONDRESULT RECEIVED');
      const [promptTurnEnd, continuationTurnEnd] = finishedTurns(events).map((event) => events.indexOf(event));
      const resultChunk = events.findIndex((event) => event.type === 'model-output' && event.textDelta === 'RESULT');
      expect(promptTurnEnd).toBeLessThan(resultChunk);
      expect(resultChunk).toBeLessThan(continuationTurnEnd!);
    });
  });

  it("admits Hermes's next turn read while Happier still finalizes the prompt that ended before it", async () => {
    await fixture(async ({ backend, events }) => {
      for (let round = 1; round <= 10; round++) {
        await prompt(backend, 'delegate');
        events.length = 0;
        const held = backend.sendPrompt(SESSION_ID, 'hold');
        await expect.poll(() => assistantText(events)).toBe('SECOND');
        await backend.requestExtension('test/finish-held-and-deliver-now', {});
        await held;
        await expect.poll(() => finishedTurns(events)).toHaveLength(2);
        expect(assistantText(events)).toBe('SECONDRESULT RECEIVED');
        const resultChunk = events.findIndex((event) => event.type === 'model-output' && event.textDelta === 'RESULT');
        expect(events.indexOf(finishedTurns(events)[0]!)).toBeLessThan(resultChunk);
      }
    });
  });

  it('asks for permission inside the resumed turn instead of withdrawing it', async () => {
    await fixture(async ({ backend, events, permissionSession }) => {
      await prompt(backend, 'delegate');
      events.length = 0;

      const resumed = backend.requestExtension<{ permission: unknown }>('test/deliver-with-permission', {});
      await answerPermission(permissionSession, 'perm-check-1', true);

      expect(await resumed).toEqual({ permission: { outcome: { outcome: 'selected', optionId: 'allow_once' } } });
      await expect.poll(() => finishedTurns(events)).toEqual([IDLE_AFTER_TURN]);
      expect(assistantText(events)).toBe('Listed the files.');
    });
  });

  it('ends a resumed turn once Hermes fails a blocked command after the turn end', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate');
      events.length = 0;

      await backend.requestExtension('test/deliver', { blocked: true });

      await expect.poll(() => finishedTurns(events)).toEqual([IDLE_AFTER_TURN]);
      expect(assistantText(events)).toBe('RESULT RECEIVED');
      expect(events).toContainEqual(expect.objectContaining({ type: 'tool-result', callId: 'call_blocked' }));
      expect(events.at(-1)).toEqual(IDLE_AFTER_TURN);
    });
  });

  it('ends a resumed turn whose permission the user denied and keeps the agent process', async () => {
    await fixture(async ({ backend, events, permissionSession, status }) => {
      await prompt(backend, 'delegate');
      const before = await status();
      events.length = 0;

      const resumed = backend.requestExtension<{ permission: unknown }>('test/deliver-with-permission', {});
      await answerPermission(permissionSession, 'perm-check-1', false);

      expect(await resumed).toEqual({ permission: { outcome: { outcome: 'selected', optionId: 'deny' } } });
      await expect.poll(() => finishedTurns(events)).toEqual([IDLE_AFTER_TURN]);
      await delay(QUIET);
      // Hermes answers the denial in the same turn; Happier stopped that turn, as a denial stops a prompt.
      expect(assistantText(events)).toBe('');
      expect(await status()).toEqual({ pid: before.pid, loads: 0, cancels: 1, queued: false });
      await prompt(backend, 'plain prompt');
      expect(assistantText(events)).toBe('OK');
    });
  });

  it('approves requests in the resumed turn without asking when the delegation and the session are in YOLO', async () => {
    await fixture(async ({ backend, events, permissionSession }) => {
      await prompt(backend, 'delegate');
      events.length = 0;

      expect(await backend.requestExtension('test/deliver-with-permission', {}))
        .toEqual({ permission: { outcome: { outcome: 'selected', optionId: 'allow_once' } } });
      expect(pendingPermissionIds(permissionSession)).toEqual([]);
      await expect.poll(() => finishedTurns(events)).toEqual([IDLE_AFTER_TURN]);
    }, { getPermissionMode: () => 'yolo' });
  });

  it('asks in a resumed turn once the session left the permission mode the delegation started under', async () => {
    let mode: PermissionMode = 'yolo';
    await fixture(async ({ backend, permissionSession }) => {
      await prompt(backend, 'delegate');
      mode = 'default';

      const resumed = backend.requestExtension<{ permission: unknown }>('test/deliver-with-permission', {});
      await answerPermission(permissionSession, 'perm-check-1', true);
      expect(await resumed).toEqual({ permission: { outcome: { outcome: 'selected', optionId: 'allow_once' } } });
    }, { getPermissionMode: () => mode });
  });

  it('stops a running Hermes prompt with session/cancel and keeps the agent process', async () => {
    await fixture(async ({ backend, events, status }) => {
      const before = await status();
      const held = backend.sendPrompt(SESSION_ID, 'hold');
      await expect.poll(() => assistantText(events)).toBe('SECOND');

      await backend.cancel(SESSION_ID);
      await held;

      expect(await status()).toEqual({ pid: before.pid, loads: 0, cancels: 1, queued: false });
      await prompt(backend, 'plain prompt');
      expect(assistantText(events)).toBe('SECONDOK');
    });
  });

  it('shows a delegation result after the user stopped the prompt that dispatched it', async () => {
    await fixture(async ({ backend, events }) => {
      const held = backend.sendPrompt(SESSION_ID, 'delegate 1 short hold');
      await expect.poll(() => assistantText(events)).toBe('DISPATCHED');
      await backend.cancel(SESSION_ID);
      await held;
      events.length = 0;

      // acp_adapter/server.py cancel: background delegations keep running; their results still re-enter.
      await backend.requestExtension('test/deliver', {});
      await expect.poll(() => finishedTurns(events)).toEqual([IDLE_AFTER_TURN]);
      expect(assistantText(events)).toBe('RESULT RECEIVED');
    });
  });

  it('ends a resumed turn the user stops and drops the rest of that Hermes turn', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate 2');
      events.length = 0;

      await backend.requestExtension('test/deliver-start', {});
      await expect.poll(() => assistantText(events)).toBe('RESULT');
      await backend.cancel(SESSION_ID);
      await expect.poll(() => finishedTurns(events)).toHaveLength(1);

      await backend.requestExtension('test/deliver-rest', {});
      await delay(QUIET);
      expect(assistantText(events)).toBe('RESULT');
      expect(finishedTurns(events)).toHaveLength(1);

      // The next Hermes turn is the second unit's result.
      await backend.requestExtension('test/deliver', {});
      await expect.poll(() => finishedTurns(events)).toHaveLength(2);
      expect(assistantText(events)).toBe('RESULTRESULT RECEIVED');
      await prompt(backend, 'plain prompt');
      expect(assistantText(events)).toBe('RESULTRESULT RECEIVEDOK');
    });
  });

  it('keeps the result a delegation owes when the user stops a later prompt', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate');
      const held = backend.sendPrompt(SESSION_ID, 'hold');
      await expect.poll(() => assistantText(events)).toContain('SECOND');
      await backend.cancel(SESSION_ID);
      await held;
      await delay(QUIET);
      events.length = 0;

      await backend.requestExtension('test/deliver', {});
      await expect.poll(() => finishedTurns(events)).toEqual([IDLE_AFTER_TURN]);
      expect(assistantText(events)).toBe('RESULT RECEIVED');
    });
  });

  it('keeps a correction typed after stopping a resumed turn its own and shows the next result', async () => {
    await fixture(async ({ backend, events, status }) => {
      await prompt(backend, 'delegate 2');
      events.length = 0;
      await backend.requestExtension('test/deliver-start', {});
      await expect.poll(() => assistantText(events)).toBe('RESULT');
      await backend.cancel(SESSION_ID);
      await expect.poll(() => finishedTurns(events)).toHaveLength(1);

      const correction = backend.sendPrompt(SESSION_ID, 'plain correction');
      // Hermes queues the prompt behind its own turn.
      await expect.poll(async () => (await status()).queued).toBe(true);
      await backend.requestExtension('test/deliver-rest', {});
      await correction;
      await backend.waitForResponseComplete();
      await delay(QUIET);
      expect(assistantText(events)).toBe('RESULTOK');
      expect(events).toContainEqual({ type: 'event', name: 'thinking', payload: { text: 'Correcting.' } });
      expect(events).toContainEqual(expect.objectContaining({ type: 'tool-result', callId: 'call_fix' }));
      expect(finishedTurns(events)).toHaveLength(2);

      await backend.requestExtension('test/deliver', {});
      await expect.poll(() => finishedTurns(events)).toHaveLength(3);
      expect(assistantText(events)).toBe('RESULTOKRESULT RECEIVED');
    });
  });

  it('follows the session policy in resumed turns once delegations admitted under another mode were answered', async () => {
    let mode: PermissionMode = 'default';
    await fixture(async ({ backend, events, permissionSession }) => {
      await prompt(backend, 'delegate');
      await backend.requestExtension('test/deliver', {});
      await expect.poll(() => finishedTurns(events)).toHaveLength(2);

      mode = 'yolo';
      await prompt(backend, 'delegate');
      const resumed = backend.requestExtension<{ permission: unknown }>('test/deliver-with-permission', {});
      await delay(QUIET);
      const asked = pendingPermissionIds(permissionSession);
      // Unblock a request that waits for an answer so the assertion below reports it.
      if (asked.length > 0) await answerPermission(permissionSession, asked[0]!, true);
      await resumed;
      expect(asked).toEqual([]);
    }, { getPermissionMode: () => mode });
  });

  it('counts a turn Hermes ends without output inside the quiet period of the previous one', async () => {
    await fixture(async ({ backend, events }) => {
      await prompt(backend, 'delegate 3');
      events.length = 0;
      await backend.requestExtension('test/deliver-then-silent', {});
      await expect.poll(() => finishedTurns(events)).toHaveLength(1);
      await backend.requestExtension('test/deliver', {});
      await expect.poll(() => finishedTurns(events)).toHaveLength(2);

      // Three results were owed and three Hermes turns ran: a fourth unprompted turn has no owner.
      events.length = 0;
      await backend.requestExtension('test/deliver', {});
      await delay(QUIET);
      expect(turnSnapshot(events)).toEqual({ status: 0, dispatched: 0, delivered: 0 });
    });
  });
});

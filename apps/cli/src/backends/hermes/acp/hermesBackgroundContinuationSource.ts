import type { AcpTurnOutcome } from '@/agent/acp/backend/turn/_types';
import type { AcpProviderTurnSink, AcpProviderTurnSourceFactory } from '@/agent/acp/backend/turn/providerTurns';
import { asRecord } from '@/agent/acp/updates/content';
import { isAcpToolCallTerminalStatus } from '@/agent/acp/updates/toolCalls/types';
import type { SessionUpdate } from '@/agent/acp/updates/types';
import { logger } from '@/ui/logger';

/** `initialize` `agentInfo.name` of `hermes acp` (hermes-agent `acp_adapter/gateway_server.py`, `acp_adapter/server.py`). */
export const HERMES_ACP_AGENT_NAME = 'hermes-agent';

/** Quiet period after Hermes ends a turn, for the reply remainder and failed calls `message.complete` sends after it. */
const GENERATION_SETTLE_MS = 2_000;
/** Ends a continuation that has neither an open tool call nor Hermes output for this long. */
const CONTINUATION_STALL_MS = 5 * 60_000;
/** Hermes drops an undelivered delegation result after this long (persistence/authority/coordination.py). */
const REGISTRATION_TTL_MS = 48 * 60 * 60_000;
const COMPLETED_CONTINUATION: AcpTurnOutcome = { kind: 'completed', stopReason: 'end_turn' };
/** Updates showing that Hermes is still generating or running tools; session metadata updates are not progress. */
const GENERATION_PROGRESS_UPDATES = new Set([
  'user_message_chunk', 'agent_message_chunk', 'agent_thought_chunk', 'tool_call', 'tool_call_update', 'plan',
]);
/** Updates that open a model turn. A late `tool_call_update` only continues a call an earlier turn showed. */
const CONTINUATION_START_UPDATES = new Set(['agent_message_chunk', 'agent_thought_chunk', 'tool_call', 'plan']);
/** Hermes titles a tool call `<tool_name>` or `<tool_name>: <preview>` (hermes-agent `acp_adapter/tools.py` `build_tool_title`). */
const DELEGATE_TOOL_NAME = 'delegate_task';
/** `_BACKGROUND_NOTES["many"]` (tools/delegate_tool_dispatch.py) names the unit count ahead of `units[]`. */
const UNIT_COUNT_IN_NOTE = /\bas (\d+) completion unit\(s\)/;

type ToolCallState = { status: SessionUpdate['status']; isDelegation: boolean };
type ToolCalls = Map<string, ToolCallState>;

type Continuation = {
  readonly turnId: string;
  /** Null once the host ended the turn (user stop or failure): the rest of that Hermes turn is dropped. */
  readonly sink: AcpProviderTurnSink | null;
  /** Every call the continuation started, released to the host when it ends. */
  readonly toolCalls: ToolCalls;
  /** The latest observed update was `usage_update`: a `config_option_update` right after it ends the Hermes turn. */
  afterUsage: boolean;
  /** Hermes ended its turn; only `message.complete`'s remainder and failed calls may still follow. */
  ending: boolean;
  /** The reply message the turn streamed last: `message.complete`'s remainder reuses it (acp_adapter/gateway_reply.py `_chunk`). */
  lastMessageId: string | null;
  /** The finish queued behind earlier deliveries; output that arrives before it runs cancels it. */
  pendingFinish: object | null;
  settleTimer: ReturnType<typeof setTimeout> | null;
  stallTimer: ReturnType<typeof setTimeout> | null;
};

export type HermesBackgroundContinuationTiming = Readonly<{
  generationSettleMs?: number;
  stallMs?: number;
  registrationTtlMs?: number;
}>;

function toolCallIdOf(update: SessionUpdate): string | null {
  if (update.sessionUpdate !== 'tool_call' && update.sessionUpdate !== 'tool_call_update') return null;
  return typeof update.toolCallId === 'string' && update.toolCallId.trim() ? update.toolCallId : null;
}

function isDelegationTitle(title: unknown): boolean {
  return typeof title === 'string' && (title === DELEGATE_TOOL_NAME || title.startsWith(`${DELEGATE_TOOL_NAME}: `));
}

/** Text of ACP tool content blocks (`[{ type: 'content', content: { type: 'text', text } }]`). */
function toolContentText(content: unknown): string {
  if (!Array.isArray(content)) return '';
  return content.map((block) => {
    const text = asRecord(asRecord(block)?.content)?.text;
    return typeof text === 'string' ? text : '';
  }).join('');
}

/**
 * Async units a completed `delegate_task` call dispatched (one Hermes message each); 0 when it ran in the foreground
 * or was refused. Hermes cuts ACP tool content at 5_000 characters (acp_adapter/tools.py `_truncate_text`). The handle's
 * keys run status, mode, count, delegation_id, goals, note, units (tools/delegate_tool_dispatch.py `_dispatched_payload`):
 * `count` is the task count, not the unit count, and the note and `units[]` follow the full goals. A cut handle whose
 * note survives names the unit count; once the goals alone fill the cut, both are gone and the call counts as one
 * result. That is exact under Hermes's default (`delegation.independent_completions` off: one message per call) and
 * an undercount only when that option splits the call.
 */
function dispatchedUnitsOf(update: SessionUpdate): number {
  const text = toolContentText(update.content).trim();
  let handle: Record<string, unknown> | null = null;
  try {
    handle = asRecord(JSON.parse(text));
  } catch {
    handle = null;
  }
  if (handle) {
    if (handle.status !== 'dispatched' || handle.mode !== 'background') return 0;
    return Array.isArray(handle.units) && handle.units.length > 0 ? handle.units.length : 1;
  }
  if (!/^\{\s*"status":\s*"dispatched"/.test(text) || !/"mode":\s*"background"/.test(text)) return 0;
  const noted = Number(UNIT_COUNT_IN_NOTE.exec(text)?.[1]);
  if (Number.isInteger(noted) && noted > 0) return noted;
  logger.debug('[HermesContinuation] Truncated delegate_task dispatch handle names no unit count; expecting one result');
  return 1;
}

/** `message.complete` follows the turn end with the reply remainder and fails calls left open. */
function trailsTurnEnd(update: SessionUpdate): boolean {
  return update.sessionUpdate === 'agent_message_chunk'
    || (update.sessionUpdate === 'tool_call_update' && isAcpToolCallTerminalStatus(update.status));
}

function hasOpenToolCall(toolCalls: ToolCalls): boolean {
  for (const { status } of toolCalls.values()) {
    if (!isAcpToolCallTerminalStatus(status)) return true;
  }
  return false;
}

function startTimer(delayMs: number, onElapsed: () => void): ReturnType<typeof setTimeout> {
  const timer = setTimeout(onElapsed, delayMs);
  timer.unref?.();
  return timer;
}

/**
 * Hermes runs a top-level `delegate_task` in the background: the call completes at once with a dispatch handle and
 * the prompt ends. When subagents finish, Hermes injects their results between prompts and runs a model turn on its
 * own, one turn for every completion it drains at once (gateway/run_notifications.py), streamed as plain session
 * updates with no ACP start or end frame (acp_adapter/gateway_reply.py). Only a dispatch a live turn showed admits
 * such a turn. ACP never says which completion a turn reports, so the host runs it as unattributed background work.
 * Hermes ends every turn with `usage_update` then `config_option_update` (gateway/run_turn_runner.py `publish_usage`,
 * gateway/session_local_inventory.py `publish_settled_info`), followed by `message.complete`'s unseen remainder and
 * failed open calls; the continuation ends after a quiet period following that pair.
 */
export function createHermesBackgroundContinuationSource(
  timing: HermesBackgroundContinuationTiming = {},
): AcpProviderTurnSourceFactory {
  const generationSettleMs = timing.generationSettleMs ?? GENERATION_SETTLE_MS;
  const stallMs = timing.stallMs ?? CONTINUATION_STALL_MS;
  const registrationTtlMs = timing.registrationTtlMs ?? REGISTRATION_TTL_MS;
  return async (host) => {
    const foregroundToolCalls: ToolCalls = new Map();
    /** Async units Hermes still owes a result, oldest first, by their host registration. */
    const owedResults: Array<Readonly<{ id: string; dispatchedAt: number }>> = [];
    let continuation: Continuation | null = null;
    /** The running prompt reported its turn end (`usage_update`, `config_option_update`); only its trail may follow. */
    let promptAfterUsage = false;
    let promptTurnEnded = false;
    /** The host received the prompt's response: nothing Hermes sends now belongs to that prompt. */
    let promptAnswered = false;
    /**
     * Hermes's next turn, read after the prompt's turn end but before the host finalized the prompt. Held until the
     * host can admit a continuation, then published in arrival order.
     */
    const heldUpdates: SessionUpdate[] = [];
    /** Outside a continuation: the latest update was `usage_update`. */
    let idleAfterUsage = false;
    /** Hermes ended a turn that showed nothing yet; its reply remainder may still follow (an unstreamed reply). */
    let silentTurnEnd: ReturnType<typeof setTimeout> | null = null;
    let continuationCount = 0;
    let dispatchCount = 0;
    let deliveryTail = Promise.resolve();
    let disposed = false;
    let failed = false;

    const isLive = () => !disposed && !failed && !host.signal.aborted;

    const retireExpiredResults = () => {
      const cutoff = Date.now() - registrationTtlMs;
      const expired: string[] = [];
      while (owedResults.length > 0 && owedResults[0]!.dispatchedAt <= cutoff) expired.push(owedResults.shift()!.id);
      if (expired.length > 0) host.releaseContinuations(expired);
    };

    /** A Hermes turn reported one owed result; ACP never says which, so the oldest one is retired. */
    const settleOwedResult = () => {
      retireExpiredResults();
      const settled = owedResults.shift();
      if (settled) host.releaseContinuations([settled.id]);
    };

    /** Register the async units an admitted `delegate_task` call dispatched; the host refuses calls no live turn showed. */
    const registerDispatch = (toolCallId: string, update: SessionUpdate) => {
      const units = dispatchedUnitsOf(update);
      if (units === 0) {
        logger.debug(`[HermesContinuation] delegate_task ${toolCallId} completed without a background dispatch handle`);
        return;
      }
      const dispatchedAt = Date.now();
      for (let unit = 1; unit <= units; unit++) {
        dispatchCount += 1;
        const id = `hermes-dispatch-${dispatchCount}`;
        if (host.registerContinuation({ id, parentToolCallId: toolCallId })) owedResults.push({ id, dispatchedAt });
        else logger.debug(`[HermesContinuation] Host refused delegate_task ${toolCallId}: no live turn witnessed it`);
      }
    };

    /** Track a call; returns true when it is a completed `delegate_task` whose dispatch should be registered. */
    const recordToolCall = (toolCalls: ToolCalls, toolCallId: string, update: SessionUpdate): boolean => {
      const previous = toolCalls.get(toolCallId);
      if (isAcpToolCallTerminalStatus(previous?.status)) return false;
      const isDelegation = previous?.isDelegation === true || (update.sessionUpdate === 'tool_call' && isDelegationTitle(update.title));
      const status = update.status ?? previous?.status;
      toolCalls.set(toolCallId, { status, isDelegation });
      return isDelegation && status === 'completed';
    };

    const releaseToolCalls = (toolCalls: ToolCalls) => {
      host.releaseToolCalls([...toolCalls.keys()]);
      toolCalls.clear();
    };

    const enqueue = (operation: () => Promise<void>) => {
      deliveryTail = deliveryTail.then(operation).catch((error: unknown) => {
        if (!isLive()) return;
        // A failed delivery leaves the host's continuation open; only retiring the connection releases it.
        failed = true;
        host.fail(error instanceof Error ? error : new Error('Cannot publish resumed Hermes work'));
      });
    };

    const clearSettleTimer = (open: Continuation) => {
      if (open.settleTimer) clearTimeout(open.settleTimer);
      open.settleTimer = null;
    };

    const clearTimers = (open: Continuation) => {
      clearSettleTimer(open);
      if (open.stallTimer) clearTimeout(open.stallTimer);
      open.stallTimer = null;
    };

    const finish = (open: Continuation, outcome: AcpTurnOutcome, reason: string) => {
      if (continuation !== open || open.pendingFinish) return;
      clearTimers(open);
      const request = {};
      open.pendingFinish = request;
      enqueue(async () => {
        if (continuation !== open || open.pendingFinish !== request) return;
        continuation = null;
        if (!isLive()) return;
        logger.debug(`[HermesContinuation] Finished ${open.turnId}: ${reason}`);
        // Earlier deliveries have settled, so the host has witnessed every tool call the continuation started.
        releaseToolCalls(open.toolCalls);
        await open.sink?.finish(outcome);
      });
    };

    const armSettleTimer = (open: Continuation) => {
      clearSettleTimer(open);
      open.settleTimer = startTimer(generationSettleMs, () => finish(open, COMPLETED_CONTINUATION, 'Hermes ended its turn'));
    };

    const restartStallTimer = (open: Continuation) => {
      if (open.stallTimer) clearTimeout(open.stallTimer);
      const onStall = () => {
        if (open.sink && hasOpenToolCall(open.toolCalls)) {
          open.stallTimer = startTimer(stallMs, onStall);
          return;
        }
        logger.warn('[HermesContinuation] Hermes stopped reporting progress; ending its continuation');
        finish(open, { kind: 'timed_out', capMs: stallMs }, 'stalled');
      };
      open.stallTimer = startTimer(stallMs, onStall);
    };

    /** Follow Hermes's turn boundaries; returns whether a progress update belongs to the continuation. */
    const observe = (open: Continuation, update: SessionUpdate): boolean => {
      const kind = update.sessionUpdate ?? '';
      if (kind === 'config_option_update' && open.afterUsage) {
        // A second turn end inside the quiet period is a whole Hermes turn without output: another result.
        if (open.ending) settleOwedResult();
        open.afterUsage = false;
        open.ending = true;
        armSettleTimer(open);
        return false;
      }
      open.afterUsage = kind === 'usage_update';
      if (!GENERATION_PROGRESS_UPDATES.has(kind)) return kind === 'usage_update';
      if (kind === 'agent_message_chunk' && typeof update.messageId === 'string') open.lastMessageId = update.messageId;
      const toolCallId = open.sink ? null : toolCallIdOf(update);
      if (toolCallId) recordToolCall(open.toolCalls, toolCallId, update);
      if (open.ending && trailsTurnEnd(update)) {
        armSettleTimer(open);
      } else if (open.ending) {
        // Hermes started its next turn inside the quiet period: it reports another result.
        open.ending = false;
        clearSettleTimer(open);
        settleOwedResult();
      }
      open.pendingFinish = null;
      restartStallTimer(open);
      return true;
    };

    const deliver = (open: Continuation, update: SessionUpdate) => {
      const toolCallId = toolCallIdOf(update);
      const dispatched = toolCallId !== null && recordToolCall(open.toolCalls, toolCallId, update);
      enqueue(async () => {
        await open.sink?.update(update);
        // The host witnesses the call once the update is published.
        if (dispatched && isLive()) registerDispatch(toolCallId, update);
      });
    };

    /** A turn Hermes ended without visible output reported one owed result. */
    const settleSilentTurn = () => {
      if (!silentTurnEnd) return;
      clearTimeout(silentTurnEnd);
      silentTurnEnd = null;
      settleOwedResult();
      logger.debug('[HermesContinuation] Hermes ended a resumed turn with no visible output');
    };

    /** Follow Hermes's turn boundaries while no continuation is open. */
    const observeIdle = (update: SessionUpdate) => {
      const kind = update.sessionUpdate ?? '';
      if (kind === 'config_option_update' && idleAfterUsage && owedResults.length > 0) {
        settleSilentTurn();
        silentTurnEnd = startTimer(generationSettleMs, settleSilentTurn);
      }
      idleAfterUsage = kind === 'usage_update';
    };

    /** Open a turn for Hermes's unprompted work while it still owes a dispatched result. */
    const admitContinuation = (update: SessionUpdate): Continuation | null => {
      if (continuation) return continuation;
      // An update that trails a turn end Hermes already reported belongs to that turn; anything else starts the next.
      const endedTurn = silentTurnEnd !== null && trailsTurnEnd(update);
      if (silentTurnEnd && !endedTurn) settleSilentTurn();
      retireExpiredResults();
      if (owedResults.length === 0) return null;
      const turnId = `hermes-continuation-${continuationCount + 1}`;
      const sink = host.beginContinuation({ turnId });
      if (!sink) return null;
      if (silentTurnEnd) clearTimeout(silentTurnEnd);
      silentTurnEnd = null;
      settleOwedResult();
      continuationCount += 1;
      logger.debug(`[HermesContinuation] Hermes resumed on its own as ${turnId}`);
      const open: Continuation = {
        turnId, sink, toolCalls: new Map(), afterUsage: false, ending: false, lastMessageId: null,
        pendingFinish: null, settleTimer: null, stallTimer: null,
      };
      continuation = open;
      restartStallTimer(open);
      if (endedTurn) {
        open.ending = true;
        armSettleTimer(open);
      }
      return open;
    };

    /** Updates no running prompt owns: Hermes's own turns, admitted only while it owes a dispatched result. */
    const claimIdleUpdate = (update: SessionUpdate): boolean => {
      const kind = update.sessionUpdate ?? '';
      if (continuation && !continuation.sink && continuation.ending
        && GENERATION_PROGRESS_UPDATES.has(kind) && !trailsTurnEnd(update)) {
        // The stopped Hermes turn ended and its next one began: that turn reports another result.
        clearTimers(continuation);
        continuation = null;
      }
      if (!continuation) observeIdle(update);
      const open = continuation ?? (CONTINUATION_START_UPDATES.has(kind) ? admitContinuation(update) : null);
      if (!open || !observe(open, update)) return false;
      if (!open.sink) {
        logger.debug(`[HermesContinuation] Dropping ${kind} from the Hermes turn Happier stopped`);
        return false;
      }
      deliver(open, update);
      return true;
    };

    /**
     * Follow the running prompt. Hermes ends it with `usage_update` then `config_option_update`; after that only
     * `message.complete`'s trail precedes the prompt response, so other progress is Hermes's next turn, which can be
     * read before the host finalized the prompt.
     */
    const claimPromptUpdate = (update: SessionUpdate): boolean => {
      const kind = update.sessionUpdate ?? '';
      const toolCallId = toolCallIdOf(update);
      // The prompt's earlier `tool_call` was published, so the host already witnessed the call.
      if (toolCallId && recordToolCall(foregroundToolCalls, toolCallId, update)) registerDispatch(toolCallId, update);
      const nextTurn = promptAnswered || (promptTurnEnded && !trailsTurnEnd(update));
      if (nextTurn && holdNextTurn(update)) return true;
      if (kind === 'config_option_update' && promptAfterUsage) promptTurnEnded = true;
      promptAfterUsage = kind === 'usage_update';
      return false;
    };

    /** Publish Hermes's next turn read during the prompt's finalization once the host admits it. */
    const releaseHeldUpdates = () => {
      const first = heldUpdates[0];
      if (!first) return;
      // The host refuses admission until the prompt RPC settled; it catches up again then.
      if (!continuation && !admitContinuation(first) && owedResults.length > 0) return;
      const unclaimed = heldUpdates.splice(0).filter((update) => !claimIdleUpdate(update));
      if (unclaimed.length > 0) host.releaseClaimedUpdates(unclaimed);
    };

    /**
     * A prompt sent after the user stopped a Hermes turn waits until that turn ended (gateway/session_authority.py
     * runs one turn at a time), so the stopped turn's rest, its turn end and `message.complete`'s trail arrive while
     * the prompt runs. Returns true for an update of the stopped turn, which stays hidden.
     */
    const dropStoppedTurnUpdate = (stopped: Continuation, update: SessionUpdate): boolean => {
      const kind = update.sessionUpdate ?? '';
      if (stopped.ending) {
        const toolCallId = toolCallIdOf(update);
        const trail = (kind === 'agent_message_chunk' && stopped.lastMessageId !== null && update.messageId === stopped.lastMessageId)
          || (kind === 'tool_call_update' && toolCallId !== null && stopped.toolCalls.has(toolCallId)
            && isAcpToolCallTerminalStatus(update.status));
        if (trail) return true;
        clearTimers(stopped);
        continuation = null;
        logger.debug(`[HermesContinuation] The Hermes turn Happier stopped ended; ${stopped.turnId} retired`);
        return false;
      }
      if (kind === 'config_option_update' && stopped.afterUsage) {
        stopped.afterUsage = false;
        stopped.ending = true;
        return false;
      }
      stopped.afterUsage = kind === 'usage_update';
      if (!GENERATION_PROGRESS_UPDATES.has(kind) && kind !== 'usage_update') return false;
      if (kind === 'agent_message_chunk' && typeof update.messageId === 'string') stopped.lastMessageId = update.messageId;
      const toolCallId = toolCallIdOf(update);
      if (toolCallId) recordToolCall(stopped.toolCalls, toolCallId, update);
      restartStallTimer(stopped);
      logger.debug(`[HermesContinuation] Dropping ${kind} from the Hermes turn Happier stopped`);
      return true;
    };

    /** Hermes's next turn read before the host can admit it: held while it still owes a result. */
    const holdNextTurn = (update: SessionUpdate): boolean => {
      if (!GENERATION_PROGRESS_UPDATES.has(update.sessionUpdate ?? '') || owedResults.length === 0) return false;
      heldUpdates.push(update);
      return true;
    };

    /** No prompt runs: a prompt stopped before its response leaves no turn-end state for the next one. */
    const forgetPromptTurn = () => {
      promptAfterUsage = false;
      promptTurnEnded = false;
      promptAnswered = false;
    };

    /** The host ended a continuation it still owned (user stop, denied permission or failure). */
    const endHostedContinuation = () => {
      const open = continuation;
      if (!open?.sink || open.pendingFinish) return;
      // Hermes cannot cancel a turn it started on its own, so the rest of that turn is dropped until it ends.
      logger.debug(`[HermesContinuation] Happier ended ${open.turnId}; dropping the rest of that Hermes turn`);
      clearTimers(open);
      // The host releases the calls now; their ids stay to recognize the failed calls the turn's end flushes.
      host.releaseToolCalls([...open.toolCalls.keys()]);
      const dropping: Continuation = { ...open, sink: null, settleTimer: null, stallTimer: null, pendingFinish: null };
      continuation = dropping;
      if (dropping.ending) armSettleTimer(dropping);
      restartStallTimer(dropping);
    };

    return {
      cancelsPromptOnly: true,
      async catchUp(input) {
        if (input?.promptAnswered) promptAnswered = true;
        if (isLive() && !input?.foregroundActive && !input?.promptPending) {
          forgetPromptTurn();
          releaseHeldUpdates();
          // A permission request can be the first sign of the resumed turn.
          if (input?.permissionToolCallId) admitContinuation({ sessionUpdate: 'tool_call', toolCallId: input.permissionToolCallId });
        }
        await deliveryTail;
      },
      claimLiveUpdate(update, { foregroundActive, promptPending = false }) {
        if (!isLive()) return false;
        if (heldUpdates.length > 0) {
          // Keep Hermes's next turn in arrival order behind what is already held.
          heldUpdates.push(update);
          if (!foregroundActive && !promptPending) releaseHeldUpdates();
          return true;
        }
        const stopped = continuation && !continuation.sink ? continuation : null;
        if (foregroundActive && stopped && dropStoppedTurnUpdate(stopped, update)) return true;
        if (foregroundActive) return claimPromptUpdate(update);
        if (promptPending && !promptAnswered) {
          // Happier already ended this prompt (stop, failure); Hermes is still ending its turn: not Hermes's own work.
          if (update.sessionUpdate === 'config_option_update') logger.debug('[HermesContinuation] The prompt Happier ended reached its Hermes turn end');
          return false;
        }
        // The prompt answered but its RPC has not settled: the host cannot admit Hermes's next turn yet.
        if (promptPending) return holdNextTurn(update);
        return claimIdleUpdate(update);
      },
      onTurnFinished() {
        forgetPromptTurn();
        releaseToolCalls(foregroundToolCalls);
        endHostedContinuation();
      },
      dispose() {
        disposed = true;
        if (continuation) clearTimers(continuation);
        if (silentTurnEnd) clearTimeout(silentTurnEnd);
        silentTurnEnd = null;
        continuation = null;
        heldUpdates.length = 0;
        owedResults.length = 0;
        foregroundToolCalls.clear();
      },
    };
  };
}

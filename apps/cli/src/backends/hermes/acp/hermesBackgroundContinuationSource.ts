import type { AcpTurnOutcome } from '@/agent/acp/backend/turn/_types';
import type { AcpProviderTurnSink, AcpProviderTurnSourceFactory } from '@/agent/acp/backend/turn/providerTurns';
import { asRecord } from '@/agent/acp/updates/content';
import { isAcpToolCallTerminalStatus } from '@/agent/acp/updates/toolCalls/types';
import type { SessionUpdate } from '@/agent/acp/updates/types';
import { logger } from '@/ui/logger';

/** `initialize` `agentInfo.name` of `hermes acp` (hermes-agent `acp_adapter/gateway_server.py`, `acp_adapter/server.py`). */
export const HERMES_ACP_AGENT_NAME = 'hermes-agent';

/** Quiet period after assistant output and a usage report with no open tool calls. */
const GENERATION_SETTLE_MS = 1_999;
/** Ends a continuation that has neither an open tool call nor Hermes output for this long. */
const CONTINUATION_STALL_MS = 299_993;
const COMPLETED_CONTINUATION: AcpTurnOutcome = { kind: 'completed', stopReason: 'end_turn' };
/** Updates showing that Hermes is still generating or running tools; session metadata updates are not progress. */
const GENERATION_PROGRESS_UPDATES = new Set([
  'user_message_chunk', 'agent_message_chunk', 'agent_thought_chunk', 'tool_call', 'tool_call_update', 'plan',
]);
/** Updates that open a model turn. A late `tool_call_update` only continues a call an earlier turn showed. */
const CONTINUATION_START_UPDATES = new Set(['agent_message_chunk', 'agent_thought_chunk', 'tool_call', 'plan']);
/** Hermes titles a tool call `<tool_name>` or `<tool_name>: <preview>` (hermes-agent `acp_adapter/tools.py` `build_tool_title`). */
const DELEGATE_TOOL_NAME = 'delegate_task';
/**
 * Start of the background dispatch handle `json.dumps` writes (hermes-agent `tools/delegate_tool_dispatch.py`
 * `_dispatched_payload`). Hermes cuts ACP tool content at 5000 characters, which can leave it unparseable.
 */
const DISPATCH_PAYLOAD_PREFIX = '{"status": "dispatched", "mode": "background"';

type ToolCallState = {
  status: SessionUpdate['status'];
  isDelegation: boolean;
  /** Messages Hermes injects later for this call: one per async unit the dispatch handle lists. */
  dispatchedUnits: number;
};
type ToolCalls = Map<string, ToolCallState>;

type Continuation = {
  readonly turnId: string;
  readonly sink: AcpProviderTurnSink;
  /** Every call the continuation started, so delegations it dispatches can resume Hermes again. */
  readonly toolCalls: ToolCalls;
  /** A usage report can only start settlement after new assistant output. */
  sawAssistantOutput: boolean;
  /** Usage followed the latest assistant output: a trailing reply remainder settles again on its own. */
  settling: boolean;
  /** The finish queued behind earlier deliveries; output that arrives before it runs cancels it. */
  pendingFinish: object | null;
  settleTimer: ReturnType<typeof setTimeout> | null;
  stallTimer: ReturnType<typeof setTimeout> | null;
};

export type HermesBackgroundContinuationTiming = Readonly<{
  generationSettleMs?: number;
  stallMs?: number;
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

/** Async units a completed `delegate_task` call dispatched; 0 when it ran in the foreground or was refused. */
function dispatchedUnitsOf(update: SessionUpdate): number {
  if (update.status !== 'completed') return 0;
  const text = toolContentText(update.content).trim();
  if (!text.startsWith(DISPATCH_PAYLOAD_PREFIX)) return 0;
  let handle: Record<string, unknown> | null = null;
  try {
    handle = asRecord(JSON.parse(text));
  } catch {
    // Content Hermes truncated still names a dispatch; its unit list is gone, and every call has at least one.
    return 1;
  }
  return Array.isArray(handle?.units) && handle.units.length > 0 ? handle.units.length : 1;
}

function recordToolCall(toolCalls: ToolCalls, toolCallId: string, update: SessionUpdate): void {
  const previous = toolCalls.get(toolCallId);
  if (isAcpToolCallTerminalStatus(previous?.status)) return;
  const isDelegation = previous?.isDelegation === true || (update.sessionUpdate === 'tool_call' && isDelegationTitle(update.title));
  toolCalls.set(toolCallId, {
    status: update.status ?? previous?.status,
    isDelegation,
    dispatchedUnits: isDelegation ? dispatchedUnitsOf(update) : 0,
  });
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
 * the prompt ends. When the subagents finish, Hermes injects their result between prompts and runs a model turn on
 * its own (hermes-agent `gateway/run_notifications.py`), streamed as plain session updates with no ACP start or end
 * frame (`acp_adapter/gateway_reply.py`). Only a dispatch a live turn showed admits such a turn, one per async unit;
 * it ends after a quiet period following assistant output and a usage report with no open tool calls.
 */
export function createHermesBackgroundContinuationSource(
  timing: HermesBackgroundContinuationTiming = {},
): AcpProviderTurnSourceFactory {
  const generationSettleMs = timing.generationSettleMs ?? GENERATION_SETTLE_MS;
  const stallMs = timing.stallMs ?? CONTINUATION_STALL_MS;
  return async (host) => {
    const foregroundToolCalls: ToolCalls = new Map();
    /** Registered continuation ids in dispatch order. ACP does not say which unit a resumed turn reports. */
    const pendingDispatches: string[] = [];
    let continuation: Continuation | null = null;
    let continuationCount = 0;
    let deliveryTail = Promise.resolve();
    let disposed = false;
    let failed = false;

    const isLive = () => !disposed && !failed && !host.signal.aborted;

    /** Register every async unit the calls dispatched as a continuation of its call, then release every witness. */
    const retainDispatches = (toolCalls: ToolCalls) => {
      for (const [toolCallId, { dispatchedUnits }] of toolCalls) {
        for (let unit = 1; unit <= dispatchedUnits; unit++) {
          const id = dispatchedUnits === 1 ? toolCallId : `${toolCallId}#${unit}`;
          if (host.registerContinuation({ id, parentToolCallId: toolCallId })) pendingDispatches.push(id);
        }
      }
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
        retainDispatches(open.toolCalls);
        await open.sink.finish(outcome);
      });
    };

    const armSettleTimer = (open: Continuation) => {
      if (open.settleTimer || open.pendingFinish) return;
      open.settleTimer = startTimer(generationSettleMs, () => finish(open, COMPLETED_CONTINUATION, 'assistant output went quiet'));
    };

    const restartStallTimer = (open: Continuation) => {
      if (open.stallTimer) clearTimeout(open.stallTimer);
      const onStall = () => {
        if (hasOpenToolCall(open.toolCalls)) {
          open.stallTimer = startTimer(stallMs, onStall);
          return;
        }
        logger.warn('[HermesContinuation] Hermes stopped reporting progress; ending its continuation');
        finish(open, { kind: 'timed_out', capMs: stallMs }, 'stalled');
      };
      open.stallTimer = startTimer(stallMs, onStall);
    };

    const observeProgress = (open: Continuation, update: SessionUpdate, toolCallId: string | null) => {
      if (update.sessionUpdate === 'usage_update') {
        // Hermes also reports usage after each tool call and model request.
        if (open.sawAssistantOutput && !hasOpenToolCall(open.toolCalls)) {
          open.settling = true;
          armSettleTimer(open);
        }
        return;
      }
      // Progress that arrives before a queued finish runs belongs to the same continuation.
      open.pendingFinish = null;
      clearSettleTimer(open);
      if (toolCallId || update.sessionUpdate === 'agent_thought_chunk' || update.sessionUpdate === 'user_message_chunk') {
        open.sawAssistantOutput = false;
        open.settling = false;
      } else if (update.sessionUpdate === 'agent_message_chunk') {
        open.sawAssistantOutput = true;
        // The settled reply's unstreamed remainder follows the turn's last usage report.
        if (open.settling && !hasOpenToolCall(open.toolCalls)) armSettleTimer(open);
      }
      restartStallTimer(open);
    };

    const deliver = (open: Continuation, update: SessionUpdate) => {
      const toolCallId = toolCallIdOf(update);
      if (toolCallId) recordToolCall(open.toolCalls, toolCallId, update);
      observeProgress(open, update, toolCallId);
      enqueue(() => open.sink.update(update));
    };

    /** Open a turn for the oldest dispatch still owed a result; nothing else can own Hermes's unprompted work. */
    const admitContinuation = (): Continuation | null => {
      const id = pendingDispatches[0];
      if (continuation || id === undefined) return continuation;
      const turnId = `hermes-continuation-${continuationCount + 1}`;
      const sink = host.beginContinuation({ id, turnId });
      if (!sink) return null;
      pendingDispatches.shift();
      continuationCount += 1;
      logger.debug(`[HermesContinuation] Hermes resumed on its own as ${turnId} for ${id}`);
      const open: Continuation = {
        turnId, sink, toolCalls: new Map(), sawAssistantOutput: false, settling: false,
        pendingFinish: null, settleTimer: null, stallTimer: null,
      };
      continuation = open;
      restartStallTimer(open);
      return open;
    };

    return {
      async catchUp(input) {
        // A permission request can be the first sign of the resumed turn.
        if (isLive() && input?.permissionToolCallId && !input.foregroundActive) admitContinuation();
        await deliveryTail;
      },
      claimLiveUpdate(update, { foregroundActive }) {
        if (!isLive()) return false;
        if (foregroundActive) {
          const toolCallId = toolCallIdOf(update);
          if (toolCallId) recordToolCall(foregroundToolCalls, toolCallId, update);
          return false;
        }
        const kind = update.sessionUpdate ?? '';
        const open = continuation ?? (CONTINUATION_START_UPDATES.has(kind) ? admitContinuation() : null);
        if (!open || (kind !== 'usage_update' && !GENERATION_PROGRESS_UPDATES.has(kind))) return false;
        deliver(open, update);
        return true;
      },
      onTurnFinished() {
        // Hermes keeps background delegations running when a prompt is cancelled; their results still re-enter.
        retainDispatches(foregroundToolCalls);
      },
      dispose() {
        disposed = true;
        if (continuation) clearTimers(continuation);
        continuation = null;
        pendingDispatches.length = 0;
        foregroundToolCalls.clear();
      },
    };
  };
}

import type { AcpTurnOutcome } from './_types';
import type { SessionUpdate } from '../../updates/types';

export type AcpProviderTurnSink = Readonly<{
  update(update: SessionUpdate): Promise<void>;
  finish(outcome: AcpTurnOutcome): Promise<void>;
}>;

export type AcpProviderTurnSourceHost = Readonly<{
  sessionId: string;
  cwd: string;
  env: NodeJS.ProcessEnv;
  /** Version advertised by this ACP peer during initialize. */
  agentVersion?: string;
  signal: AbortSignal;
  registerContinuation(input: Readonly<{ id: string; parentToolCallId: string; keepToolCallOpen?: boolean }>): boolean;
  beginContinuation(input: Readonly<{ id?: string; turnId: string }>): AcpProviderTurnSink | null;
  /** Registered continuations the provider no longer owes; their admitted policies stop shaping background work. */
  releaseContinuations(ids: readonly string[]): void;
  /** The native journal has crossed the parent terminal and all task registrations. */
  releaseToolCalls(toolCallIds: readonly string[]): void;
  /** Return claimed live updates that no continuation will publish to generic handling, in arrival order. */
  releaseClaimedUpdates(updates: readonly SessionUpdate[]): void;
  fail(error: Error): void;
}>;

export type AcpProviderTurnSource = Readonly<{
  /**
   * `promptAnswered`: the running prompt's response arrived; the host has not finalized that turn yet.
   * `promptPending`: a prompt RPC is still open, including one the host already ended (stop, failure).
   */
  catchUp(input?: Readonly<{
    permissionToolCallId?: string; foregroundActive?: boolean; promptAnswered?: boolean; promptPending?: boolean; signal?: AbortSignal;
  }>): Promise<void>;
  /**
   * Offer a live, non-replayed ACP update for the active session before generic turn filtering.
   * Returning true transfers it to the source, which must publish it through an admitted continuation sink
   * or hand it back with `releaseClaimedUpdates`.
   */
  claimLiveUpdate?(update: SessionUpdate, context: Readonly<{ foregroundActive: boolean; promptPending?: boolean }>): boolean;
  /**
   * Stop interrupts only the running turn with ACP `session/cancel`, and ends an open continuation in Happier alone;
   * work the agent keeps in the background stays with the agent. Without it, Stop closes or reloads the native session.
   */
  cancelsPromptOnly?: boolean;
  /** Live provider work can overlap a prompt without identifying which input produced a request. */
  hasUnattributedWork?(): boolean;
  /** Capture live work before the host abandons the prompt's unresolved calls. */
  onTurnFinished?(outcome: AcpTurnOutcome): void;
  dispose(): void | Promise<void>;
}>;

export type AcpProviderTurnSourceFactory = (
  host: AcpProviderTurnSourceHost,
) => Promise<AcpProviderTurnSource>;

import type { AcpProviderTurnSourceFactory } from '@/agent/acp/backend/turn/providerTurns';
import { createHermesBackgroundContinuationSource, HERMES_ACP_AGENT_NAME } from '@/backends/hermes/acp/hermesBackgroundContinuationSource';

/**
 * Provider-owned work a configured backend's agent starts on its own. A configured command can run any agent, so the
 * source is chosen from the identity the agent reports in ACP `initialize`.
 */
export function resolveConfiguredAcpProviderTurnSource(
  agent: Readonly<{ name: string | null; version: string | null }>,
): AcpProviderTurnSourceFactory | undefined {
  switch (agent.name) {
    case HERMES_ACP_AGENT_NAME:
      return createHermesBackgroundContinuationSource();
    default:
      return undefined;
  }
}

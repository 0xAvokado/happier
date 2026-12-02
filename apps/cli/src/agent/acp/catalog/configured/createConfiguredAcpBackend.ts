import { createAcpBackend } from '@/agent/acp/createAcpBackend';
import type { AcpBackend, AcpPermissionHandler } from '@/agent/acp/AcpBackend';
import { HAPPIER_SESSION_ID_ENV_KEY, withCurrentHappierSessionId } from '@/agent/runtime/session/currentSessionIdEnv';
import type { AgentFactoryOptions, McpServerConfig } from '@/agent/core';
import type { PermissionMode } from '@/api/types';
import { createHermesBackgroundContinuationSource, HERMES_ACP_AGENT_NAME } from '@/backends/hermes/acp/hermesBackgroundContinuationSource';

import type { ResolvedConfiguredAcpBackend } from './resolveConfiguredAcpBackendFromAccountSettings';
import { resolveAcpCatalogTransportHandler } from '../transport/resolveAcpCatalogTransportHandler';

export type ConfiguredAcpBackendOptions = AgentFactoryOptions & Readonly<{
  backend: ResolvedConfiguredAcpBackend;
  launchEnv: Readonly<Record<string, string>>;
  happierSessionId?: string;
  mcpServers?: Record<string, McpServerConfig>;
  permissionHandler?: AcpPermissionHandler;
  permissionMode?: PermissionMode;
  getPermissionMode?: () => PermissionMode | null | undefined;
}>;

export function createConfiguredAcpBackend(options: ConfiguredAcpBackendOptions): AcpBackend {
  const env = { ...options.env, ...options.launchEnv, NODE_ENV: 'production', DEBUG: '' };
  return createAcpBackend({
    agentName: options.backend.backendId,
    cwd: options.cwd,
    command: options.backend.command,
    args: [...options.backend.args],
    env: options.happierSessionId !== undefined
      ? withCurrentHappierSessionId(env, options.happierSessionId)
      : env,
    // The process adapter merges ambient env again; clear caller identity before explicit overrides.
    unsetEnv: options.happierSessionId !== undefined ? [HAPPIER_SESSION_ID_ENV_KEY] : undefined,
    mcpServers: options.mcpServers,
    permissionHandler: options.permissionHandler,
    permissionMode: options.permissionMode,
    getPermissionMode: options.getPermissionMode,
    transportHandler: resolveAcpCatalogTransportHandler(options.backend.transportProfile, options.backend.backendId),
    declaredSessionLoadSupport: options.backend.capabilities.supportsLoadSession,
    // A configured command can run any agent; behavior specific to one is keyed by the identity it reports.
    providerTurnSourceForAgent: ({ name }) => name === HERMES_ACP_AGENT_NAME
      ? createHermesBackgroundContinuationSource()
      : undefined,
  });
}

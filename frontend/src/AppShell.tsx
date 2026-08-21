/**
 * AppShell — top-level layout container (docs/09_UIUX_BRIEF.docx §2.2).
 *
 * Structure: TopBar → SideNav → ContextBar → DegradedStateBanner → main canvas
 *
 * Rules (AGENTS.md §24 / §11):
 *   - TopBar shows connection state (WebSocket) and sim status.
 *   - SideNav shows current route as active.
 *   - ContextBar shows zone/sim-time when a zone is selected.
 *   - DegradedStateBanner is persistent when backend is unavailable or forecast stale.
 *   - Never show "Normal" when data is stale.
 */

import type { ReactNode, ReactElement } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { fetchHealth, fetchSimulationStatus } from './api';
import { DegradedStateBanner } from './components';
import { useApi, useWebSocket } from './hooks';


/* ───────────────────── Icons ───────────────────── */
// Minimal inline SVG icons — no dependency required.
const Icon = {
  zones: () => (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
      <rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/>
      <rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/>
    </svg>
  ),
  prediction: () => (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
      <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
    </svg>
  ),
  trace: () => (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
      <circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4"/>
    </svg>
  ),
  history: () => (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
      <polyline points="12 20 12 10"/><polyline points="18 20 18 4"/><polyline points="6 20 6 16"/>
    </svg>
  ),
  engineering: () => (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
      <path d="M12 20h9M16.5 3.5a2.121 2.121 0 013 3L7 19l-4 1 1-4L16.5 3.5z"/>
    </svg>
  ),
  dot: (color: string) => (
    <svg width="8" height="8" viewBox="0 0 8 8" aria-hidden="true">
      <circle cx="4" cy="4" r="4" fill={color}/>
    </svg>
  ),
};

/* ───────────────────── TopBar ───────────────────── */
function TopBar({ connected }: { connected: boolean }) {
  const { data: health } = useApi(fetchHealth, 10000);
  const { data: simStatus } = useApi(fetchSimulationStatus, 3000);

  return (
    <header className="app-topbar" role="banner">
      {/* Brand */}
      <div className="flex-row gap-2" style={{ marginRight: 'auto' }}>
        <span style={{ fontWeight: 700, fontSize: 15, letterSpacing: '-0.3px' }}>AquaSence AI</span>
        <span className="text-micro text-muted" style={{ marginTop: 1 }}>SIH 2026 · Team Rocket</span>
      </div>

      {/* Sim status indicator */}
      {simStatus && simStatus.status !== 'idle' && (
        <div className="flex-row gap-2" style={{ fontSize: 12, color: 'var(--ink-muted)' }}>
          {Icon.dot(simStatus.status === 'running' ? 'var(--success)' : 'var(--warning)')}
          <span className="text-mono" style={{ fontSize: 11 }}>
            {simStatus.status.toUpperCase()} · {simStatus.scenario ?? '?'}
          </span>
        </div>
      )}

      {/* Backend health */}
      {health && (
        <div className="flex-row gap-2" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
          {Icon.dot(health.status === 'ok' ? 'var(--success)' : 'var(--warning)')}
          <span>Backend {health.status}</span>
        </div>
      )}

      {/* WebSocket connection */}
      <div
        className="flex-row gap-1"
        style={{ fontSize: 11, color: connected ? 'var(--success)' : 'var(--ink-muted)' }}
        aria-label={`WebSocket ${connected ? 'connected' : 'disconnected'}`}
        title={`WebSocket: ${connected ? 'connected' : 'disconnected'}`}
      >
        {Icon.dot(connected ? 'var(--success)' : 'var(--rule)')}
        <span className="sr-only">{connected ? 'Live' : 'Disconnected'}</span>
        <span aria-hidden="true">{connected ? 'Live' : '—'}</span>
      </div>
    </header>
  );
}

/* ───────────────────── SideNav ───────────────────── */
function SideNav({ zoneId }: { zoneId?: string }) {
  const location = useLocation();
  const navigate = useNavigate();

  const isActive = (path: string) => location.pathname === path || location.pathname.startsWith(path + '/');

  const NavLink = ({
    to,
    icon: IconComp,
    label,
  }: {
    to: string;
    icon: () => ReactElement;
    label: string;
  }) => (
    <button
      type="button"
      className={`sidenav-link${isActive(to) ? ' active' : ''}`}
      onClick={() => navigate(to)}
      aria-current={isActive(to) ? 'page' : undefined}
    >
      <IconComp />
      {label}
    </button>
  );

  return (
    <nav className="app-sidenav" aria-label="Primary navigation">
      <div className="sidenav-section">
        <div className="sidenav-label">Operations</div>
        <NavLink to="/zones" icon={Icon.zones} label="Zone Overview" />
        {zoneId && (
          <>
            <NavLink to={`/zones/${zoneId}`} icon={Icon.zones} label={`Zone: ${zoneId}`} />
            <NavLink to={`/zones/${zoneId}/prediction`} icon={Icon.prediction} label="24h Prediction" />
            <NavLink to={`/zones/${zoneId}/decision`} icon={Icon.trace} label="Decision Trace" />
            <NavLink to={`/zones/${zoneId}/history`} icon={Icon.history} label="History" />
          </>
        )}
      </div>
      <div className="sidenav-section">
        <div className="sidenav-label">Prototype</div>
        <NavLink to="/engineering" icon={Icon.engineering} label="Engineering" />
      </div>
      <div style={{ flex: 1 }} />
      <div style={{ padding: '12px 16px', borderTop: '1px solid var(--rule)' }}>
        <div className="text-micro text-muted">V1 Prototype</div>
        <div className="text-micro text-muted">Simulation-driven</div>
        <div className="text-micro text-muted" style={{ marginTop: 4 }}>
          All values are simulated. Not field validated.
        </div>
      </div>
    </nav>
  );
}

/* ───────────────────── ContextBar ───────────────────── */
function ContextBar({ zoneId }: { zoneId?: string }) {
  const { data: simStatus } = useApi(fetchSimulationStatus, 3000);

  return (
    <div className="app-contextbar" role="complementary" aria-label="Context bar">
      {zoneId ? (
        <>
          <span className="text-micro text-muted">ZONE</span>
          <strong style={{ fontSize: 13 }}>{zoneId}</strong>
          <span className="rule-v" />
        </>
      ) : (
        <>
          <span className="text-micro text-muted">ALL ZONES</span>
          <span className="rule-v" />
        </>
      )}
      <span className="text-micro text-muted">SIM TIME</span>
      <span className="text-mono" style={{ fontSize: 12 }}>
        {simStatus?.sim_time?.replace('T', ' ').slice(0, 16) ?? '—'}
      </span>
      <span className="rule-v" />
      <span className="text-micro text-muted">STEP</span>
      <span className="text-mono" style={{ fontSize: 12 }}>
        {simStatus?.step_count ?? '—'}
      </span>
    </div>
  );
}

/* ───────────────────── DegradedStateStrip ───────────────────── */
function DegradedStateStrip() {
  const { data: health } = useApi(fetchHealth, 10000);

  if (!health) return null;
  if (health.status === 'ok' && health.simulation.status !== 'idle') return null;

  if (health.status !== 'ok') {
    return (
      <DegradedStateBanner
        message={`System degraded — check backend. Database: ${health.database}`}
        severity="danger"
      />
    );
  }

  return null;
}

/* ───────────────────── AppShell ───────────────────── */
interface AppShellProps {
  children: ReactNode;
}

// Helper hook to extract zoneId from current URL
function useCurrentZoneId(): string | undefined {
  // We parse the URL pattern /zones/:zoneId/*
  const location = useLocation();
  const match = location.pathname.match(/^\/zones\/([^/]+)/);
  return match?.[1];
}

function AppShellInner({ children }: AppShellProps) {
  const { connected } = useWebSocket();
  const zoneId = useCurrentZoneId();

  return (
    <div className="app-shell">
      <TopBar connected={connected} />
      <DegradedStateStrip />
      <div className="app-body">
        <SideNav zoneId={zoneId} />
        <main className="app-main" id="main-content">
          <ContextBar zoneId={zoneId} />
          <div className="app-canvas">
            {children}
          </div>
        </main>
      </div>
    </div>
  );
}

export { AppShellInner as AppShell };

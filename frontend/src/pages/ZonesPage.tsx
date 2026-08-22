/**
 * ZonesPage — Zone Overview Dashboard (Screen 02, /zones).
 * T9-07: Full scenario control panel with start/pause/resume/step/reset + sim time/step display.
 *
 * Shows ZoneList + ZoneStatusCard per the approved UI component structure.
 * Source of truth: docs/08_APP_FLOW.docx §Screen 2, docs/09_UIUX_BRIEF.docx §02.
 *
 * Rules:
 *   - Never show green "Normal" when data is stale.
 *   - Freshness always explicit.
 *   - SimulationControl operates the real backend simulation state.
 *   - All scenario seeds are fixed for reproducibility.
 */

import { useCallback, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  fetchScenarios,
  fetchSimulationStatus,
  fetchSummary,
  startSimulation,
  stepSimulation,
  resetSimulation,
  pauseSimulation,
  resumeSimulation,
} from '../api';
import { DegradedStateBanner, MetricBlock, Panel, StatusChip, ValveIndicator } from '../components';
import { useApi } from '../hooks';
import type { DashboardSummary } from '../types';

function deriveZoneStatus(data: DashboardSummary | null) {
  if (!data || data.status === 'degraded') return 'stale' as const;
  const d = data.data;
  if (!d) return 'stale' as const;
  if (d.delivery_anomaly) return 'danger' as const;
  if (d.valve_state === 'OPEN') return 'irrigating' as const;
  if (d.depletion_mm != null && d.raw_mm != null && d.depletion_mm >= d.raw_mm) return 'warning' as const;
  return 'normal' as const;
}

/* ── Simulation Control Panel (T9-07) ───────────────────── */
function SimControlPanel({
  onRefresh,
}: {
  onRefresh: () => void;
}) {
  const { data: simStatus, refresh: refreshStatus } = useApi(fetchSimulationStatus, 1000);
  const { data: scenariosData } = useApi(fetchScenarios, 0);

  const [busy, setBusy] = useState(false);
  const [lastAction, setLastAction] = useState<string | null>(null);

  const run = useCallback(async (fn: () => Promise<unknown>, label: string) => {
    setBusy(true);
    setLastAction(label);
    try {
      await fn();
      // Immediately refresh both sim status (step count / sim time) AND parent summary.
      // Without this, step_count stays stale until the next 1s auto-poll fires.
      refreshStatus();
      onRefresh();
    } finally {
      setBusy(false);
    }
  }, [onRefresh, refreshStatus]);

  const isIdle    = simStatus?.status === 'idle';
  const isRunning = simStatus?.status === 'running';
  const isPaused  = simStatus?.status === 'paused';
  const isActive  = isRunning || isPaused;

  const simTimeDisplay = simStatus?.sim_time
    ? simStatus.sim_time.replace('T', ' ').slice(0, 16)
    : '—';

  return (
    <Panel title="Scenario Controls">
      {/* ── Status strip ── */}
      <div
        style={{
          display: 'flex',
          gap: 16,
          flexWrap: 'wrap',
          alignItems: 'center',
          background: 'var(--soft-surface)',
          border: '1px solid var(--rule)',
          borderRadius: 'var(--radius)',
          padding: '8px 14px',
          marginBottom: 16,
          fontSize: 12,
        }}
      >
        <div>
          <div className="text-micro text-muted">STATUS</div>
          <div className="text-mono" style={{ fontWeight: 600 }}>
            {simStatus?.status?.toUpperCase() ?? 'LOADING'}
          </div>
        </div>

        {simStatus?.scenario && (
          <>
            <div style={{ width: 1, height: 28, background: 'var(--rule)' }} />
            <div>
              <div className="text-micro text-muted">SCENARIO</div>
              <div className="text-mono">{simStatus.scenario}</div>
            </div>
          </>
        )}

        <div style={{ width: 1, height: 28, background: 'var(--rule)' }} />
        <div>
          <div className="text-micro text-muted">SIM TIME</div>
          <div className="text-mono">{simTimeDisplay}</div>
        </div>

        <div style={{ width: 1, height: 28, background: 'var(--rule)' }} />
        <div>
          <div className="text-micro text-muted">STEP</div>
          <div className="text-mono">{simStatus?.step_count ?? '—'}</div>
        </div>

        {lastAction && busy && (
          <div style={{ marginLeft: 'auto', fontSize: 11, color: 'var(--ink-muted)' }}>
            ↻ {lastAction}…
          </div>
        )}
      </div>

      {/* ── Running controls ── */}
      {isActive && (
        <div
          style={{
            display: 'flex',
            gap: 8,
            flexWrap: 'wrap',
            alignItems: 'center',
            marginBottom: 16,
          }}
        >
          {isRunning && (
            <>
              <button
                className="btn btn-secondary btn-sm"
                onClick={() => { void run(() => stepSimulation(1), 'Step +1h'); }}
                disabled={busy}
                type="button"
                id="ctrl-step-1h"
              >
                Step +1h
              </button>
              <button
                className="btn btn-secondary btn-sm"
                onClick={() => { void run(() => stepSimulation(24), 'Step +24h'); }}
                disabled={busy}
                type="button"
                id="ctrl-step-24h"
              >
                Step +24h
              </button>
              <button
                className="btn btn-ghost btn-sm"
                onClick={() => { void run(pauseSimulation, 'Pause'); }}
                disabled={busy}
                type="button"
                id="ctrl-pause"
              >
                Pause
              </button>
            </>
          )}
          {isPaused && (
            <>
              <button
                className="btn btn-secondary btn-sm"
                onClick={() => { void run(resumeSimulation, 'Resume'); }}
                disabled={busy}
                type="button"
                id="ctrl-resume"
              >
                Resume
              </button>
              <button
                className="btn btn-secondary btn-sm"
                onClick={() => { void run(() => stepSimulation(1), 'Step +1h'); }}
                disabled={busy}
                type="button"
                id="ctrl-step-paused-1h"
              >
                Step +1h
              </button>
            </>
          )}
          <button
            className="btn btn-danger btn-sm"
            onClick={() => { void run(resetSimulation, 'Reset'); }}
            disabled={busy}
            type="button"
            id="ctrl-reset"
            style={{ marginLeft: 'auto' }}
          >
            Reset
          </button>
        </div>
      )}

      {/* ── Idle: scenario picker ── */}
      {isIdle && (
        <div className="flex-col gap-3">
          <p className="text-sm text-muted">
            Select a scenario to begin the simulation. All sensor values are simulated and clearly labelled.
          </p>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(240px, 1fr))',
              gap: 8,
            }}
          >
            {(scenariosData?.scenarios ?? []).map(scn => (
              <button
                key={scn.id}
                className="btn btn-secondary"
                style={{ flexDirection: 'column', alignItems: 'flex-start', gap: 4, padding: '10px 14px' }}
                onClick={() => { void run(() => startSimulation(scn.id, scn.seed), `Start ${scn.id}`); }}
                disabled={busy}
                type="button"
                id={`scenario-btn-${scn.id}`}
              >
                <div className="flex-row gap-2" style={{ width: '100%', justifyContent: 'space-between' }}>
                  <span className="text-micro text-muted">{scn.id}</span>
                  <span className="text-micro text-muted">seed {scn.seed}</span>
                </div>
                <span style={{ fontWeight: 600, fontSize: 13 }}>{scn.title}</span>
                <span className="text-micro text-muted">{scn.description}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* ── Simulation-driven disclaimer ── */}
      <p className="text-micro text-muted" style={{ marginTop: 12, borderTop: '1px solid var(--rule)', paddingTop: 8 }}>
        V1 Prototype — simulation-driven. All field values are simulated with deterministic seeds.
        Scenarios are reproducible with the same seed. Not field validated.
      </p>
    </Panel>
  );
}

/* ── ZonesPage ───────────────────────────────────────────── */
export function ZonesPage() {
  const { data: summary, loading, error, refresh } = useApi(fetchSummary, 3000);
  const { data: simStatus } = useApi(fetchSimulationStatus, 1000);
  const navigate = useNavigate();

  const zoneStatus = deriveZoneStatus(summary);
  const statusLabel: Record<string, string> = {
    normal: 'Normal',
    warning: 'Irrigation Required',
    danger: 'Delivery Fault',
    irrigating: 'Irrigating',
    stale: 'No Data',
    info: 'Predicted Irrigation',
  };

  return (
    <div className="flex-col gap-6">
      {/* Page header */}
      <div>
        <h1 className="text-heading">Zone Overview</h1>
        <p className="text-sm text-muted" style={{ marginTop: 4 }}>
          Simulation-driven prototype — all values are simulated
        </p>
      </div>

      {/* Errors */}
      {error && (
        <DegradedStateBanner
          message={`Backend unavailable — ${error}. Start the FastAPI backend to see live data.`}
          severity="danger"
        />
      )}

      {/* ── T9-07: Scenario controls ── */}
      <SimControlPanel onRefresh={refresh} />

      {/* Zone card */}
      {loading && !summary && (
        <div className="skeleton" style={{ height: 180 }} />
      )}

      {summary?.data && (
        <div
          className="panel"
          role="button"
          tabIndex={0}
          style={{ cursor: 'pointer' }}
          onClick={() => { navigate(`/zones/${summary.data!.zone_id}`); }}
          onKeyDown={e => { if (e.key === 'Enter') navigate(`/zones/${summary.data!.zone_id}`); }}
          aria-label={`Open zone ${summary.data.zone_id}`}
        >
          {/* ZoneStatusCard header */}
          <div className="panel-header">
            <div className="flex-row gap-3">
              <span className="text-subhead">{summary.data.zone_id}</span>
              <StatusChip state={zoneStatus} label={statusLabel[zoneStatus] ?? zoneStatus} />
            </div>
            <div className="flex-row gap-3">
              {simStatus?.sim_time && (
                <span className="text-micro text-muted font-mono">
                  {simStatus.sim_time.replace('T', ' ').slice(0, 16)}
                </span>
              )}
              <span className="text-micro text-muted">Tap to open →</span>
            </div>
          </div>

          {/* KPI metric grid */}
          <div className="metric-grid" style={{ borderRadius: 0, borderLeft: 0, borderRight: 0, borderBottom: 0 }}>
            <MetricBlock
              label="Root-Zone θ"
              value={summary.data.theta_current.toFixed(3)}
              unit="m³/m³"
              warning={zoneStatus === 'warning'}
            />
            <MetricBlock
              label="Field Capacity θ_FC"
              value={summary.data.theta_fc.toFixed(3)}
              unit="m³/m³"
            />
            <MetricBlock
              label="Depletion Dr"
              value={summary.data.depletion_mm?.toFixed(1) ?? null}
              unit="mm"
              warning={summary.data.depletion_mm != null && summary.data.raw_mm != null && summary.data.depletion_mm >= summary.data.raw_mm}
            />
            <MetricBlock
              label="RAW"
              value={summary.data.raw_mm?.toFixed(1) ?? null}
              unit="mm"
            />
            <MetricBlock
              label="ETc"
              value={summary.data.etc_mm_day?.toFixed(2) ?? null}
              unit="mm/d"
            />
            <MetricBlock
              label="Rainfall"
              value={summary.data.rainfall_mm.toFixed(1)}
              unit="mm"
            />
            <MetricBlock
              label="Temperature"
              value={summary.data.temperature_c.toFixed(1)}
              unit="°C"
            />
            <MetricBlock
              label="Humidity"
              value={summary.data.relative_humidity_pct.toFixed(0)}
              unit="%"
            />
          </div>

          {/* Valve state */}
          <div style={{ borderTop: '1px solid var(--rule)' }}>
            <ValveIndicator
              state={summary.data.valve_state}
              anomaly={summary.data.delivery_anomaly}
            />
          </div>
        </div>
      )}

      {summary?.status === 'degraded' && !loading && (
        <DegradedStateBanner
          message={summary.reason ?? 'Simulation not running. Select a scenario above to start.'}
        />
      )}
    </div>
  );
}

export default ZonesPage;

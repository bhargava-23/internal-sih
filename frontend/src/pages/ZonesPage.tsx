/**
 * ZonesPage — Zone Overview Dashboard (Screen 02, /zones).
 *
 * Shows ZoneList + ZoneStatusCard per the approved UI component structure.
 * Source of truth: docs/08_APP_FLOW.docx §Screen 2, docs/09_UIUX_BRIEF.docx §02.
 *
 * Rules:
 *   - Never show green "Normal" when data is stale.
 *   - Freshness always explicit.
 *   - SimulationControl allows starting/selecting a scenario.
 */

import { useCallback } from 'react';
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

export function ZonesPage() {
  const { data: summary, loading, error, refresh } = useApi(fetchSummary, 3000);
  const { data: simStatus } = useApi(fetchSimulationStatus, 3000);
  const { data: scenariosData } = useApi(fetchScenarios, 0);
  const navigate = useNavigate();

  const handleStart = useCallback(async (scenarioId: string) => {
    await startSimulation(scenarioId);
    refresh();
  }, [refresh]);

  const handleStep = useCallback(async () => {
    await stepSimulation(1);
    refresh();
  }, [refresh]);

  const handleStep24 = useCallback(async () => {
    await stepSimulation(24);
    refresh();
  }, [refresh]);

  const handleReset = useCallback(async () => {
    await resetSimulation();
    refresh();
  }, [refresh]);

  const isRunning = simStatus?.status === 'running';
  const isPaused = simStatus?.status === 'paused';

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
      <div className="flex-row" style={{ justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <div>
          <h1 className="text-heading">Zone Overview</h1>
          <p className="text-sm text-muted" style={{ marginTop: 4 }}>
            Simulation-driven prototype — all values are simulated
          </p>
        </div>
        <div className="flex-row gap-2">
          {isRunning && (
            <>
              <button className="btn btn-secondary btn-sm" onClick={handleStep} type="button">
                Step +1h
              </button>
              <button className="btn btn-secondary btn-sm" onClick={handleStep24} type="button">
                Step +24h
              </button>
              <button className="btn btn-ghost btn-sm" onClick={() => { void pauseSimulation().then(refresh); }} type="button">
                Pause
              </button>
            </>
          )}
          {isPaused && (
            <button className="btn btn-secondary btn-sm" onClick={() => { void resumeSimulation().then(refresh); }} type="button">
              Resume
            </button>
          )}
          {(isRunning || isPaused) && (
            <button className="btn btn-danger btn-sm" onClick={handleReset} type="button">
              Reset
            </button>
          )}
        </div>
      </div>

      {/* Errors */}
      {error && (
        <DegradedStateBanner
          message={`Backend unavailable — ${error}. Start the FastAPI backend to see live data.`}
          severity="danger"
        />
      )}

      {/* Simulation control — scenario picker when idle */}
      {simStatus?.status === 'idle' && (
        <Panel title="Start Demo Scenario">
          <div className="flex-col gap-3">
            <p className="text-sm text-muted">
              Select a scenario to begin the simulation. All sensor values are simulated.
            </p>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))', gap: 8 }}>
              {(scenariosData?.scenarios ?? []).map(scn => (
                <button
                  key={scn.id}
                  className="btn btn-secondary"
                  style={{ flexDirection: 'column', alignItems: 'flex-start', gap: 4, padding: '10px 14px' }}
                  onClick={() => { void handleStart(scn.id); }}
                  type="button"
                >
                  <div className="flex-row gap-2" style={{ width: '100%' }}>
                    <span className="text-micro text-muted">{scn.id}</span>
                  </div>
                  <span style={{ fontWeight: 600, fontSize: 13 }}>{scn.title}</span>
                  <span className="text-micro text-muted">{scn.description}</span>
                </button>
              ))}
            </div>
          </div>
        </Panel>
      )}

      {/* Simulation run status strip */}
      {simStatus && simStatus.status !== 'idle' && (
        <div
          className="flex-row gap-4"
          style={{
            background: 'var(--soft-surface)',
            border: '1px solid var(--rule)',
            borderRadius: 'var(--radius)',
            padding: '8px 14px',
            fontSize: 12,
          }}
        >
          <span className="text-micro text-muted">SCENARIO</span>
          <strong>{simStatus.scenario ?? '—'}</strong>
          <span className="rule-v" style={{ height: 16, margin: 0 }} />
          <span className="text-micro text-muted">SIM TIME</span>
          <span className="text-mono">{simStatus.sim_time ?? '—'}</span>
          <span className="rule-v" style={{ height: 16, margin: 0 }} />
          <span className="text-micro text-muted">STEPS</span>
          <span className="text-mono">{simStatus.step_count}</span>
          <span className="rule-v" style={{ height: 16, margin: 0 }} />
          <StatusChip
            state={isRunning ? 'irrigating' : isPaused ? 'warning' : 'stale'}
            label={simStatus.status.toUpperCase()}
          />
        </div>
      )}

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
            <span className="text-micro text-muted">Tap to open →</span>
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

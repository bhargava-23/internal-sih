/**
 * ZoneDetailPage — Zone Detail / Live State (Screen 03, /zones/:zoneId).
 *
 * Shows: CurrentStatePanel + AgronomicPanel + ActuationPanel + EnvironmentPanel + Timeline.
 * T9-05: Full actuation/water view with commanded vs actual clearly separated.
 *
 * Source of truth: docs/08_APP_FLOW.docx §Screen 3, docs/09_UIUX_BRIEF.docx §03.
 *
 * Rules:
 *   - "current state" and "predicted state" must be separate.
 *   - Moisture sensor invalid → show "Data Stale / Invalid", not green.
 *   - Do not recompute Layer 1 math.
 *   - Commanded vs actual values are always labelled and visually distinct.
 */

import { useParams, useNavigate, Link } from 'react-router-dom';
import { fetchZoneState, fetchDecision, fetchHistory, fetchSummary } from '../api';
import { DegradedStateBanner, MetricBlock, Panel, StatusChip, ThresholdBar, ValveIndicator } from '../components';
import { MiniChart } from '../MiniChart';
import { useApi } from '../hooks';
import type { HistoryEntry } from '../types';

/* ── Commanded vs actual row ─────────────────────────────── */
function CmdActualRow({
  label,
  commanded,
  actual,
  unit,
  anomaly = false,
}: {
  label: string;
  commanded: number | null | undefined;
  actual: number | null | undefined;
  unit: string;
  anomaly?: boolean;
}) {
  const fmt = (v: number | null | undefined) =>
    v != null ? v.toFixed(2) : '—';

  return (
    <div
      style={{
        display: 'grid',
        gridTemplateColumns: '130px 1fr 1fr',
        alignItems: 'center',
        gap: 8,
        padding: '6px 0',
        borderBottom: '1px solid var(--rule)',
        fontSize: 12,
      }}
    >
      <span className="text-micro text-muted">{label}</span>
      <div>
        <div className="text-micro text-muted" style={{ marginBottom: 2 }}>COMMANDED</div>
        <span className="text-mono">{fmt(commanded)} {unit}</span>
      </div>
      <div>
        <div className="text-micro text-muted" style={{ marginBottom: 2 }}>ACTUAL</div>
        <span
          className="text-mono"
          style={{ color: anomaly ? 'var(--danger)' : undefined, fontWeight: anomaly ? 600 : undefined }}
        >
          {fmt(actual)} {unit}
        </span>
      </div>
    </div>
  );
}

export function ZoneDetailPage() {
  const { zoneId = '' } = useParams<{ zoneId: string }>();
  const navigate = useNavigate();

  const { data: zone, loading: zoneLoading } = useApi(() => fetchZoneState(zoneId), 3000);
  const { data: decision } = useApi(fetchDecision, 3000);
  const { data: history } = useApi(() => fetchHistory(48), 3000);
  const { data: summary } = useApi(fetchSummary, 3000);

  const isDegraded = !zone || zone.status === 'degraded';

  // Build moisture timeline for mini-chart from history
  const moistureSeries = {
    id: 'theta',
    label: 'θ observed',
    points: (history?.history ?? []).map((e: HistoryEntry) => ({ t: e.sim_time, v: e.theta_current })),
    style: 'solid' as const,
    color: 'var(--ink)',
  };

  const hRules = zone?.soil
    ? [
        { value: zone.soil.theta_fc, label: 'FC', color: 'var(--info)' },
        { value: zone.soil.theta_wp, label: 'WP', color: 'var(--danger)' },
      ]
    : [];

  const decisionTriggered = decision?.decision?.triggered;
  const decisionWarning   = decision?.decision?.predictive_warning;

  const zoneStatus =
    !zone || zone.status === 'degraded' ? 'stale' as const
    : zone.hydraulic?.delivery_anomaly   ? 'danger' as const
    : zone.hydraulic?.valve_state === 'OPEN' ? 'irrigating' as const
    : decisionTriggered ? 'warning' as const
    : decisionWarning   ? 'info' as const
    : 'normal' as const;

  const statusLabel: Record<string, string> = {
    normal: 'Normal / Monitoring',
    warning: 'Irrigation Required',
    info: 'Predicted Irrigation',
    danger: 'Delivery Fault',
    irrigating: 'Irrigating',
    stale: 'Data Unavailable',
  };

  /* hydraulic computed values */
  const hyd = zone?.hydraulic;
  const flowRatio = hyd?.flow_ratio ?? (
    hyd && hyd.commanded_flow_l_min > 0
      ? hyd.actual_flow_l_min / hyd.commanded_flow_l_min
      : null
  );
  const verificationStatus =
    !hyd ? 'unavailable'
    : hyd.delivery_anomaly ? 'ANOMALY — actual delivery below threshold'
    : hyd.valve_state === 'CLOSED' ? 'Valve closed — no delivery'
    : flowRatio != null ? `Delivery OK (${(flowRatio * 100).toFixed(0)}% of commanded)`
    : 'Monitoring';

  return (
    <div className="flex-col gap-6">
      {/* Breadcrumb + header */}
      <div>
        <div className="flex-row gap-2 text-sm text-muted" style={{ marginBottom: 8 }}>
          <Link to="/zones" className="link-inline">All Zones</Link>
          <span>/</span>
          <span>{zoneId}</span>
        </div>
        <div className="flex-row" style={{ justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <div>
            <h1 className="text-heading">{zoneId}</h1>
            {zone?.scenario_id && (
              <p className="text-sm text-muted">Scenario: {zone.scenario_id}</p>
            )}
          </div>
          <div className="flex-row gap-2">
            <button className="btn btn-secondary btn-sm" onClick={() => navigate(`/zones/${zoneId}/prediction`)} type="button">
              View 24h forecast
            </button>
            <button className="btn btn-ghost btn-sm" onClick={() => navigate(`/zones/${zoneId}/decision`)} type="button">
              Why this decision?
            </button>
          </div>
        </div>
      </div>

      {/* Status strip */}
      <div className="flex-row gap-3">
        <StatusChip state={zoneStatus} label={statusLabel[zoneStatus] ?? zoneStatus} />
        {zone?.sim_time && (
          <span className="text-micro text-muted font-mono">Sim time: {zone.sim_time.replace('T', ' ').slice(0, 16)}</span>
        )}
        {decisionTriggered && (
          <span className="chip warning">Irrigation triggered by Layer 1</span>
        )}
        {decisionWarning && !decisionTriggered && (
          <span className="chip info">Predictive warning active</span>
        )}
      </div>

      {/* Degraded banner */}
      {isDegraded && (
        <DegradedStateBanner
          message={zone?.reason ?? 'Zone data unavailable. Start the simulation and select a scenario.'}
        />
      )}

      {zoneLoading && !zone && <div className="skeleton" style={{ height: 200 }} />}

      {/* ── Soil / Agronomic state ── */}
      {zone?.soil && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
          <Panel title="Root-Zone State">
            <div className="flex-col gap-4">
              <div className="metric-grid">
                <MetricBlock label="θ Current" value={zone.soil.theta_current.toFixed(4)} unit="m³/m³"
                  warning={decisionTriggered ?? false} />
                <MetricBlock label="θ_FC" value={zone.soil.theta_fc.toFixed(4)} unit="m³/m³" />
                <MetricBlock label="θ_WP" value={zone.soil.theta_wp.toFixed(4)} unit="m³/m³" />
                <MetricBlock label="Root depth" value={zone.soil.root_zone_depth_m.toFixed(2)} unit="m" />
              </div>

              <ThresholdBar
                theta={zone.soil.theta_current}
                thetaFC={zone.soil.theta_fc}
                thetaWP={zone.soil.theta_wp}
              />
            </div>
          </Panel>

          {/* ── Layer 1 calculated values ── */}
          {summary?.data && (
            <Panel title="Layer 1 Agronomic Values">
              <div className="metric-grid">
                <MetricBlock label="ET₀" value={summary.data.et0_mm_day?.toFixed(3) ?? null} unit="mm/d" />
                <MetricBlock label="Kc" value={summary.data.kc?.toFixed(3) ?? null} />
                <MetricBlock label="ETc" value={summary.data.etc_mm_day?.toFixed(3) ?? null} unit="mm/d" />
                <MetricBlock label="Depletion Dr" value={summary.data.depletion_mm?.toFixed(2) ?? null} unit="mm"
                  warning={summary.data.depletion_mm != null && summary.data.raw_mm != null && summary.data.depletion_mm >= summary.data.raw_mm} />
                <MetricBlock label="RAW" value={summary.data.raw_mm?.toFixed(2) ?? null} unit="mm" />
              </div>
              <p className="text-micro text-muted" style={{ marginTop: 8 }}>
                Layer 1 deterministic engine. Not recomputed in browser.
              </p>
            </Panel>
          )}
        </div>
      )}

      {/* ── T9-05: Actuation / Water Panel ── */}
      {zone?.soil && (
        <Panel title="Irrigation & Actuation">
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 24 }}>
            {/* Left: decision / water requirement */}
            <div className="flex-col gap-3">
              <div className="text-micro text-muted" style={{ marginBottom: 4, letterSpacing: '0.06em' }}>
                WATER REQUIREMENT (Layer 1 decision)
              </div>

              {decision?.decision ? (
                <>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                    <MetricBlock
                      label="Net irrigation"
                      value={decision.decision.net_irrigation_mm.toFixed(2)}
                      unit="mm"
                    />
                    <MetricBlock
                      label="Gross irrigation"
                      value={decision.decision.gross_irrigation_mm.toFixed(2)}
                      unit="mm"
                    />
                    <MetricBlock
                      label="Volume"
                      value={decision.decision.volume_l.toFixed(1)}
                      unit="L"
                    />
                    <MetricBlock
                      label="Commanded runtime"
                      value={decision.decision.runtime_min.toFixed(1)}
                      unit="min"
                    />
                  </div>

                  <div
                    style={{
                      background: 'var(--soft-surface)',
                      borderRadius: 'var(--radius)',
                      padding: '8px 12px',
                      fontSize: 12,
                    }}
                  >
                    <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap' }}>
                      <div>
                        <span className="text-micro text-muted">TRIGGER: </span>
                        <strong style={{ color: decision.decision.triggered ? 'var(--warning)' : 'var(--ink-muted)' }}>
                          {decision.decision.triggered ? 'YES' : 'NO'}
                        </strong>
                      </div>
                      <div>
                        <span className="text-micro text-muted">REASON: </span>
                        <span className="text-mono">{decision.decision.reason_code}</span>
                      </div>
                      <div>
                        <span className="text-micro text-muted">SAFETY: </span>
                        <span>{decision.decision.safety_status}</span>
                      </div>
                      <div>
                        <span className="text-micro text-muted">XGB CORRECTED: </span>
                        <span>{decision.decision.corrected_used ? 'Yes' : 'No'}</span>
                      </div>
                    </div>
                  </div>
                </>
              ) : (
                <p className="text-sm text-muted">No irrigation decision yet. Advance the simulation.</p>
              )}
            </div>

            {/* Right: valve state + commanded vs actual */}
            <div className="flex-col gap-3">
              <div className="text-micro text-muted" style={{ marginBottom: 4, letterSpacing: '0.06em' }}>
                VALVE & HYDRAULIC STATE
              </div>

              {hyd ? (
                <>
                  <ValveIndicator
                    state={hyd.valve_state}
                    anomaly={hyd.delivery_anomaly}
                    flowLMin={hyd.actual_flow_l_min}
                    pressureBar={hyd.actual_pressure_bar}
                  />

                  {/* Commanded vs Actual table */}
                  <div style={{ marginTop: 8 }}>
                    <CmdActualRow
                      label="Flow"
                      commanded={hyd.commanded_flow_l_min}
                      actual={hyd.actual_flow_l_min}
                      unit="L/min"
                      anomaly={hyd.delivery_anomaly && hyd.actual_flow_l_min < hyd.commanded_flow_l_min * 0.8}
                    />
                    <CmdActualRow
                      label="Pressure"
                      commanded={hyd.commanded_pressure_bar}
                      actual={hyd.actual_pressure_bar}
                      unit="bar"
                      anomaly={hyd.delivery_anomaly && hyd.actual_pressure_bar < hyd.commanded_pressure_bar * 0.8}
                    />
                  </div>

                  {/* Delivery stats */}
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                    <MetricBlock
                      label="Delivered this step"
                      value={hyd.delivered_volume_this_step_l.toFixed(1)}
                      unit="L"
                    />
                    <MetricBlock
                      label="Cumulative delivered"
                      value={hyd.cumulative_delivered_volume_l.toFixed(1)}
                      unit="L"
                    />
                  </div>

                  {/* Verification status */}
                  <div
                    style={{
                      background: hyd.delivery_anomaly ? 'var(--danger-bg, #fff5f5)' : 'var(--soft-surface)',
                      border: `1px solid ${hyd.delivery_anomaly ? 'var(--danger)' : 'var(--rule)'}`,
                      borderRadius: 'var(--radius)',
                      padding: '6px 10px',
                      fontSize: 11,
                    }}
                  >
                    <span className="text-micro text-muted">DELIVERY VERIFICATION: </span>
                    <strong style={{ color: hyd.delivery_anomaly ? 'var(--danger)' : undefined }}>
                      {verificationStatus}
                    </strong>
                  </div>

                  {hyd.delivery_anomaly && (
                    <DegradedStateBanner
                      message={`Delivery anomaly detected. Valve is OPEN but flow/pressure are below commanded threshold. Delivery unverified.${hyd.anomaly_codes ? ` Codes: ${hyd.anomaly_codes.join(', ')}` : ''}`}
                      severity="danger"
                    />
                  )}
                </>
              ) : (
                <p className="text-sm text-muted">No hydraulic data yet.</p>
              )}
            </div>
          </div>
        </Panel>
      )}

      {/* ── Environment panel ── */}
      {zone?.environment && (
        <Panel title="Environment">
          <div className="metric-grid">
            <MetricBlock label="Temperature" value={zone.environment.temperature_c.toFixed(1)} unit="°C" />
            <MetricBlock label="Humidity" value={zone.environment.relative_humidity_pct.toFixed(0)} unit="%" />
            <MetricBlock label="Wind" value={zone.environment.wind_m_s.toFixed(1)} unit="m/s" />
            <MetricBlock label="Radiation" value={zone.environment.radiation_mj_m2_day.toFixed(1)} unit="MJ/m²/d" />
            <MetricBlock label="Rainfall" value={zone.environment.rainfall_mm.toFixed(1)} unit="mm" />
          </div>
        </Panel>
      )}

      {/* ── Moisture timeline chart ── */}
      <Panel title="Root-Zone Moisture Timeline">
        <MiniChart
          series={[moistureSeries]}
          hRules={hRules}
          yLabel="m³/m³"
          zone={zoneId}
          timeRange={`Last ${history?.count ?? 0} steps`}
          height={200}
        />
      </Panel>
    </div>
  );
}

export default ZoneDetailPage;

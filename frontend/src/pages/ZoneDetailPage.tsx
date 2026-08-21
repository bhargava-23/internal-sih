/**
 * ZoneDetailPage — Zone Detail / Live State (Screen 03, /zones/:zoneId).
 *
 * Shows CurrentStatePanel + AgronomicPanel + NetworkPanel.
 * Source of truth: docs/08_APP_FLOW.docx §Screen 3, docs/09_UIUX_BRIEF.docx §03.
 *
 * Rules:
 *   - "current state" and "predicted state" must be separate.
 *   - Moisture sensor invalid → show "Data Stale / Invalid", not green.
 *   - Do not recompute Layer 1 math.
 */

import { useParams, useNavigate, Link } from 'react-router-dom';
import { fetchZoneState, fetchDecision, fetchHistory, fetchSummary } from '../api';
import { DegradedStateBanner, MetricBlock, Panel, StatusChip, ThresholdBar, ValveIndicator } from '../components';
import { MiniChart } from '../MiniChart';
import { useApi } from '../hooks';
import type { HistoryEntry } from '../types';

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
          <span className="text-micro text-muted font-mono">Sim time: {zone.sim_time}</span>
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

      {/* ── CurrentStatePanel ── */}
      {zone?.soil && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
          <Panel title="Agronomic State">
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

              {/* Decision summary inline */}
              {decision?.decision && (
                <div style={{ background: 'var(--soft-surface)', borderRadius: 'var(--radius)', padding: '10px 12px' }}>
                  <div className="text-micro text-muted" style={{ marginBottom: 6 }}>DECISION SUMMARY (Layer 1)</div>
                  <div className="flex-row gap-6">
                    <div>
                      <div className="metric-label">Net irrigation</div>
                      <div className="text-mono text-sm">{decision.decision.net_irrigation_mm.toFixed(2)} mm</div>
                    </div>
                    <div>
                      <div className="metric-label">Volume</div>
                      <div className="text-mono text-sm">{decision.decision.volume_l.toFixed(1)} L</div>
                    </div>
                    <div>
                      <div className="metric-label">Runtime</div>
                      <div className="text-mono text-sm">{decision.decision.runtime_min.toFixed(1)} min</div>
                    </div>
                    <div>
                      <div className="metric-label">Safety</div>
                      <div className="text-sm">{decision.decision.safety_status}</div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </Panel>

          {/* ── NetworkPanel ── */}
          <Panel title="Irrigation Network">
            <div className="flex-col gap-3">
              {zone.hydraulic && (
                <ValveIndicator
                  state={zone.hydraulic.valve_state}
                  anomaly={zone.hydraulic.delivery_anomaly}
                  flowLMin={zone.hydraulic.actual_flow_l_min}
                  pressureBar={zone.hydraulic.actual_pressure_bar}
                />
              )}
              <div className="metric-grid">
                <MetricBlock
                  label="Delivered this step"
                  value={zone.hydraulic?.delivered_volume_this_step_l.toFixed(1)}
                  unit="L"
                />
                <MetricBlock
                  label="Cumulative delivered"
                  value={zone.hydraulic?.cumulative_delivered_volume_l.toFixed(1)}
                  unit="L"
                />
              </div>
              {zone.hydraulic?.delivery_anomaly && (
                <DegradedStateBanner
                  message="Delivery anomaly: actual flow differs from commanded flow. Delivery unverified."
                  severity="danger"
                />
              )}
            </div>
          </Panel>
        </div>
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

      {/* ── AgronomicPanel — ETc from summary ── */}
      {summary?.data && (
        <Panel title="Layer 1 Calculated Values">
          <div className="metric-grid">
            <MetricBlock label="ET₀" value={summary.data.et0_mm_day?.toFixed(3) ?? null} unit="mm/d" />
            <MetricBlock label="Kc" value={summary.data.kc?.toFixed(3) ?? null} />
            <MetricBlock label="ETc" value={summary.data.etc_mm_day?.toFixed(3) ?? null} unit="mm/d" />
            <MetricBlock label="Depletion Dr" value={summary.data.depletion_mm?.toFixed(2) ?? null} unit="mm"
              warning={summary.data.depletion_mm != null && summary.data.raw_mm != null && summary.data.depletion_mm >= summary.data.raw_mm} />
            <MetricBlock label="RAW" value={summary.data.raw_mm?.toFixed(2) ?? null} unit="mm" />
          </div>
          <p className="text-micro text-muted" style={{ marginTop: 8 }}>
            Values computed by Layer 1 deterministic engine. Not recomputed in browser.
          </p>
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

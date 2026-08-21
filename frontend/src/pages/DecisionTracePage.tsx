/**
 * DecisionTracePage — Decision Trace (Screen 05, /zones/:zoneId/decision).
 *
 * Shows TraceTimeline + StepDetail per approved structure.
 * Source of truth: docs/08_APP_FLOW.docx §Screen 5, docs/09_UIUX_BRIEF.docx §05.
 *
 * Step sequence (7 steps, locked per Layer 1 spec):
 *   01 ET₀ inputs
 *   02 Kc + growth stage
 *   03 ETc
 *   04 TAW / RAW
 *   05 Current depletion (Dr)
 *   06 Predicted future state (XGBoost corrected)
 *   07 Action / no-action conclusion
 *
 * Rules:
 *   - Never recompute Layer 1 — display stored values only.
 *   - No ML confidence score in V1.
 *   - Each step expandable with source values.
 */

import { useState } from 'react';
import type { ReactNode } from 'react';
import { useParams, Link } from 'react-router-dom';
import { fetchDecision, fetchSummary, fetchPrediction } from '../api';
import { DegradedStateBanner, Panel, StatusChip } from '../components';
import { useApi } from '../hooks';

interface StepBlockProps {
  number: string;
  title: string;
  value?: string;
  unit?: string;
  sub?: string;
  children?: ReactNode;
  status?: 'normal' | 'warning' | 'danger' | 'info' | 'stale' | 'irrigating';
}

function StepBlock({ number, title, value, unit, sub, children, status }: StepBlockProps) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div
      style={{
        borderLeft: `2px solid ${status === 'warning' || status === 'danger' ? 'var(--danger)' : 'var(--rule)'}`,
        paddingLeft: 16,
        paddingBottom: 12,
      }}
    >
      <button
        type="button"
        onClick={() => setExpanded(e => !e)}
        style={{
          display: 'flex',
          gap: 12,
          alignItems: 'flex-start',
          background: 'none',
          border: 'none',
          cursor: 'pointer',
          padding: 0,
          width: '100%',
          textAlign: 'left',
        }}
        aria-expanded={expanded}
      >
        <span
          className="text-micro"
          style={{
            background: 'var(--soft-surface)',
            border: '1px solid var(--rule)',
            borderRadius: 2,
            padding: '2px 6px',
            minWidth: 28,
            textAlign: 'center',
            flexShrink: 0,
          }}
        >
          {number}
        </span>
        <div className="flex-col gap-1 flex-1 min-w-0">
          <div className="flex-row gap-3" style={{ alignItems: 'baseline' }}>
            <span style={{ fontWeight: 500, fontSize: 13 }}>{title}</span>
            {value != null && (
              <span className="text-mono" style={{ fontSize: 14, fontWeight: 600 }}>
                {value}
                {unit && <span className="metric-unit">{unit}</span>}
              </span>
            )}
            {status && <StatusChip state={status} label={status === 'warning' ? 'Triggered' : status === 'normal' ? 'OK' : status} />}
          </div>
          {sub && <span className="text-micro text-muted">{sub}</span>}
        </div>
        <span className="text-micro text-muted">{expanded ? '▲' : '▼'}</span>
      </button>

      {expanded && children && (
        <div
          style={{
            marginTop: 8,
            background: 'var(--soft-surface)',
            border: '1px solid var(--rule)',
            borderRadius: 'var(--radius)',
            padding: '10px 12px',
          }}
        >
          {children}
        </div>
      )}
    </div>
  );
}

export function DecisionTracePage() {
  const { zoneId = '' } = useParams<{ zoneId: string }>();

  const { data: decision } = useApi(fetchDecision, 3000);
  const { data: summary } = useApi(fetchSummary, 3000);
  const { data: pred } = useApi(fetchPrediction, 5000);

  const d = decision?.decision;
  const s = summary?.data;

  const isTriggered = d?.triggered;

  return (
    <div className="flex-col gap-6">
      {/* Breadcrumb */}
      <div>
        <div className="flex-row gap-2 text-sm text-muted" style={{ marginBottom: 8 }}>
          <Link to="/zones" className="link-inline">All Zones</Link>
          <span>/</span>
          <Link to={`/zones/${zoneId}`} className="link-inline">{zoneId}</Link>
          <span>/</span>
          <span>Decision Trace</span>
        </div>
        <h1 className="text-heading">Decision Trace</h1>
        <p className="text-sm text-muted" style={{ marginTop: 4 }}>
          Why is the system recommending this status? — Deterministic Layer 1 trace.
          No agronomic values are recomputed in the browser.
        </p>
      </div>

      {decision?.status === 'degraded' && (
        <DegradedStateBanner
          message={decision.reason ?? 'Decision data unavailable — simulation may not be running.'}
        />
      )}

      {!d && (
        <DegradedStateBanner
          message="No decision record available. Start the simulation and advance at least one step."
        />
      )}

      {d && (
        <Panel>
          {/* Conclusion header */}
          <div
            style={{
              background: isTriggered ? 'var(--warning-bg)' : 'var(--success-bg)',
              border: `1px solid ${isTriggered ? 'var(--warning)' : 'var(--success)'}`,
              borderRadius: 'var(--radius)',
              padding: '10px 16px',
              marginBottom: 20,
            }}
          >
            <div className="flex-row gap-3">
              <StatusChip
                state={isTriggered ? 'warning' : 'normal'}
                label={isTriggered ? 'Irrigation Required' : 'Normal / Monitoring'}
              />
              <span className="text-sm">
                Reason: <strong>{d.reason_code}</strong>
              </span>
            </div>
          </div>

          {/* 7-step trace */}
          <div className="flex-col gap-0">

            <StepBlock
              number="01"
              title="ET₀ — Reference Evapotranspiration"
              value={s?.et0_mm_day?.toFixed(3) ?? '—'}
              unit="mm/d"
              sub="Penman-Monteith or Hargreaves method from Layer 1"
            >
              <div className="flex-row gap-6" style={{ flexWrap: 'wrap' }}>
                <div><div className="metric-label">Temperature</div><span className="text-mono text-sm">{s?.temperature_c?.toFixed(1) ?? '—'} °C</span></div>
                <div><div className="metric-label">Humidity</div><span className="text-mono text-sm">{s?.relative_humidity_pct?.toFixed(0) ?? '—'} %</span></div>
                <div><div className="metric-label">ET₀</div><span className="text-mono text-sm">{s?.et0_mm_day?.toFixed(3) ?? '—'} mm/d</span></div>
              </div>
            </StepBlock>

            <StepBlock
              number="02"
              title="Kc — Crop Coefficient"
              value={s?.kc?.toFixed(3) ?? '—'}
              sub="Derived from crop growth stage and FAO-56 Kc table (config-driven)"
            >
              <p className="text-sm text-muted">
                Kc is selected based on the current crop growth stage in the approved versioned configuration.
                Not editable in V1.
              </p>
            </StepBlock>

            <StepBlock
              number="03"
              title="ETc — Crop Evapotranspiration"
              value={s?.etc_mm_day?.toFixed(3) ?? '—'}
              unit="mm/d"
              sub="ETc = ET₀ × Kc"
            >
              <p className="text-sm text-muted">ETc = ET₀ × Kc. Computed deterministically by Layer 1.</p>
            </StepBlock>

            <StepBlock
              number="04"
              title="TAW / RAW — Water Availability"
              sub="Total Available Water and Readily Available Water thresholds"
            >
              <div className="flex-row gap-6">
                <div><div className="metric-label">RAW</div><span className="text-mono text-sm">{s?.raw_mm?.toFixed(2) ?? '—'} mm</span></div>
                <div>
                  <p className="text-micro text-muted" style={{ marginTop: 4 }}>
                    TAW = (θ_FC − θ_WP) × Zr × 1000; RAW = p × TAW.
                    p is from the approved FAO configuration for the crop/stage.
                  </p>
                </div>
              </div>
            </StepBlock>

            <StepBlock
              number="05"
              title="Current Root-Zone Depletion (Dr)"
              value={s?.depletion_mm?.toFixed(2) ?? '—'}
              unit="mm"
              sub={
                s?.depletion_mm != null && s.raw_mm != null
                  ? s.depletion_mm >= s.raw_mm
                    ? 'Dr ≥ RAW → irrigation triggered'
                    : `Dr < RAW — remaining deficit: ${(s.raw_mm - s.depletion_mm).toFixed(2)} mm`
                  : 'Depletion status unknown'
              }
              status={
                s?.depletion_mm != null && s.raw_mm != null && s.depletion_mm >= s.raw_mm
                  ? 'warning'
                  : 'normal'
              }
            >
              <div className="flex-row gap-6">
                <div><div className="metric-label">Dr</div><span className="text-mono text-sm">{s?.depletion_mm?.toFixed(2) ?? '—'} mm</span></div>
                <div><div className="metric-label">RAW</div><span className="text-mono text-sm">{s?.raw_mm?.toFixed(2) ?? '—'} mm</span></div>
                <div><div className="metric-label">Gap (RAW − Dr)</div><span className="text-mono text-sm">{s?.depletion_mm != null && s?.raw_mm != null ? (s.raw_mm - s.depletion_mm).toFixed(2) : '—'} mm</span></div>
              </div>
            </StepBlock>

            <StepBlock
              number="06"
              title="Predicted Future State (+24h)"
              value={pred?.prediction?.final_theta_24h?.toFixed(4) ?? '—'}
              unit="m³/m³"
              sub="XGBoost residual correction applied to physics forward forecast"
              status={d.predictive_warning ? 'info' : 'normal'}
            >
              <div className="flex-row gap-6">
                <div><div className="metric-label">Physics forecast</div><span className="text-mono text-sm">{pred?.prediction?.physics_theta_24h?.toFixed(4) ?? '—'}</span></div>
                <div><div className="metric-label">Residual correction</div><span className="text-mono text-sm">{pred?.prediction?.residual_correction != null ? (pred.prediction.residual_correction >= 0 ? '+' : '') + pred.prediction.residual_correction.toFixed(4) : '—'}</span></div>
                <div><div className="metric-label">Final forecast</div><span className="text-mono text-sm">{pred?.prediction?.final_theta_24h?.toFixed(4) ?? '—'}</span></div>
                <div><div className="metric-label">XGB corrected?</div><span className="text-sm">{d.corrected_used ? 'Yes' : 'No'}</span></div>
              </div>
              <p className="text-micro text-muted" style={{ marginTop: 8 }}>
                Labeled: Simulation Validation. Not field validated. Predictive state does not bypass current-state safety checks.
              </p>
            </StepBlock>

            <StepBlock
              number="07"
              title="Action / No-Action"
              status={isTriggered ? 'warning' : 'normal'}
              sub={d.reason_code}
            >
              {isTriggered ? (
                <div className="flex-col gap-2">
                  <div className="flex-row gap-6" style={{ flexWrap: 'wrap' }}>
                    <div><div className="metric-label">Net irrigation</div><span className="text-mono text-sm">{d.net_irrigation_mm.toFixed(2)} mm</span></div>
                    <div><div className="metric-label">Gross irrigation</div><span className="text-mono text-sm">{d.gross_irrigation_mm.toFixed(2)} mm</span></div>
                    <div><div className="metric-label">Volume</div><span className="text-mono text-sm">{d.volume_l.toFixed(1)} L</span></div>
                    <div><div className="metric-label">Runtime</div><span className="text-mono text-sm">{d.runtime_min.toFixed(1)} min</span></div>
                  </div>
                  <div><div className="metric-label">Safety status</div><span className="text-sm">{d.safety_status}</span></div>
                </div>
              ) : (
                <p className="text-sm text-muted">
                  Dr &lt; RAW — no irrigation required. Monitoring continues.
                  {d.predictive_warning && ' Predictive warning is active for +24h window.'}
                </p>
              )}
            </StepBlock>

          </div>
        </Panel>
      )}

      <p className="text-micro text-muted">
        All values above are stored outputs from the deterministic Layer 1 agronomic engine.
        Source timestamps are the sim_time values at each computation step.
        Configuration version is locked per the approved agronomic settings.
      </p>
    </div>
  );
}

export default DecisionTracePage;

/**
 * PredictionPage — 24h Prediction (Screen 04, /zones/:zoneId/prediction).
 *
 * Shows ForecastChart + ForecastBreakdown + ThresholdCrossing.
 * Source of truth: docs/08_APP_FLOW.docx §Screen 4, docs/09_UIUX_BRIEF.docx §04.
 *
 * Critical rules:
 *   - All values labeled as FORECAST/PREDICTED — never present as current truth.
 *   - If forecast API is stale/missing, show degraded mode — never fabricate values.
 *   - Show physics forecast, XGBoost residual correction, and final forecast separately.
 *   - Show model version and forecast issue timestamp.
 */

import { useParams, Link } from 'react-router-dom';
import { fetchPrediction, fetchZoneState, fetchHistory } from '../api';
import { DegradedStateBanner, MetricBlock, Panel } from '../components';
import { MiniChart } from '../MiniChart';
import { useApi } from '../hooks';
import type { HistoryEntry } from '../types';

export function PredictionPage() {
  const { zoneId = '' } = useParams<{ zoneId: string }>();

  const { data: pred, loading: predLoading } = useApi(fetchPrediction, 5000);
  const { data: zone } = useApi(() => fetchZoneState(zoneId), 5000);
  const { data: history } = useApi(() => fetchHistory(48), 5000);

  const predAvail = pred?.status === 'ok' && pred.prediction != null;
  const physTheta = pred?.prediction?.physics_theta_24h;
  const residual  = pred?.prediction?.residual_correction;
  const finalTheta = pred?.prediction?.final_theta_24h;
  const modelVersion = pred?.prediction?.model_version ?? pred?.validation_label ?? '—';

  // Build chart series: observed history + forecast points
  const now = zone?.sim_time ?? new Date().toISOString();

  const observedSeries = {
    id: 'obs',
    label: 'θ observed',
    points: (history?.history ?? []).map((e: HistoryEntry) => ({ t: e.sim_time, v: e.theta_current })),
    style: 'solid' as const,
    color: 'var(--ink)',
  };

  // +24h physics forecast point
  const t24 = new Date(new Date(now).getTime() + 24 * 3600 * 1000).toISOString();

  const physicsSeries = {
    id: 'phys',
    label: 'Physics +24h',
    points: physTheta != null ? [{ t: now, v: zone?.soil?.theta_current ?? physTheta }, { t: t24, v: physTheta }] : [],
    style: 'dashed' as const,
    color: 'var(--info)',
    isForecast: true,
  };

  const finalSeries = {
    id: 'final',
    label: 'Final +24h (XGB corrected)',
    points: finalTheta != null ? [{ t: now, v: zone?.soil?.theta_current ?? finalTheta }, { t: t24, v: finalTheta }] : [],
    style: 'dashed' as const,
    color: 'var(--success)',
    isForecast: true,
  };

  const hRules = zone?.soil
    ? [
        { value: zone.soil.theta_fc, label: 'FC', color: 'var(--info)' },
        { value: zone.soil.theta_wp, label: 'WP', color: 'var(--danger)' },
      ]
    : [];

  // Threshold crossing warning
  const crossesBelow = finalTheta != null && zone?.soil?.theta_wp != null && finalTheta < zone.soil.theta_wp * 1.05;

  return (
    <div className="flex-col gap-6">
      {/* Breadcrumb */}
      <div>
        <div className="flex-row gap-2 text-sm text-muted" style={{ marginBottom: 8 }}>
          <Link to="/zones" className="link-inline">All Zones</Link>
          <span>/</span>
          <Link to={`/zones/${zoneId}`} className="link-inline">{zoneId}</Link>
          <span>/</span>
          <span>24h Prediction</span>
        </div>
        <h1 className="text-heading">24h Prediction</h1>
        <p className="text-sm text-muted" style={{ marginTop: 4 }}>
          Physics-forward forecast + XGBoost residual correction.{' '}
          <strong>All values labeled as PREDICTED. Not current field state.</strong>
        </p>
      </div>

      {/* Degraded: no prediction available */}
      {!predLoading && !predAvail && (
        <DegradedStateBanner
          message={
            pred?.reason
              ?? 'Prediction unavailable — model may not be trained or simulation not running. Current-state controls remain available.'
          }
          severity="warning"
        />
      )}

      {predLoading && !pred && <div className="skeleton" style={{ height: 220 }} />}

      {/* Validation label — always shown */}
      {pred?.validation_label && (
        <div
          className="flex-row gap-2"
          style={{ background: 'var(--soft-surface)', border: '1px solid var(--rule)', borderRadius: 3, padding: '6px 12px', fontSize: 11 }}
        >
          <span className="text-micro text-muted">VALIDATION LABEL</span>
          <strong>{pred.validation_label}</strong>
          <span className="rule-v" style={{ height: 14, margin: 0 }} />
          <span className="text-micro text-muted">MODEL VERSION</span>
          <strong className="text-mono">{modelVersion}</strong>
        </div>
      )}

      {/* ForecastChart — main visualization */}
      <Panel title="Root-Zone Moisture: Observed + 24h Forecast">
        <MiniChart
          series={[observedSeries, physicsSeries, finalSeries]}
          hRules={hRules}
          yLabel="m³/m³"
          zone={zoneId}
          timeRange={`History + +24h`}
          height={220}
        />
        <p className="text-micro text-muted" style={{ marginTop: 8 }}>
          Solid line = observed (simulated). Dashed lines = forecast (labeled).
          RAW and FC are threshold rules, not current sensor readings.
        </p>
      </Panel>

      {/* ForecastBreakdown — numeric detail */}
      {predAvail && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 16 }}>
          <Panel title="Physics Forecast">
            <div className="flex-col gap-3">
              <MetricBlock
                label="θ at +24h (physics only)"
                value={physTheta?.toFixed(4)}
                unit="m³/m³"
              />
              <p className="text-micro text-muted">
                Deterministic Layer 1 water balance forward-run using forecast weather.
                No ML correction applied.
              </p>
            </div>
          </Panel>

          <Panel title="XGBoost Residual Correction">
            <div className="flex-col gap-3">
              <MetricBlock
                label="Residual correction"
                value={residual != null ? (residual >= 0 ? '+' : '') + residual.toFixed(4) : null}
                unit="m³/m³"
                danger={residual != null && Math.abs(residual) > 0.01}
              />
              <p className="text-micro text-muted">
                Field-specific correction learned by XGBoost from historical residuals.
                Model version: <span className="text-mono">{modelVersion}</span>.
              </p>
              {pred.prediction?.quality && (
                <div>
                  <span className="text-micro text-muted">Quality: </span>
                  <strong className="text-sm">{pred.prediction.quality}</strong>
                </div>
              )}
            </div>
          </Panel>

          <Panel title="Final Corrected Forecast">
            <div className="flex-col gap-3">
              <MetricBlock
                label="θ at +24h (final)"
                value={finalTheta?.toFixed(4)}
                unit="m³/m³"
                warning={crossesBelow}
              />
              <p className="text-sm text-muted">
                = Physics forecast + XGBoost residual.
                This is the forecast used for irrigation planning decisions.
              </p>
              <p className="text-micro text-muted">
                Labeled: <strong>Simulation Validation</strong> — not field validated.
              </p>
            </div>
          </Panel>
        </div>
      )}

      {/* ThresholdCrossing — action summary */}
      {predAvail && (
        <Panel title="Threshold Assessment">
          <div className="flex-row gap-4">
            {crossesBelow ? (
              <div className="flex-col gap-1">
                <span className="chip warning">Threshold crossing predicted</span>
                <p className="text-sm text-muted" style={{ marginTop: 4 }}>
                  Final forecast ({finalTheta?.toFixed(4)} m³/m³) approaches WP threshold
                  ({zone?.soil?.theta_wp?.toFixed(4)} m³/m³). Irrigation may be required within 24 hours.
                </p>
              </div>
            ) : (
              <div className="flex-col gap-1">
                <span className="chip normal">No threshold crossing predicted</span>
                <p className="text-sm text-muted" style={{ marginTop: 4 }}>
                  Root-zone moisture is forecast to remain above WP for the next 24 hours.
                </p>
              </div>
            )}
          </div>
          <p className="text-micro text-muted" style={{ marginTop: 8 }}>
            Predictive warnings do not bypass current-state Layer 1 safety checks.
            Open <Link to={`/zones/${zoneId}/decision`} className="link-inline">Decision Trace</Link> for full agronomic trace.
          </p>
        </Panel>
      )}

      {/* Forecast weather context */}
      {zone?.forecast && (
        <Panel title="Forecast Weather Context (Open-Meteo)">
          <div className="metric-grid">
            <MetricBlock label="Rain next 24h" value={zone.forecast.rainfall_next_24h_mm.toFixed(1)} unit="mm" />
            <MetricBlock label="Temp mean" value={zone.forecast.temperature_mean_c.toFixed(1)} unit="°C" />
            <MetricBlock label="Humidity mean" value={zone.forecast.humidity_mean_pct.toFixed(0)} unit="%" />
            <MetricBlock label="Wind mean" value={zone.forecast.wind_mean_m_s.toFixed(1)} unit="m/s" />
          </div>
          <p className="text-micro text-muted" style={{ marginTop: 8 }}>
            Forecast used in the physics forward run. If stale, prediction degrades.
          </p>
        </Panel>
      )}
    </div>
  );
}

export default PredictionPage;

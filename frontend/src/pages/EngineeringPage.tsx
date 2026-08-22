/**
 * EngineeringPage — Engineering / Model Evaluation (Screen 11-12, /engineering).
 * T9-06: Model/Feedback View — shows all model metadata, metrics, features, and prediction state.
 *
 * Exposes: model status, metrics, feature importance, prediction/feedback info.
 * Source of truth: docs/08_APP_FLOW.docx §Screen 11-12, docs/09_UIUX_BRIEF.docx §11-12.
 *
 * Rules (AGENTS.md §22 Model Claim Rules):
 *   - Never display "X% accurate" / "field validated" without evidence.
 *   - Label all metrics "Simulation Validation" always.
 *   - No champion/challenger deployment controls.
 */

import { fetchModelStatus, fetchModelMetrics, fetchFeatureImportance, fetchPrediction } from '../api';
import { DegradedStateBanner, MetricBlock, Panel } from '../components';
import { useApi } from '../hooks';

function QualityChip({ quality }: { quality: string | undefined }) {
  if (!quality) return null;
  const color =
    quality === 'full' ? 'var(--success)' :
    quality === 'degraded' ? 'var(--warning)' :
    'var(--ink-muted)';
  return (
    <span
      style={{
        display: 'inline-block',
        background: color + '22',
        border: `1px solid ${color}`,
        borderRadius: 3,
        padding: '1px 8px',
        fontSize: 11,
        fontFamily: 'var(--font-mono)',
        color,
        fontWeight: 600,
        letterSpacing: '0.04em',
      }}
    >
      {quality.toUpperCase()}
    </span>
  );
}

export function EngineeringPage() {
  const { data: modelStatus } = useApi(fetchModelStatus, 0);
  const { data: metrics }     = useApi(fetchModelMetrics, 0);
  const { data: features }    = useApi(fetchFeatureImportance, 0);
  const { data: pred }        = useApi(fetchPrediction, 5000);

  const modelAvail = modelStatus?.status === 'available';
  const predAvail  = pred?.status === 'ok' && pred.prediction != null;

  return (
    <div className="flex-col gap-6">
      <div>
        <h1 className="text-heading">Engineering Mode</h1>
        <p className="text-sm text-muted" style={{ marginTop: 4 }}>
          Prototype operator view — model evaluation, feature importance, prediction trace, and system diagnostics.
          Not exposed in the farmer-facing view.
        </p>
      </div>

      {!modelAvail && (
        <DegradedStateBanner
          message={modelStatus?.reason ?? 'XGBoost model not yet trained. Run: py -3.13 -m uv run --project backend python ml/train.py'}
        />
      )}

      {/* ── Model status card ── */}
      <Panel title="Model Status">
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: 12 }}>
          <div>
            <div className="metric-label">Status</div>
            <div className="flex-row gap-2 text-sm">
              <span
                style={{
                  display: 'inline-block',
                  width: 8, height: 8, borderRadius: '50%',
                  background: modelAvail ? 'var(--success)' : 'var(--ink-muted)',
                  flexShrink: 0, marginTop: 4,
                }}
              />
              {modelStatus?.status ?? '—'}
            </div>
          </div>
          <div>
            <div className="metric-label">Model version</div>
            <div className="text-mono text-sm">{modelStatus?.model_version ?? '—'}</div>
          </div>
          <div>
            <div className="metric-label">Trained at</div>
            <div className="text-mono text-sm">{modelStatus?.trained_at?.replace('T', ' ').slice(0, 16) ?? '—'}</div>
          </div>
          <div>
            <div className="metric-label">Feature count</div>
            <div className="text-mono text-sm">{modelStatus?.n_features ?? '—'}</div>
          </div>
          <div>
            <div className="metric-label">Train rows</div>
            <div className="text-mono text-sm">{modelStatus?.train_rows ?? '—'}</div>
          </div>
          <div>
            <div className="metric-label">Val rows</div>
            <div className="text-mono text-sm">{modelStatus?.val_rows ?? '—'}</div>
          </div>
          <div>
            <div className="metric-label">Best iteration</div>
            <div className="text-mono text-sm">{modelStatus?.best_iteration ?? '—'}</div>
          </div>
          <div>
            <div className="metric-label">Artifact path</div>
            <div className="text-mono text-sm" style={{ wordBreak: 'break-all', fontSize: 10 }}>{modelStatus?.artifact_path ?? '—'}</div>
          </div>
        </div>

        {/* Val metrics inline */}
        {modelStatus?.val_metrics && (
          <div
            style={{
              marginTop: 12,
              padding: '8px 12px',
              background: 'var(--soft-surface)',
              borderRadius: 'var(--radius)',
              display: 'flex', gap: 20, flexWrap: 'wrap',
            }}
          >
            <div>
              <div className="metric-label">Val MAE</div>
              <div className="text-mono text-sm">{modelStatus.val_metrics.mae.toFixed(6)}</div>
            </div>
            <div>
              <div className="metric-label">Val RMSE</div>
              <div className="text-mono text-sm">{modelStatus.val_metrics.rmse.toFixed(6)}</div>
            </div>
            <div>
              <div className="metric-label">Val R²</div>
              <div className="text-mono text-sm">{modelStatus.val_metrics.r2.toFixed(4)}</div>
            </div>
            {modelStatus.val_metrics.bias != null && (
              <div>
                <div className="metric-label">Bias</div>
                <div className="text-mono text-sm">{modelStatus.val_metrics.bias.toFixed(6)}</div>
              </div>
            )}
          </div>
        )}

        {/* Validation label / claim */}
        <div
          className="flex-row gap-2"
          style={{
            marginTop: 12,
            background: 'var(--warning-bg, #fdfaf0)',
            border: '1px solid var(--warning)',
            borderRadius: 3,
            padding: '6px 12px',
            fontSize: 11,
          }}
        >
          <span>⚠</span>
          <strong>Simulation Validation</strong>
          <span className="text-muted">
            — {modelStatus?.validation_claim ?? 'Synthetic simulated data only. Not field validated.'}
          </span>
        </div>
      </Panel>

      {/* ── Live Prediction State (T9-06 feedback view) ── */}
      <Panel title="Live Prediction State">
        {predAvail ? (
          <div className="flex-col gap-3">
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(180px, 1fr))', gap: 12 }}>
              <MetricBlock
                label="Physics θ +24h"
                value={pred!.prediction!.physics_theta_24h.toFixed(4)}
                unit="m³/m³"
              />
              <MetricBlock
                label="XGBoost residual"
                value={
                  pred!.prediction!.residual_correction >= 0
                    ? '+' + pred!.prediction!.residual_correction.toFixed(5)
                    : pred!.prediction!.residual_correction.toFixed(5)
                }
                unit="m³/m³"
              />
              <MetricBlock
                label="Final θ +24h"
                value={pred!.prediction!.final_theta_24h.toFixed(4)}
                unit="m³/m³"
              />
            </div>
            <div className="flex-row gap-4" style={{ fontSize: 12 }}>
              <div>
                <span className="text-micro text-muted">INFERENCE QUALITY: </span>
                <QualityChip quality={pred!.prediction!.quality} />
              </div>
              <div>
                <span className="text-micro text-muted">MODEL VERSION: </span>
                <span className="text-mono">{pred!.prediction!.model_version ?? '—'}</span>
              </div>
              <div>
                <span className="text-micro text-muted">LABEL: </span>
                <span>{pred!.validation_label ?? 'Simulation Validation'}</span>
              </div>
            </div>
            <p className="text-micro text-muted">
              Physics forecast is produced by deterministic Layer 1 forward-run.
              XGBoost residual corrects for field-specific systematic error.
              This is the value used by the decision engine for predictive warnings.
              It does not override Layer 1 irrigation triggering.
            </p>
          </div>
        ) : (
          <p className="text-sm text-muted">
            {pred?.reason ?? 'No prediction yet. Start simulation and advance by at least one step.'}
          </p>
        )}
      </Panel>

      {/* ── Model metrics — always labeled "Simulation Validation" ── */}
      {metrics?.metrics && (
        <Panel title="Model Evaluation Metrics">
          <div
            className="flex-row gap-2"
            style={{
              background: 'var(--warning-bg, #fdfaf0)',
              border: '1px solid var(--warning)',
              borderRadius: 3,
              padding: '6px 12px',
              marginBottom: 12,
              fontSize: 11,
            }}
          >
            <span>⚠</span>
            <strong>Validation Label: {metrics.validation_label}</strong>
            <span className="text-muted">— Synthetic simulated data only. Not field validated.</span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))', gap: 8 }}>
            {Object.entries(metrics.metrics.validation ?? {}).map(([k, v]) => (
              <div key={k} style={{ background: 'var(--soft-surface)', borderRadius: 3, padding: '8px 10px' }}>
                <div className="metric-label">{k.toUpperCase()}</div>
                <div className="text-mono text-sm">{typeof v === 'number' ? v.toFixed(6) : String(v)}</div>
              </div>
            ))}
          </div>

          {metrics.train_rows && (
            <p className="text-micro text-muted" style={{ marginTop: 8 }}>
              Train: {metrics.train_rows} rows · Val: {metrics.val_rows} rows · Best iteration: {metrics.best_iteration}
            </p>
          )}
        </Panel>
      )}

      {/* ── Feature importance table ── */}
      {features?.features && features.features.length > 0 && (
        <Panel title={`Feature Importance (${features.importance_type ?? 'gain'})`}>
          <p className="text-micro text-muted" style={{ marginBottom: 8 }}>
            Model: {features.model_version ?? '—'} · Validation: {features.validation_label ?? 'Simulation Validation'}
          </p>
          <table className="data-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Feature</th>
                <th>Score</th>
                <th>Bar</th>
              </tr>
            </thead>
            <tbody>
              {features.features.slice(0, 20).map((f, i) => {
                const maxScore = features.features![0].score;
                const pct = maxScore > 0 ? (f.score / maxScore) * 100 : 0;
                return (
                  <tr key={f.name}>
                    <td className="text-mono text-muted">{i + 1}</td>
                    <td className="text-mono" style={{ fontSize: 12 }}>{f.name}</td>
                    <td className="text-mono">{f.score.toFixed(4)}</td>
                    <td style={{ minWidth: 100 }}>
                      <div
                        style={{
                          height: 6,
                          width: `${pct}%`,
                          background: 'var(--ink)',
                          borderRadius: 2,
                          minWidth: 2,
                        }}
                      />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Panel>
      )}

      {/* ── Feature contract list ── */}
      {modelStatus?.feature_names && (
        <Panel title="Feature Contract">
          <p className="text-micro text-muted" style={{ marginBottom: 8 }}>
            Full feature list used by the trained model. {modelStatus.feature_names.length} features.
            Chronological split: no future observed values at prediction time.
          </p>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {modelStatus.feature_names.map(n => (
              <code
                key={n}
                style={{
                  background: 'var(--soft-surface)',
                  border: '1px solid var(--rule)',
                  borderRadius: 2,
                  padding: '2px 6px',
                  fontSize: 11,
                  fontFamily: 'var(--font-mono)',
                }}
              >
                {n}
              </code>
            ))}
          </div>
        </Panel>
      )}
    </div>
  );
}

export default EngineeringPage;

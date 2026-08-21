/**
 * EngineeringPage — Engineering / Model Evaluation (Screen 11-12, /engineering).
 *
 * Exposes: model metrics, feature importance, prediction evaluation.
 * Operator-only page; no farmer action controls here.
 * Source of truth: docs/08_APP_FLOW.docx §Screen 11-12, docs/09_UIUX_BRIEF.docx §11-12.
 *
 * Rules (AGENTS.md §22 Model Claim Rules):
 *   - Never display "X% accurate" / "field validated" without evidence.
 *   - Label metrics "Simulation Validation" always.
 *   - No champion/challenger deployment controls.
 */

import { fetchModelStatus, fetchModelMetrics, fetchFeatureImportance } from '../api';
import { DegradedStateBanner, Panel } from '../components';
import { useApi } from '../hooks';

export function EngineeringPage() {
  const { data: modelStatus } = useApi(fetchModelStatus, 0);
  const { data: metrics } = useApi(fetchModelMetrics, 0);
  const { data: features } = useApi(fetchFeatureImportance, 0);

  const modelAvail = modelStatus?.status === 'available';

  return (
    <div className="flex-col gap-6">
      <div>
        <h1 className="text-heading">Engineering Mode</h1>
        <p className="text-sm text-muted" style={{ marginTop: 4 }}>
          Prototype operator view — model evaluation, feature importance, and system diagnostics.
          Not exposed in the farmer-facing view.
        </p>
      </div>

      {!modelAvail && (
        <DegradedStateBanner
          message={modelStatus?.reason ?? 'XGBoost model not yet trained. Run the training pipeline first.'}
        />
      )}

      {/* Model status card */}
      <Panel title="Model Status">
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: 12 }}>
          <div>
            <div className="metric-label">Status</div>
            <div className="text-sm">{modelStatus?.status ?? '—'}</div>
          </div>
          <div>
            <div className="metric-label">Model version</div>
            <div className="text-mono text-sm">{modelStatus?.model_version ?? '—'}</div>
          </div>
          <div>
            <div className="metric-label">Trained at</div>
            <div className="text-mono text-sm">{modelStatus?.trained_at ?? '—'}</div>
          </div>
          <div>
            <div className="metric-label">Feature count</div>
            <div className="text-mono text-sm">{modelStatus?.n_features ?? '—'}</div>
          </div>
        </div>
      </Panel>

      {/* Model metrics — always labeled "Simulation Validation" */}
      {metrics?.metrics && (
        <Panel title="Model Evaluation Metrics">
          <div
            className="flex-row gap-2"
            style={{
              background: 'var(--warning-bg)',
              border: '1px solid var(--warning)',
              borderRadius: 3,
              padding: '6px 12px',
              marginBottom: 12,
              fontSize: 11,
            }}
          >
            <span>⚠</span>
            <strong>Validation Label: {metrics.validation_label}</strong>
            <span className="text-muted"> — Synthetic simulated data only. Not field validated.</span>
          </div>
          {(['train', 'validation', 'test'] as const).map(split => {
            const m = metrics.metrics?.[split];
            if (!m) return null;
            return (
              <div key={split} style={{ marginBottom: 16 }}>
                <div
                  className="text-micro text-muted"
                  style={{ marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.06em' }}
                >
                  {split} set
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))', gap: 8 }}>
                  {Object.entries(m).map(([k, v]) => (
                    <div key={k} style={{ background: 'var(--soft-surface)', borderRadius: 3, padding: '8px 10px' }}>
                      <div className="metric-label">{k.toUpperCase()}</div>
                      <div className="text-mono text-sm">{typeof v === 'number' ? v.toFixed(5) : v}</div>
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
        </Panel>
      )}

      {/* Feature importance table */}
      {features?.features && features.features.length > 0 && (
        <Panel title={`Feature Importance (${features.importance_type ?? 'score'})`}>
          <p className="text-micro text-muted" style={{ marginBottom: 8 }}>
            Model: {features.model_version ?? '—'} · Validation: {features.validation_label}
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

      {/* Feature list */}
      {modelStatus?.feature_names && (
        <Panel title="Feature Contract">
          <p className="text-micro text-muted" style={{ marginBottom: 8 }}>
            Full feature list used by the trained model. Check for leakage: no future observed values
            at prediction time.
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

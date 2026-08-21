/**
 * HistoryPage — History & Trends (Screen 10, /zones/:zoneId/history).
 *
 * Shows TrendChart + EventTable for the simulation history buffer.
 * Source of truth: docs/08_APP_FLOW.docx §Screen 10, docs/09_UIUX_BRIEF.docx §10.
 */

import { useParams, Link } from 'react-router-dom';
import { fetchHistory, fetchZoneState } from '../api';
import { DegradedStateBanner, Panel } from '../components';
import { MiniChart } from '../MiniChart';
import { useApi } from '../hooks';
import type { HistoryEntry } from '../types';

export function HistoryPage() {
  const { zoneId = '' } = useParams<{ zoneId: string }>();
  const { data: history } = useApi(() => fetchHistory(96), 5000);
  const { data: zone } = useApi(() => fetchZoneState(zoneId), 5000);

  const entries: HistoryEntry[] = history?.history ?? [];

  const moistureSeries = {
    id: 'theta',
    label: 'θ root-zone',
    points: entries.map(e => ({ t: e.sim_time, v: e.theta_current })),
    style: 'solid' as const,
    color: 'var(--ink)',
  };

  const depletionSeries = {
    id: 'depletion',
    label: 'Depletion Dr (mm)',
    points: entries.filter(e => e.depletion_mm != null).map(e => ({ t: e.sim_time, v: e.depletion_mm! })),
    style: 'solid' as const,
    color: 'var(--warning)',
  };

  const hRules = zone?.soil
    ? [
        { value: zone.soil.theta_fc, label: 'FC', color: 'var(--info)' },
        { value: zone.soil.theta_wp, label: 'WP', color: 'var(--danger)' },
      ]
    : [];

  return (
    <div className="flex-col gap-6">
      <div>
        <div className="flex-row gap-2 text-sm text-muted" style={{ marginBottom: 8 }}>
          <Link to="/zones" className="link-inline">All Zones</Link>
          <span>/</span>
          <Link to={`/zones/${zoneId}`} className="link-inline">{zoneId}</Link>
          <span>/</span>
          <span>History</span>
        </div>
        <h1 className="text-heading">History & Trends</h1>
        <p className="text-sm text-muted" style={{ marginTop: 4 }}>
          Simulation history buffer — last {history?.count ?? 0} steps.
        </p>
      </div>

      {entries.length === 0 && (
        <DegradedStateBanner
          message="No history yet. Start the simulation and advance several steps to populate the history buffer."
        />
      )}

      <Panel title="Root-Zone Moisture">
        <MiniChart
          series={[moistureSeries]}
          hRules={hRules}
          yLabel="m³/m³"
          zone={zoneId}
          timeRange={`Last ${entries.length} steps`}
          height={200}
        />
      </Panel>

      <Panel title="Depletion (Dr)">
        <MiniChart
          series={[depletionSeries]}
          yLabel="mm"
          zone={zoneId}
          timeRange={`Last ${entries.length} steps`}
          height={160}
        />
      </Panel>

      {/* Event table */}
      <Panel title="Step Log">
        <table className="data-table">
          <thead>
            <tr>
              <th>Step</th>
              <th>Sim Time</th>
              <th>θ (m³/m³)</th>
              <th>Dr (mm)</th>
              <th>Rain (mm)</th>
              <th>Valve</th>
              <th>Anomaly</th>
            </tr>
          </thead>
          <tbody>
            {[...entries].reverse().slice(0, 50).map(e => (
              <tr key={e.step_index}>
                <td className="text-mono">{e.step_index}</td>
                <td className="text-mono text-sm">{e.sim_time.replace('T', ' ').slice(0, 16)}</td>
                <td className="text-mono">{e.theta_current.toFixed(4)}</td>
                <td className="text-mono">{e.depletion_mm?.toFixed(2) ?? '—'}</td>
                <td className="text-mono">{e.rainfall_mm.toFixed(1)}</td>
                <td>
                  <span style={{
                    padding: '1px 6px',
                    borderRadius: 2,
                    fontSize: 11,
                    fontWeight: 500,
                    background: e.valve_state === 'OPEN' ? 'var(--info-bg)' : 'var(--soft-surface)',
                    color: e.valve_state === 'OPEN' ? 'var(--info)' : 'var(--ink-muted)',
                  }}>
                    {e.valve_state}
                  </span>
                </td>
                <td>
                  {e.delivery_anomaly
                    ? <span className="text-danger text-sm">⚠ Anomaly</span>
                    : <span className="text-muted text-sm">—</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {entries.length > 50 && (
          <p className="text-micro text-muted" style={{ marginTop: 8 }}>
            Showing last 50 of {entries.length} steps.
          </p>
        )}
      </Panel>
    </div>
  );
}

export default HistoryPage;

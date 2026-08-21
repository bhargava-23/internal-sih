/**
 * DegradedStateBanner — persistent banner when simulation/forecast is unavailable.
 *
 * Rules (AGENTS.md §24, docs/09_UIUX_BRIEF.docx §25):
 *   - Must be explicit, specific, and actionable.
 *   - Never silently hide stale or missing data.
 *   - Use "danger" severity for faults, default (warning) for degraded.
 */

import type { ReactNode } from 'react';

interface DegradedStateBannerProps {
  message: string;
  severity?: 'warning' | 'danger';
  action?: { label: string; onClick: () => void };
}

export function DegradedStateBanner({
  message,
  severity = 'warning',
  action,
}: DegradedStateBannerProps) {
  return (
    <div className={`degraded-banner${severity === 'danger' ? ' danger' : ''}`} role="alert">
      <span aria-hidden="true">{severity === 'danger' ? '⛔' : '⚠'}</span>
      <span className="flex-1">{message}</span>
      {action && (
        <button className="btn btn-ghost btn-sm" onClick={action.onClick} type="button">
          {action.label}
        </button>
      )}
    </div>
  );
}

/**
 * StatusChip — zone/system state indicator.
 * Always has text label; color is secondary per the UX brief.
 */
interface StatusChipProps {
  state: 'normal' | 'warning' | 'danger' | 'info' | 'stale' | 'irrigating';
  label: string;
}

export function StatusChip({ state, label }: StatusChipProps) {
  const icons: Record<string, string> = {
    normal: '●', warning: '▲', danger: '■', info: '●', stale: '○', irrigating: '↓',
  };
  return (
    <span className={`chip ${state}`} aria-label={`Status: ${label}`}>
      <span aria-hidden="true">{icons[state]}</span>
      {label}
    </span>
  );
}

/**
 * MetricBlock — single numbered metric with label, value, unit, freshness.
 */
interface MetricBlockProps {
  label: string;
  value: string | number | null | undefined;
  unit?: string;
  freshness?: string;
  highlighted?: boolean;
  danger?: boolean;
  warning?: boolean;
}

export function MetricBlock({ label, value, unit, freshness, danger, warning }: MetricBlockProps) {
  const valueClass = danger ? 'text-danger' : warning ? 'text-warning' : '';
  return (
    <div className="metric-block">
      <div className="metric-label">{label}</div>
      <div className={`metric-value ${valueClass}`}>
        {value == null ? <span className="text-muted text-sm">—</span> : value}
        {value != null && unit && <span className="metric-unit">{unit}</span>}
      </div>
      {freshness && <div className="metric-freshness">{freshness}</div>}
    </div>
  );
}

/**
 * Panel — bordered surface container with optional header.
 */
interface PanelProps {
  title?: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}

export function Panel({ title, action, children, className = '' }: PanelProps) {
  return (
    <div className={`panel ${className}`}>
      {title && (
        <div className="panel-header">
          <span className="panel-title">{title}</span>
          {action}
        </div>
      )}
      <div className="panel-body">{children}</div>
    </div>
  );
}

/**
 * ThresholdBar — horizontal bar showing moisture % relative to FC with RAW/WP markers.
 */
interface ThresholdBarProps {
  theta: number;
  thetaFC: number;
  thetaWP: number;
  raw?: number;  // mm — derived from Layer 1; shown as fraction marker
}

export function ThresholdBar({ theta, thetaFC, thetaWP, raw }: ThresholdBarProps) {
  const range = thetaFC - thetaWP;
  const pct = range > 0 ? Math.max(0, Math.min(100, ((theta - thetaWP) / range) * 100)) : 0;

  // RAW as fraction of total range (if available, treat as mm and approximate %)
  // We show a simple %-within-range bar; actual RAW line requires TAW which comes from backend.
  const barColor = pct < 30 ? 'var(--danger)' : pct < 55 ? 'var(--warning)' : 'var(--success)';

  return (
    <div role="img" aria-label={`Moisture ${pct.toFixed(0)}% of available water`}>
      <div className="flex-row gap-2" style={{ marginBottom: 4 }}>
        <span className="text-micro text-muted">WP</span>
        <div className="threshold-bar-wrap flex-1">
          <div
            className="threshold-bar-fill"
            style={{ width: `${pct}%`, background: barColor }}
          />
          {raw != null && (
            <div
              className="threshold-marker"
              style={{ left: `${Math.min(95, Math.max(5, 30))}%`, background: 'var(--warning)' }}
              aria-label="RAW threshold"
            />
          )}
        </div>
        <span className="text-micro text-muted">FC</span>
      </div>
      <div className="flex-row" style={{ justifyContent: 'space-between' }}>
        <span className="text-micro text-muted">{thetaWP.toFixed(3)} m³/m³</span>
        <span className="text-micro" style={{ color: barColor }}>{theta.toFixed(3)}</span>
        <span className="text-micro text-muted">{thetaFC.toFixed(3)} m³/m³</span>
      </div>
    </div>
  );
}

/**
 * ValveIndicator — clear valve state visualization.
 * Never color-only per accessibility rules.
 */
interface ValveIndicatorProps {
  state: 'OPEN' | 'CLOSED';
  anomaly?: boolean;
  flowLMin?: number;
  pressureBar?: number;
}

export function ValveIndicator({ state, anomaly, flowLMin, pressureBar }: ValveIndicatorProps) {
  const isOpen = state === 'OPEN';
  return (
    <div
      className={`panel-body flex-col gap-2`}
      style={{ borderLeft: `3px solid ${isOpen ? 'var(--info)' : 'var(--rule)'}` }}
    >
      <div className="flex-row gap-2">
        <span
          aria-hidden="true"
          style={{ fontSize: 20 }}
        >
          {isOpen ? '🔓' : '🔒'}
        </span>
        <div>
          <div className="text-subhead">{isOpen ? 'Valve Open' : 'Valve Closed'}</div>
          {anomaly && (
            <div className="text-sm text-danger">⚠ Delivery anomaly detected</div>
          )}
        </div>
      </div>
      {isOpen && (
        <div className="flex-row gap-4">
          {flowLMin != null && (
            <div>
              <div className="metric-label">Flow</div>
              <div className="text-mono text-sm">{flowLMin.toFixed(1)} L/min</div>
            </div>
          )}
          {pressureBar != null && (
            <div>
              <div className="metric-label">Pressure</div>
              <div className="text-mono text-sm">{pressureBar.toFixed(2)} bar</div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

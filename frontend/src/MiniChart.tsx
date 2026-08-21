/**
 * MiniChart — lightweight SVG polyline chart for moisture / forecast / weather.
 *
 * Design rules (docs/09_UIUX_BRIEF.docx §19):
 *   - Every chart must state the time range and zone.
 *   - Observed vs forecast must differ by line STYLE (solid vs dashed), not color alone.
 *   - RAW and FC are threshold LINES, not filled regions.
 *   - Degraded/stale segments shown as a gap.
 *   - Direct labels preferred over legend-only color.
 */

import { useMemo } from 'react';

export interface ChartSeries {
  id: string;
  label: string;
  points: { t: string; v: number }[];
  style: 'solid' | 'dashed' | 'dotted';
  color: string;
  // If forecast, points are rendered with a different opacity
  isForecast?: boolean;
}

export interface HorizontalRule {
  value: number;
  label: string;
  color: string;
}

interface MiniChartProps {
  series: ChartSeries[];
  hRules?: HorizontalRule[];
  yLabel?: string;
  yMin?: number;
  yMax?: number;
  zone?: string;
  timeRange?: string;
  height?: number;
}

function buildPolyline(
  points: { t: string; v: number }[],
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number,
  w: number,
  h: number,
): string {
  if (points.length === 0) return '';
  const xRange = xMax - xMin || 1;
  const yRange = yMax - yMin || 1;
  const PAD_L = 52;
  const PAD_R = 12;
  const PAD_T = 12;
  const PAD_B = 28;
  const pw = w - PAD_L - PAD_R;
  const ph = h - PAD_T - PAD_B;

  return points
    .map(({ t, v }) => {
      const tx = new Date(t).getTime();
      const x = PAD_L + ((tx - xMin) / xRange) * pw;
      const y = PAD_T + (1 - (v - yMin) / yRange) * ph;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

function buildHRule(
  value: number,
  yMin: number,
  yMax: number,
  w: number,
  h: number,
): { y: number; x1: number; x2: number } {
  const PAD_L = 52, PAD_R = 12, PAD_T = 12, PAD_B = 28;
  const yRange = yMax - yMin || 1;
  const ph = h - PAD_T - PAD_B;
  const y = PAD_T + (1 - (value - yMin) / yRange) * ph;
  return { y, x1: PAD_L, x2: w - PAD_R };
}

const SVG_W = 600;

export function MiniChart({
  series,
  hRules = [],
  yLabel = 'm³/m³',
  yMin: yMinProp,
  yMax: yMaxProp,
  zone,
  timeRange,
  height = 180,
}: MiniChartProps) {
  const { xMin, xMax, yMin, yMax } = useMemo(() => {
    const allV = series.flatMap(s => s.points.map(p => p.v));
    const allT = series.flatMap(s => s.points.map(p => new Date(p.t).getTime()));
    const ruleVals = hRules.map(r => r.value);
    const allVals = [...allV, ...ruleVals];
    const rawMin = allVals.length ? Math.min(...allVals) : 0;
    const rawMax = allVals.length ? Math.max(...allVals) : 1;
    const pad = (rawMax - rawMin) * 0.08 || 0.01;
    return {
      xMin: allT.length ? Math.min(...allT) : 0,
      xMax: allT.length ? Math.max(...allT) : 1,
      yMin: yMinProp ?? rawMin - pad,
      yMax: yMaxProp ?? rawMax + pad,
    };
  }, [series, hRules, yMinProp, yMaxProp]);

  const PAD_L = 52, PAD_T = 12, PAD_B = 28;
  const h = height;

  // Y-axis ticks
  const yTicks = useMemo(() => {
    const n = 4;
    return Array.from({ length: n + 1 }, (_, i) => yMin + (i / n) * (yMax - yMin));
  }, [yMin, yMax]);

  if (series.every(s => s.points.length === 0)) {
    return (
      <div className="chart-wrap">
        {(zone || timeRange) && (
          <div className="chart-meta">{zone}{zone && timeRange ? ' · ' : ''}{timeRange}</div>
        )}
        <div
          style={{
            height,
            border: '1px solid var(--rule)',
            borderRadius: 'var(--radius)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: 'var(--ink-muted)',
            fontSize: 12,
            background: 'var(--canvas)',
          }}
        >
          No data available — advance simulation to see values.
        </div>
      </div>
    );
  }

  return (
    <div className="chart-wrap">
      {(zone || timeRange) && (
        <div className="chart-meta">{zone}{zone && timeRange ? ' · ' : ''}{timeRange}</div>
      )}
      <div style={{ border: '1px solid var(--rule)', borderRadius: 'var(--radius)', overflow: 'hidden', background: 'var(--surface)' }}>
        <svg
          viewBox={`0 0 ${SVG_W} ${h}`}
          width="100%"
          height={h}
          aria-label={`Chart: ${series.map(s => s.label).join(', ')}${zone ? ` for ${zone}` : ''}${timeRange ? `, ${timeRange}` : ''}`}
          role="img"
        >
          {/* Y-axis ticks and gridlines */}
          {yTicks.map(v => {
            const { y, x1, x2 } = buildHRule(v, yMin, yMax, SVG_W, h);
            return (
              <g key={v}>
                <line x1={x1} y1={y} x2={x2} y2={y} stroke="var(--rule)" strokeWidth={0.5} />
                <text x={x1 - 4} y={y + 4} textAnchor="end" fontSize={9} fill="var(--ink-muted)" fontFamily="JetBrains Mono, monospace">
                  {v.toFixed(3)}
                </text>
              </g>
            );
          })}

          {/* Y-axis label */}
          <text
            x={8}
            y={h / 2}
            textAnchor="middle"
            fontSize={9}
            fill="var(--ink-muted)"
            transform={`rotate(-90, 8, ${h / 2})`}
          >
            {yLabel}
          </text>

          {/* Horizontal threshold rules */}
          {hRules.map(rule => {
            const { y, x1, x2 } = buildHRule(rule.value, yMin, yMax, SVG_W, h);
            if (y < PAD_T || y > h - PAD_B) return null;
            return (
              <g key={rule.label}>
                <line
                  x1={x1} y1={y} x2={x2} y2={y}
                  stroke={rule.color}
                  strokeWidth={1}
                  strokeDasharray="4 3"
                />
                <text x={x2 + 2} y={y + 4} fontSize={9} fill={rule.color} fontFamily="JetBrains Mono, monospace">
                  {rule.label}
                </text>
              </g>
            );
          })}

          {/* Series */}
          {series.map(s => {
            if (s.points.length === 0) return null;
            const pts = buildPolyline(s.points, xMin, xMax, yMin, yMax, SVG_W, h);
            const dasharray =
              s.style === 'dashed' ? '6 4' : s.style === 'dotted' ? '2 3' : undefined;
            const opacity = s.isForecast ? 0.75 : 1;
            return (
              <polyline
                key={s.id}
                points={pts}
                fill="none"
                stroke={s.color}
                strokeWidth={s.isForecast ? 1.5 : 2}
                strokeDasharray={dasharray}
                opacity={opacity}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            );
          })}

          {/* Legend — inline labels at end of each line */}
          {series.map(s => {
            const last = s.points[s.points.length - 1];
            if (!last) return null;
            const tx = new Date(last.t).getTime();
            const xRange = xMax - xMin || 1;
            const yRange = yMax - yMin || 1;
            const pw = SVG_W - PAD_L - 12;
            const ph = h - PAD_T - PAD_B;
            const x = PAD_L + ((tx - xMin) / xRange) * pw;
            const y = PAD_T + (1 - (last.v - yMin) / yRange) * ph;
            return (
              <text key={`lbl-${s.id}`} x={Math.min(x, SVG_W - 80)} y={y - 6} fontSize={9} fill={s.color} fontFamily="JetBrains Mono, monospace" fontWeight={500}>
                {s.label}
              </text>
            );
          })}
        </svg>
      </div>

      {/* Legend row below chart */}
      <div className="flex-row gap-4" style={{ marginTop: 6, flexWrap: 'wrap' }}>
        {series.map(s => (
          <div key={`leg-${s.id}`} className="flex-row gap-1" style={{ alignItems: 'center' }}>
            <svg width={24} height={10} aria-hidden="true">
              <line
                x1={0} y1={5} x2={24} y2={5}
                stroke={s.color}
                strokeWidth={2}
                strokeDasharray={s.style === 'dashed' ? '5 3' : s.style === 'dotted' ? '2 2' : undefined}
              />
            </svg>
            <span className="text-micro text-muted">{s.label}{s.isForecast ? ' (forecast)' : ''}</span>
          </div>
        ))}
        {hRules.map(r => (
          <div key={`leg-r-${r.label}`} className="flex-row gap-1" style={{ alignItems: 'center' }}>
            <svg width={24} height={10} aria-hidden="true">
              <line x1={0} y1={5} x2={24} y2={5} stroke={r.color} strokeWidth={1.5} strokeDasharray="4 3" />
            </svg>
            <span className="text-micro" style={{ color: r.color }}>{r.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

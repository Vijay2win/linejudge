import React, { useMemo, useState } from 'react';
import type { TennisShotPlacement } from './types';

interface CourtHeatmapProps {
  placements: TennisShotPlacement[];
  title?: string;
  compact?: boolean;
}

type FilterKind = 'all' | 'in' | 'out' | 'forehand' | 'backhand' | 'serve';

export default function CourtHeatmap({
  placements,
  title = 'Shot Placement & Bounce Map',
  compact = false,
}: CourtHeatmapProps) {
  const [filter, setFilter] = useState<FilterKind>('all');

  const filtered = useMemo(() => {
    return placements.filter((p) => {
      if (filter === 'all') return true;
      if (filter === 'in') return p.outcome === 'in' || p.outcome === 'winner';
      if (filter === 'out') return p.outcome === 'out' || p.outcome === 'error';
      return p.shot_type === filter;
    });
  }, [placements, filter]);

  const inCount = placements.filter((p) => p.outcome === 'in' || p.outcome === 'winner').length;
  const inPct = placements.length > 0 ? Math.round((inCount / placements.length) * 100) : null;
  const deepCount = placements.filter((p) => p.y <= 24 || p.y >= 76).length;
  const deepPct = placements.length > 0 ? Math.round((deepCount / placements.length) * 100) : null;

  // Map 0..100 court coordinates onto SVG court playfield (x: 40..260, y: 36..424)
  const toSvg = (x: number, y: number) => ({
    cx: 40 + (Math.max(0, Math.min(100, x)) / 100) * 220,
    cy: 36 + (Math.max(0, Math.min(100, y)) / 100) * 388,
  });

  return (
    <div className={`court-map-card ${compact ? 'is-compact' : ''}`}>
      <div className="court-map-head">
        <div>
          <div className="section-label" style={{ marginBottom: 2 }}>
            🗺️ {title}
          </div>
          <div className="court-map-sub">
            {placements.length === 0
              ? 'Ball bounces & shot landings will plot here automatically'
              : `${placements.length} shots • ${inPct}% IN • ${deepPct}% Deep`}
          </div>
        </div>
      </div>

      {placements.length > 0 && (
        <div className="court-map-filters">
          {(['all', 'in', 'out', 'forehand', 'backhand', 'serve'] as FilterKind[]).map((f) => (
            <button
              key={f}
              type="button"
              className={`court-filter-pill ${filter === f ? 'is-active' : ''}`}
              onClick={() => setFilter(f)}
            >
              {f === 'all'
                ? `All (${placements.length})`
                : f.charAt(0).toUpperCase() + f.slice(1)}
            </button>
          ))}
        </div>
      )}

      <div className="court-svg-wrap">
        <svg viewBox="0 0 300 460" className="court-svg" role="img" aria-label="Tennis court shot placement heatmap">
          {/* Outer surround (US Open Green) */}
          <rect x="0" y="0" width="300" height="460" rx="16" fill="#0f3d2e" />

          {/* Main Court Surface (US Open Blue) */}
          <rect x="40" y="36" width="220" height="388" fill="#1d4ed8" stroke="#ffffff" strokeWidth="3" />

          {/* Subtle Deep / Mid Zone Shading */}
          <rect x="68" y="36" width="164" height="72" fill="rgba(74, 222, 128, 0.14)" />
          <rect x="68" y="352" width="164" height="72" fill="rgba(74, 222, 128, 0.14)" />

          {/* Singles Sidelines */}
          <line x1="68" y1="36" x2="68" y2="424" stroke="#ffffff" strokeWidth="2.5" />
          <line x1="232" y1="36" x2="232" y2="424" stroke="#ffffff" strokeWidth="2.5" />

          {/* Service Lines */}
          <line x1="68" y1="138" x2="232" y2="138" stroke="#ffffff" strokeWidth="2.5" />
          <line x1="68" y1="322" x2="232" y2="322" stroke="#ffffff" strokeWidth="2.5" />

          {/* Center Service Line */}
          <line x1="150" y1="138" x2="150" y2="322" stroke="#ffffff" strokeWidth="2.5" />

          {/* Center Baseline Marks */}
          <line x1="150" y1="36" x2="150" y2="46" stroke="#ffffff" strokeWidth="2.5" />
          <line x1="150" y1="414" x2="150" y2="424" stroke="#ffffff" strokeWidth="2.5" />

          {/* Net */}
          <line x1="28" y1="230" x2="272" y2="230" stroke="#e2e8f0" strokeWidth="4" strokeDasharray="6 4" />
          <circle cx="28" cy="230" r="4" fill="#e2e8f0" />
          <circle cx="272" cy="230" r="4" fill="#e2e8f0" />

          {/* Zone Labels */}
          <text x="150" y="76" textAnchor="middle" fill="rgba(255,255,255,0.42)" fontSize="10" fontWeight="700">
            DEEP ZONE
          </text>
          <text x="150" y="392" textAnchor="middle" fill="rgba(255,255,255,0.42)" fontSize="10" fontWeight="700">
            DEEP ZONE
          </text>

          {/* Plotted Bounce / Shot Dots */}
          {filtered.map((pt, idx) => {
            const { cx, cy } = toSvg(pt.x, pt.y);
            const isOut = pt.outcome === 'out' || pt.outcome === 'error';
            const isWinner = pt.outcome === 'winner';
            const fill = isOut ? '#ef4444' : isWinner ? '#facc15' : '#22c55e';
            return (
              <g key={idx}>
                <circle
                  cx={cx}
                  cy={cy}
                  r={isWinner ? 11 : 9}
                  fill={fill}
                  fillOpacity="0.26"
                />
                <circle
                  cx={cx}
                  cy={cy}
                  r={isWinner ? 6 : 5}
                  fill={fill}
                  stroke="#ffffff"
                  strokeWidth="1.5"
                >
                  <title>
                    {`${pt.shot_type.toUpperCase()} • ${pt.outcome.toUpperCase()}${
                      pt.speed_mph ? ` • ~${pt.speed_mph} mph` : ''
                    }`}
                  </title>
                </circle>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="court-map-legend">
        <span><i className="leg-dot is-in" /> IN</span>
        <span><i className="leg-dot is-win" /> Winner</span>
        <span><i className="leg-dot is-out" /> OUT / Error</span>
      </div>
    </div>
  );
}

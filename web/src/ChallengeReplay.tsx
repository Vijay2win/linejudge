import React, { useEffect, useState } from 'react';
import type { TennisLineCall } from './types';

export interface ReplayFrame {
  data_url: string;
  timestamp_sec: number;
  label: string;
}

interface ChallengeReplayProps {
  frames: ReplayFrame[];
  verdict: TennisLineCall | null;
  onClose: () => void;
}

export default function ChallengeReplay({ frames, verdict, onClose }: ChallengeReplayProps) {
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState<0.25 | 0.5 | 1>(0.5);

  useEffect(() => {
    setIdx(0);
    setPlaying(true);
  }, [frames]);

  useEffect(() => {
    if (!playing || frames.length <= 1) return;
    // Base frame interval ~450ms -> scaled by slow-mo speed
    const ms = Math.round(450 / speed);
    const t = window.setInterval(() => {
      setIdx((cur) => (cur + 1) % frames.length);
    }, ms);
    return () => window.clearInterval(t);
  }, [playing, speed, frames.length]);

  const current = frames[Math.min(idx, Math.max(0, frames.length - 1))];
  const vWord = (verdict?.verdict || 'REPLAY').toUpperCase();

  return (
    <div className="tennis-reset-backdrop" onClick={onClose}>
      <div
        className="challenge-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Challenge Instant Replay"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="challenge-head">
          <div className="challenge-title-row">
            <span className={`challenge-verdict-pill is-${vWord.toLowerCase()}`}>{vWord}</span>
            <strong>🔍 Challenge Replay</strong>
          </div>
          <button type="button" className="tennis-mini-ctrl" onClick={onClose}>
            ✕ Close
          </button>
        </div>

        <div className="challenge-stage">
          {current ? (
            <img src={current.data_url} alt={current.label} className="challenge-img" />
          ) : (
            <div className="empty-state">No buffered frames available yet.</div>
          )}
          {current && (
            <span className="challenge-frame-tag">
              Frame {idx + 1} / {frames.length} • {current.label}
            </span>
          )}
        </div>

        {frames.length > 1 && (
          <div className="challenge-scrub">
            <input
              type="range"
              min={0}
              max={frames.length - 1}
              value={idx}
              onChange={(e) => {
                setPlaying(false);
                setIdx(Number(e.target.value));
              }}
              aria-label="Scrub replay frame"
            />
          </div>
        )}

        <div className="challenge-controls">
          <button
            type="button"
            className="tennis-mini-ctrl"
            onClick={() => {
              setPlaying(false);
              setIdx((cur) => (cur - 1 + frames.length) % Math.max(1, frames.length));
            }}
          >
            ◀ Prev
          </button>
          <button
            type="button"
            className="btn-alert-watch"
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? '⏸ Pause' : '▶ Play'}
          </button>
          <button
            type="button"
            className="tennis-mini-ctrl"
            onClick={() => {
              setPlaying(false);
              setIdx((cur) => (cur + 1) % Math.max(1, frames.length));
            }}
          >
            Next ▶
          </button>
          <div className="challenge-speeds">
            {([0.25, 0.5, 1] as const).map((sp) => (
              <button
                key={sp}
                type="button"
                className={`court-filter-pill ${speed === sp ? 'is-active' : ''}`}
                onClick={() => setSpeed(sp)}
              >
                {sp}x
              </button>
            ))}
          </div>
        </div>

        {verdict && (
          <div className="challenge-info">
            <div className="challenge-info-meta">
              {verdict.line_name && verdict.line_name !== 'unknown'
                ? `${verdict.line_name.replace('_', ' ').toUpperCase()} • `
                : ''}
              {Math.round(verdict.confidence * 100)}% conf
              {verdict.shot_type && verdict.shot_type !== 'unknown'
                ? ` • ${verdict.shot_type.toUpperCase()}`
                : ''}
              {verdict.est_speed_mph ? ` • ~${verdict.est_speed_mph} mph` : ''}
            </div>
            <p>{verdict.margin || verdict.explanation}</p>
          </div>
        )}
      </div>
    </div>
  );
}

import React, { useEffect, useMemo, useState } from 'react';
import { IconPause, IconPlay, IconVolumeOff, IconVolumeOn } from './Icons';
import type { OutSequenceFrame, TennisLineCall } from './types';
import {
  announceUmpireCall,
  getCallLabel,
  isFaultOrOut,
  unlockUmpireAudio,
} from './umpireAudio';

interface OutCallStreamProps {
  calls: TennisLineCall[];
  liveRecording?: boolean;
  voiceEnabled?: boolean;
  onToggleVoice?: () => void;
  title?: string;
  sectionId?: string;
}

type FeedFilter = 'all' | 'fault' | 'net' | 'out';

function formatClock(sec?: number): string {
  if (typeof sec !== 'number' || !Number.isFinite(sec) || sec < 0) return '';
  const s = Math.floor(sec);
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem.toString().padStart(2, '0')}`;
}

function formatWallTime(ms?: number): string {
  if (!ms) return '';
  try {
    return new Date(ms).toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  } catch {
    return '';
  }
}

function getCallFrames(call: TennisLineCall): OutSequenceFrame[] {
  const lbl = getCallLabel(call);
  if (Array.isArray(call.out_sequence) && call.out_sequence.length > 0) {
    return call.out_sequence;
  }
  const keyImg = call.key_frame_data_url || call.snapshot_data_url;
  if (keyImg) {
    return [
      {
        frame_index: 1,
        label: `${lbl} key frame`,
        is_bounce: true,
        bbox: call.bounce_bbox ?? null,
        image_data_url: keyImg,
      },
    ];
  }
  return [];
}

function BBoxSvgOverlay({
  bbox,
  label,
  confidence,
}: {
  bbox?: [number, number, number, number] | null;
  label: string;
  confidence?: number;
}) {
  if (!bbox || bbox.length !== 4) return null;
  const [x1, y1, x2, y2] = bbox;
  const w = Math.max(12, x2 - x1);
  const h = Math.max(12, y2 - y1);
  const cx = x1 + w / 2;
  const cy = y1 + h / 2;
  const isFault = label.toUpperCase().includes('FAULT');
  const strokeColor = isFault ? '#f97316' : '#ef4444';
  const badgeFill = isFault ? 'rgba(234, 88, 12, 0.94)' : 'rgba(220, 38, 38, 0.94)';
  const tag =
    typeof confidence === 'number' && confidence > 0
      ? `${label} ${Math.round(confidence * 100)}%`
      : label;

  return (
    <svg
      className="out-bbox-svg"
      viewBox="0 0 1000 1000"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <rect
        x={x1}
        y={y1}
        width={w}
        height={h}
        fill={isFault ? 'rgba(249, 115, 22, 0.16)' : 'rgba(239, 68, 68, 0.16)'}
        stroke={strokeColor}
        strokeWidth="8"
        vectorEffect="non-scaling-stroke"
      />
      <circle
        cx={cx}
        cy={cy}
        r="14"
        fill="none"
        stroke="#fed7aa"
        strokeWidth="3"
        vectorEffect="non-scaling-stroke"
      />
      <rect
        x={Math.max(4, Math.min(750, x1))}
        y={Math.max(4, y1 - 54)}
        width="230"
        height="46"
        rx="8"
        fill={badgeFill}
      />
      <text
        x={Math.max(16, Math.min(762, x1 + 12))}
        y={Math.max(34, y1 - 22)}
        fill="#ffffff"
        fontSize="27"
        fontWeight="800"
        fontFamily="system-ui, -apple-system, sans-serif"
      >
        {tag}
      </text>
    </svg>
  );
}

function DisputeReviewModal({
  call,
  callNumber,
  onClose,
}: {
  call: TennisLineCall;
  callNumber: number;
  onClose: () => void;
}) {
  const label = getCallLabel(call);
  const stopLabel: 'FAULT' | 'NET' | 'OUT' =
    label === 'FAULT' ? 'FAULT' : label === 'NET' ? 'NET' : 'OUT';
  const frames = useMemo(() => getCallFrames(call), [call]);
  const bounceIdx = useMemo(() => {
    const found = frames.findIndex((f) => f.is_bounce);
    return found >= 0 ? found : Math.max(0, frames.length - 1);
  }, [frames]);

  const [activeIdx, setActiveIdx] = useState(bounceIdx);
  const [viewMode, setViewMode] = useState<'keyframe' | 'zoom'>('keyframe');
  const [looping, setLooping] = useState(false);
  const [loopSpeedMs, setLoopSpeedMs] = useState<number>(600);

  useEffect(() => {
    setActiveIdx(bounceIdx);
  }, [bounceIdx]);

  useEffect(() => {
    if (!looping || frames.length <= 1 || viewMode !== 'keyframe') return;
    const id = window.setInterval(() => {
      setActiveIdx((prev) => (prev + 1) % frames.length);
    }, loopSpeedMs);
    return () => window.clearInterval(id);
  }, [looping, frames.length, viewMode, loopSpeedMs]);

  const currentFrame = frames[activeIdx] || frames[0] || null;
  const showZoom = viewMode === 'zoom' && Boolean(call.zoom_crop_data_url);
  const imgUrl = showZoom
    ? call.zoom_crop_data_url || ''
    : currentFrame?.image_data_url || call.key_frame_data_url || call.snapshot_data_url || '';
  const bbox = showZoom ? null : currentFrame?.bbox || call.bounce_bbox || null;
  const lineLabel = (call.line_name || 'court line').replace(/_/g, ' ').toUpperCase();

  return (
    <div className="out-lightbox-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="Fault and Out Key Frame Review">
      <div className="out-lightbox-card" onClick={(e) => e.stopPropagation()}>
        <div className="out-lightbox-head">
          <div className="out-stream-badges">
            <span className={`out-verdict-pill ${stopLabel === 'FAULT' || stopLabel === 'NET' ? 'is-fault' : ''}`}>
              {stopLabel === 'FAULT' ? 'FAULT' : stopLabel === 'NET' ? 'NET' : 'OUT'} #{callNumber}
            </span>
            {call.court_side && call.court_side !== 'unknown' && (
              <span className="out-meta-pill">{call.court_side.toUpperCase()}</span>
            )}
            <span className="out-meta-pill">{lineLabel}</span>
            {call.confidence > 0 && (
              <span className="out-meta-pill">{Math.round(call.confidence * 100)}%</span>
            )}
            {typeof call.timestamp_sec === 'number' && call.timestamp_sec > 0 && (
              <span className="out-time-pill">Match {formatClock(call.timestamp_sec)}</span>
            )}
          </div>
          <div className="out-stream-tools">
            <button
              type="button"
              className="tennis-mini-ctrl is-loud-btn"
              onClick={() => {
                unlockUmpireAudio();
                announceUmpireCall({
                  label: stopLabel,
                  lineName: call.line_name,
                  courtSide: call.court_side,
                  margin: call.margin,
                  enabled: true,
                  includeStopPlayRepeat: true,
                });
              }}
            >
              <IconVolumeOn size={14} /> Call &ldquo;{stopLabel}&rdquo;
            </button>
            <button type="button" className="tennis-mini-ctrl" onClick={onClose}>
              ✕ Close
            </button>
          </div>
        </div>

        <div className="out-lightbox-img-wrap">
          {imgUrl ? (
            <>
              <img src={imgUrl} alt={`${stopLabel} review key frame`} />
              {!showZoom && bbox && (
                <BBoxSvgOverlay
                  bbox={bbox}
                  label={currentFrame?.is_bounce ? stopLabel : 'BALL'}
                  confidence={currentFrame?.is_bounce ? call.confidence : undefined}
                />
              )}
            </>
          ) : (
            <div className="out-stream-empty">No image frame captured for this call.</div>
          )}
          <div className="out-stream-stage-tag">
            {showZoom
              ? `Zoomed close-up (${stopLabel} box = ball)`
              : currentFrame
                ? `Frame ${activeIdx + 1}/${frames.length} • ${currentFrame.label}${currentFrame.is_bounce ? ` • ${stopLabel} KEY FRAME` : ''}`
                : `${stopLabel} Key Frame`}
          </div>
        </div>

        <div className="out-review-controls">
          <div className="out-stream-tools">
            <button
              type="button"
              className={`tennis-mini-ctrl ${viewMode === 'keyframe' ? 'is-active-loop' : ''}`}
              onClick={() => setViewMode('keyframe')}
            >
              Key Frame
            </button>
            {call.zoom_crop_data_url && (
              <button
                type="button"
                className={`tennis-mini-ctrl ${viewMode === 'zoom' ? 'is-active-loop' : ''}`}
                onClick={() => {
                  setLooping(false);
                  setViewMode('zoom');
                }}
              >
                Zoom Close-Up
              </button>
            )}
            {frames.length > 1 && (
              <>
                <button
                  type="button"
                  className={`tennis-mini-ctrl ${looping ? 'is-active-loop' : ''}`}
                  onClick={() => {
                    setViewMode('keyframe');
                    setLooping((v) => !v);
                  }}
                >
                  {looping ? <><IconPause size={13} /> Pause</> : <><IconPlay size={13} /> Loop</>}
                </button>
                <button
                  type="button"
                  className="tennis-mini-ctrl"
                  onClick={() => {
                    setLooping(false);
                    setViewMode('keyframe');
                    setActiveIdx((i) => (i - 1 + frames.length) % frames.length);
                  }}
                >
                  ◀ Prev
                </button>
                <button
                  type="button"
                  className="tennis-mini-ctrl"
                  onClick={() => {
                    setLooping(false);
                    setViewMode('keyframe');
                    setActiveIdx((i) => (i + 1) % frames.length);
                  }}
                >
                  Next ▶
                </button>
                <button
                  type="button"
                  className="tennis-mini-ctrl"
                  onClick={() => setLoopSpeedMs((ms) => (ms === 900 ? 600 : ms === 600 ? 320 : 900))}
                >
                  {loopSpeedMs === 900 ? '0.25x' : loopSpeedMs === 600 ? '0.5x' : '1x'}
                </button>
              </>
            )}
          </div>
        </div>

        {frames.length > 1 && (
          <div className="out-seq-strip" role="list" aria-label="Review sequence frames">
            {frames.map((fr, idx) => (
              <button
                key={`${fr.frame_index}-${idx}`}
                type="button"
                role="listitem"
                className={`out-seq-thumb ${
                  viewMode === 'keyframe' && activeIdx === idx ? 'is-selected' : ''
                } ${fr.is_bounce ? 'is-bounce' : ''}`}
                onClick={() => {
                  setLooping(false);
                  setViewMode('keyframe');
                  setActiveIdx(idx);
                }}
              >
                <img src={fr.image_data_url} alt={fr.label} />
                <span className="out-seq-thumb-lbl">
                  {fr.is_bounce ? `★ ${stopLabel}` : fr.label || `#${idx + 1}`}
                </span>
              </button>
            ))}
          </div>
        )}

        <div className="out-review-summary">
          <strong>{call.margin ? `${call.margin} — ` : ''}</strong>
          <span>{call.explanation}</span>
          {call.est_speed_mph ? <span className="muted"> • ~{call.est_speed_mph} mph</span> : null}
        </div>
      </div>
    </div>
  );
}

function OutCallCard({
  call,
  callNumber,
  onOpenReview,
}: {
  call: TennisLineCall;
  callNumber: number;
  onOpenReview: () => void;
}) {
  const label = getCallLabel(call);
  const stopLabel: 'FAULT' | 'NET' | 'OUT' =
    label === 'FAULT' ? 'FAULT' : label === 'NET' ? 'NET' : 'OUT';
  const frames = useMemo(() => getCallFrames(call), [call]);
  const bounceIdx = useMemo(() => {
    const found = frames.findIndex((f) => f.is_bounce);
    return found >= 0 ? found : Math.max(0, frames.length - 1);
  }, [frames]);

  const [activeIdx, setActiveIdx] = useState(bounceIdx);
  const [viewMode, setViewMode] = useState<'sequence' | 'zoom'>('sequence');
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    setActiveIdx(bounceIdx);
  }, [bounceIdx, call.captured_at_ms]);

  useEffect(() => {
    if (!playing || frames.length <= 1 || viewMode !== 'sequence') return;
    const id = window.setInterval(() => {
      setActiveIdx((prev) => (prev + 1) % frames.length);
    }, 520);
    return () => window.clearInterval(id);
  }, [playing, frames.length, viewMode]);

  const currentFrame = frames[activeIdx] || frames[0] || null;
  const showZoom = viewMode === 'zoom' && Boolean(call.zoom_crop_data_url);
  const activeImg = showZoom
    ? call.zoom_crop_data_url || ''
    : currentFrame?.image_data_url || call.key_frame_data_url || call.snapshot_data_url || '';
  const activeBbox = showZoom ? null : currentFrame?.bbox || call.bounce_bbox || null;

  const lineLabel = (call.line_name || 'court line').replace(/_/g, ' ').toUpperCase();
  const timeChip =
    formatWallTime(call.captured_at_ms) ||
    (typeof call.timestamp_sec === 'number' ? `t=${formatClock(call.timestamp_sec)}` : '');

  return (
    <article className={`out-stream-card ${stopLabel === 'FAULT' || stopLabel === 'NET' ? 'is-fault-card' : ''}`}>
      <div className="out-stream-card-head">
        <div className="out-stream-badges">
          <span className={`out-verdict-pill ${stopLabel === 'FAULT' || stopLabel === 'NET' ? 'is-fault' : ''}`}>
            {stopLabel === 'FAULT' ? 'FAULT' : stopLabel === 'NET' ? 'NET' : 'OUT'} #{callNumber}
          </span>
          {call.court_side && call.court_side !== 'unknown' && (
            <span className="out-meta-pill">{call.court_side.toUpperCase()}</span>
          )}
          <span className="out-meta-pill">{lineLabel}</span>
          {call.confidence > 0 && (
            <span className="out-meta-pill">{Math.round(call.confidence * 100)}%</span>
          )}
          {call.est_speed_mph ? (
            <span className="out-meta-pill">~{call.est_speed_mph} mph</span>
          ) : null}
          {timeChip ? <span className="out-time-pill">{timeChip}</span> : null}
        </div>
        <div className="out-stream-tools">
          <button
            type="button"
            className="tennis-mini-ctrl is-loud-btn"
            title={`Announce ${stopLabel}! loudly`}
            onClick={() => {
              unlockUmpireAudio();
              announceUmpireCall({
                label: stopLabel,
                lineName: call.line_name,
                courtSide: call.court_side,
                margin: call.margin,
                enabled: true,
                includeStopPlayRepeat: false,
              });
            }}
          >
            <IconVolumeOn size={13} /> Call
          </button>
          {frames.length > 1 && (
            <button
              type="button"
              className={`tennis-mini-ctrl ${playing ? 'is-active-loop' : ''}`}
              onClick={() => {
                setViewMode('sequence');
                setPlaying((p) => !p);
              }}
            >
              {playing ? <><IconPause size={13} /> Pause</> : <><IconPlay size={13} /> Loop</>}
            </button>
          )}
          {call.zoom_crop_data_url && (
            <button
              type="button"
              className={`tennis-mini-ctrl ${viewMode === 'zoom' ? 'is-active-loop' : ''}`}
              onClick={() => {
                setPlaying(false);
                setViewMode((m) => (m === 'zoom' ? 'sequence' : 'zoom'));
              }}
            >
              {viewMode === 'zoom' ? 'Key Frame' : 'Zoom'}
            </button>
          )}
          <button
            type="button"
            className="tennis-mini-ctrl is-review-btn"
            onClick={onOpenReview}
          >
            Review →
          </button>
        </div>
      </div>

      {activeImg && (
        <div
          className="out-stream-stage"
          role="button"
          tabIndex={0}
          title="Click key frame to open full-screen dispute review"
          onClick={onOpenReview}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              onOpenReview();
            }
          }}
        >
          <img
            src={activeImg}
            alt={`${stopLabel} key frame at ${lineLabel}`}
            className="out-stream-main-img"
          />
          {!showZoom && activeBbox && (
            <BBoxSvgOverlay
              bbox={activeBbox}
              label={currentFrame?.is_bounce ? stopLabel : 'BALL'}
              confidence={currentFrame?.is_bounce ? call.confidence : undefined}
            />
          )}
          <div className="out-stream-stage-tag">
            {showZoom
              ? `🔍 Zoomed Line Close-Up • Tap to Review`
              : currentFrame
                ? `★ Key Frame ${activeIdx + 1}/${frames.length} • ${currentFrame.label} • Tap to Review`
                : `★ ${stopLabel} Key Frame • Tap to Review`}
          </div>
        </div>
      )}

      {frames.length > 1 && (
        <div className="out-seq-strip" role="list" aria-label="Fault and out bounce sequence">
          {frames.map((fr, idx) => (
            <button
              key={`${fr.frame_index}-${idx}`}
              type="button"
              role="listitem"
              className={`out-seq-thumb ${
                viewMode === 'sequence' && activeIdx === idx ? 'is-selected' : ''
              } ${fr.is_bounce ? 'is-bounce' : ''}`}
              onClick={() => {
                setPlaying(false);
                setViewMode('sequence');
                setActiveIdx(idx);
              }}
            >
              <img src={fr.image_data_url} alt={fr.label} />
              <span className="out-seq-thumb-lbl">
                {fr.is_bounce ? `★ ${stopLabel}` : fr.label || `#${idx + 1}`}
              </span>
            </button>
          ))}
        </div>
      )}

      <div className="out-stream-caption">
        <strong>{call.margin ? `${call.margin} — ` : ''}</strong>
        <span>{call.explanation}</span>
      </div>
    </article>
  );
}

export default function OutCallStream({
  calls,
  liveRecording = false,
  voiceEnabled = true,
  onToggleVoice,
  title = 'Fault & Out Review',
  sectionId = 'fault-review-feed',
}: OutCallStreamProps) {
  const [filter, setFilter] = useState<FeedFilter>('all');
  const [reviewTarget, setReviewTarget] = useState<{ call: TennisLineCall; num: number } | null>(
    null
  );

  const faultAndOutCalls = useMemo(() => calls.filter((c) => isFaultOrOut(c)), [calls]);
  const serveFaultCount = useMemo(
    () => faultAndOutCalls.filter((c) => getCallLabel(c) === 'FAULT').length,
    [faultAndOutCalls]
  );
  const netLetCount = useMemo(
    () => faultAndOutCalls.filter((c) => getCallLabel(c) === 'NET').length,
    [faultAndOutCalls]
  );
  const rallyOutCount = faultAndOutCalls.length - serveFaultCount - netLetCount;

  const visibleCalls = useMemo(() => {
    if (filter === 'fault') {
      return faultAndOutCalls.filter((c) => getCallLabel(c) === 'FAULT');
    }
    if (filter === 'net') {
      return faultAndOutCalls.filter((c) => getCallLabel(c) === 'NET');
    }
    if (filter === 'out') {
      return faultAndOutCalls.filter((c) => getCallLabel(c) === 'OUT');
    }
    return faultAndOutCalls;
  }, [faultAndOutCalls, filter]);

  if (faultAndOutCalls.length === 0 && !liveRecording) {
    return null;
  }

  return (
    <section id={sectionId} className="out-stream-panel" aria-label="Fault and Out Review Feed">
      <div className="out-stream-header">
        <div>
          <div className="section-label" style={{ marginBottom: 2 }}>
            {title} ({faultAndOutCalls.length})
          </div>
          <p className="out-stream-sub">
            Click any fault or out key frame to inspect the bounce &amp; settle line calls. Loud{' '}
            <strong>FAULT!</strong> / <strong>OUT!</strong> alerts sound automatically so players
            stop playing immediately.
          </p>
        </div>

        <div className="out-header-actions">
          {onToggleVoice && (
            <button
              type="button"
              className={`tennis-mini-ctrl ${voiceEnabled ? 'is-loud-on' : ''}`}
              onClick={() => {
                unlockUmpireAudio();
                onToggleVoice();
              }}
            >
              {voiceEnabled ? <><IconVolumeOn size={13} /> Alerts ON</> : <><IconVolumeOff size={13} /> Muted</>}
            </button>
          )}
          <button
            type="button"
            className="tennis-mini-ctrl is-loud-btn"
            title="Test loud court FAULT! audio alert on your speaker"
            onClick={() => {
              unlockUmpireAudio();
              announceUmpireCall({
                label: 'FAULT',
                lineName: 'service_line',
                enabled: true,
                includeStopPlayRepeat: true,
              });
            }}
          >
            Test Fault
          </button>
          {liveRecording && (
            <span className="out-stream-live-pill">
              <span className="rec-dot-pulse is-inline" /> Live Alerting
            </span>
          )}
        </div>
      </div>

      {faultAndOutCalls.length > 0 && (
        <div className="out-filter-bar" role="tablist" aria-label="Filter faults and outs">
          <button
            type="button"
            role="tab"
            aria-selected={filter === 'all'}
            className={`court-filter-pill ${filter === 'all' ? 'is-active' : ''}`}
            onClick={() => setFilter('all')}
          >
            All Faults &amp; Outs ({faultAndOutCalls.length})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={filter === 'fault'}
            className={`court-filter-pill ${filter === 'fault' ? 'is-active' : ''}`}
            onClick={() => setFilter('fault')}
          >
            Serve Faults ({serveFaultCount})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={filter === 'net'}
            className={`court-filter-pill ${filter === 'net' ? 'is-active' : ''}`}
            onClick={() => setFilter('net')}
          >
            Net / Let ({netLetCount})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={filter === 'out'}
            className={`court-filter-pill ${filter === 'out' ? 'is-active' : ''}`}
            onClick={() => setFilter('out')}
          >
            Out — Both Sides ({rallyOutCount})
          </button>
        </div>
      )}

      {visibleCalls.length === 0 ? (
        <div className="out-stream-empty">
          {faultAndOutCalls.length === 0
            ? 'No faults or outs yet — every FAULT or OUT call will loudly alert players to stop play and stream its clickable key frame image with red bounding box right here.'
            : 'No calls match this filter yet.'}
        </div>
      ) : (
        <div className="out-stream-list">
          {visibleCalls.map((call, idx) => {
            const callNumber = visibleCalls.length - idx;
            return (
              <OutCallCard
                key={`${call.captured_at_ms || idx}-${idx}`}
                call={call}
                callNumber={callNumber}
                onOpenReview={() => setReviewTarget({ call, num: callNumber })}
              />
            );
          })}
        </div>
      )}

      {reviewTarget && (
        <DisputeReviewModal
          call={reviewTarget.call}
          callNumber={reviewTarget.num}
          onClose={() => setReviewTarget(null)}
        />
      )}
    </section>
  );
}

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  IconActivity,
  IconClock,
  IconClose,
  IconLayers,
  IconMessage,
  IconPause,
  IconPlay,
  IconRotateCw,
  IconTarget,
  IconTrash,
  IconVolumeOff,
  IconVolumeOn,
} from './Icons';
import type { MatchTurnState } from './matchTurnTracker';
import type { CourtCalibration, DistanceMetricsSnapshot } from './onDeviceJudge';
import type {
  RallyTimelineEvent,
  TennisHighlightItem,
  TennisLineCall,
  TennisShotPlacement,
} from './types';
import { announceUmpireCall, getCallLabel, isFaultOrOut, unlockUmpireAudio } from './umpireAudio';

export type StudioTab = 'ball_path' | 'bounces' | 'sounds' | 'timeline';
export type VideoPreviewMode = 'thumbnail' | 'full' | 'hidden';
export type CourtOrientation2D = 0 | 1 | 2 | 3; // 0=Behind Near, 1=Sideline Right, 2=Behind Far, 3=Sideline Left

export interface StudioSampledFrame {
  data_url: string;
  timestamp_sec: number;
  label: string;
  tag?: string;
  is_bounce?: boolean;
  verdict?: 'IN' | 'OUT' | 'FAULT' | 'NET' | 'UNCLEAR';
}

export interface StudioJumpEvent {
  id: string;
  label: string;
  timestampSec: number;
  kind: 'serve' | 'fault' | 'out' | 'highlight' | 'lowlight' | 'rally';
  call?: TennisLineCall;
}

export interface LiveBallSample {
  x: number; // 0..1000 normalized camera x
  y: number; // 0..1000 normalized camera y
  u?: number; // calibrated top-down court x (0..100)
  v?: number; // calibrated top-down court y (0..100)
  z?: number; // estimated 3D arc height (0..32)
  ts: number;
  label?: 'IN' | 'OUT' | 'FAULT' | 'NET';
  speedMph?: number;
  margin?: string;
  timestampSec?: number;
}

interface TennisVideoStudioProps {
  mode: 'live' | 'replay';
  active: boolean;
  elapsedSec: number;
  durationSec: number;
  playing: boolean;
  playbackRate?: 0.25 | 0.5 | 1 | 1.5;
  onChangePlaybackRate?: (rate: 0.25 | 0.5 | 1 | 1.5) => void;
  onTogglePlayPause?: () => void;
  onSeekTo?: (sec: number) => void;
  voiceEnabled: boolean;
  onToggleVoice: () => void;
  showBoxes: boolean;
  onToggleBoxes: () => void;
  ballTrailEnabled: boolean;
  onToggleBallTrail: () => void;
  waveformBars: number[];
  lineCalls: TennisLineCall[];
  placements: TennisShotPlacement[];
  highlights?: TennisHighlightItem[];
  lowlights?: TennisHighlightItem[];
  sampledFrames: StudioSampledFrame[];
  onInspectCall?: (call: TennisLineCall) => void;
  onInspectFrame?: (frame: StudioSampledFrame) => void;
  videoSlot: React.ReactNode;
  footerNote?: string;
  pipMode?: boolean;
  defaultTab?: StudioTab;
  bounceWindowMinutes?: number;
  nowMs?: number;
  videoPreviewMode?: VideoPreviewMode;
  onChangeVideoPreviewMode?: (next: VideoPreviewMode) => void;
  previewLabel?: string;
  fullScreenLive?: boolean;
  splitWatchLive?: boolean;
  liveHudLeft?: React.ReactNode;
  liveHudRight?: React.ReactNode;
  liveHudBottomLeft?: React.ReactNode;
  livePlaybackBar?: React.ReactNode;
  liveAlertBanner?: React.ReactNode;
  liveBallTrail?: LiveBallSample[];
  liveBallTrailRef?: React.MutableRefObject<LiveBallSample[]>;
  liveDetectedBounces?: LiveBallSample[];
  rallyStartMs?: number;
  timelineEvents?: RallyTimelineEvent[];
  onClearTimeline?: () => void;
  onClearCourtMap?: () => void;
  courtCalibration?: CourtCalibration | null;
  courtMode?: 'singles' | 'doubles';
  matchTurnState?: MatchTurnState | null;
  distanceMetrics?: DistanceMetricsSnapshot | null;
  onToggleServerSide?: () => void;
}

interface BouncePoint {
  id: string;
  x: number; // 0..100 (left..right sideline)
  y: number; // 0..100 (0 far baseline .. 50 net .. 100 near baseline)
  label: 'IN' | 'OUT' | 'FAULT' | 'NET';
  timestampSec: number;
  shotType: string;
  speedMph: number;
  lineName: string;
  margin: string;
  confidence: number;
  capturedAtMs?: number;
  call?: TennisLineCall;
}

function formatMMSS(sec: number): string {
  const s = Math.max(0, Math.floor(Number.isFinite(sec) ? sec : 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem.toString().padStart(2, '0')}`;
}

const ORIENTATION_LABELS: Record<CourtOrientation2D, string> = {
  0: 'Cam: Near',
  1: 'Cam: Right',
  2: 'Cam: Far',
  3: 'Cam: Left',
};

/**
 * Infers the clearest 2D court orientation + camera-badge position from live court line geometry
 * so the 2D court map aligns 1:1 with what the viewer sees in the camera/video!
 */
function inferCameraOrientation2D(cal?: CourtCalibration | null): {
  orientation: CourtOrientation2D;
  camOffsetNorm: number; // 0..1 along the camera edge (0.5 = center, <0.45 = left corner, >0.55 = right corner)
  camCornerLabel: string;
} {
  if (!cal) {
    return { orientation: 0, camOffsetNorm: 0.5, camCornerLabel: 'CAM' };
  }
  const farW = Math.max(0.05, cal.farRightX - cal.farLeftX);
  const nearW = Math.max(0.05, cal.nearRightX - cal.nearLeftX);
  const spanY = Math.max(0.05, cal.nearY - cal.farY);

  // Side-on camera: court trapezoid has almost no foreshortening (nearW ~= farW) and is wide & flat
  if (cal.locked && nearW / farW < 1.08 && spanY < 0.36 && nearW > 0.62) {
    return { orientation: 3, camOffsetNorm: 0.5, camCornerLabel: 'CAM (SIDE)' };
  }

  // Standard behind-baseline or corner-behind-baseline camera (e.g. fence mount, IMG_2398, caltennis):
  // FAR baseline at TOP, NET horizontal in middle, NEAR baseline + CAM at BOTTOM!
  const farMidX = (cal.farLeftX + cal.farRightX) / 2;
  const nearMidX = (cal.nearLeftX + cal.nearRightX) / 2;
  // Perspective shift tells which corner the camera sits behind
  const offset = Math.max(0.16, Math.min(0.84, 0.5 + (farMidX - nearMidX) * 1.9));
  const camCornerLabel =
    offset < 0.38 ? 'CAM (LEFT)' : offset > 0.62 ? 'CAM (RIGHT)' : 'CAM';
  return { orientation: 0, camOffsetNorm: offset, camCornerLabel };
}

/**
 * Camera-Aligned 2D Top-Down Tennis Court Map.
 * Always pure 2D (zero 3D isometric distortion) and oriented to match the camera's exact viewpoint
 * so left/right sidelines, far/near baselines, IN/OUT zones, and live ball bounces match the video 1:1.
 */
function CourtMap2D({
  bounces,
  selectedIdx,
  orientation,
  camOffsetNorm,
  camCornerLabel,
  isAutoOriented,
  courtMode = 'doubles',
  ballTrailEnabled,
  showShotArrow,
  showStepper,
  windowLabel,
  liveBallTrail = [],
  liveBallTrailRef,
  liveDetectedBounces = [],
  nowMs,
  matchTurnState = null,
  distanceMetrics = null,
  onToggleServerSide,
  onCycleOrientation,
  onResetAutoOrientation,
  mapScope = 'rally',
  onToggleMapScope,
  onClearMap,
  onSelectIdx,
  onInspectBounce,
}: {
  bounces: BouncePoint[];
  selectedIdx: number;
  orientation: CourtOrientation2D;
  camOffsetNorm: number;
  camCornerLabel: string;
  isAutoOriented: boolean;
  courtMode?: 'singles' | 'doubles';
  ballTrailEnabled: boolean;
  showShotArrow: boolean;
  showStepper: boolean;
  windowLabel?: string;
  liveBallTrail?: LiveBallSample[];
  liveBallTrailRef?: React.MutableRefObject<LiveBallSample[]>;
  liveDetectedBounces?: LiveBallSample[];
  nowMs?: number;
  matchTurnState?: MatchTurnState | null;
  distanceMetrics?: DistanceMetricsSnapshot | null;
  onToggleServerSide?: () => void;
  onCycleOrientation: () => void;
  onResetAutoOrientation?: () => void;
  mapScope?: 'rally' | 'all';
  onToggleMapScope?: () => void;
  onClearMap?: () => void;
  onSelectIdx: (idx: number) => void;
  onInspectBounce?: (b: BouncePoint) => void;
}) {
  const trailCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const isVertical = orientation === 0 || orientation === 2;
  const vbW = isVertical ? 280 : 430;
  const vbH = isVertical ? 430 : 280;

  // Inner blue playing court rectangle inside viewBox (generous green outer surround on all 4 sides for OUT calls!)
  const cX = isVertical ? 44 : 46;
  const cY = isVertical ? 46 : 44;
  const cW = isVertical ? 192 : 338;
  const cH = isVertical ? 338 : 192;

  // Map canonical court (u: 0..100 left..right doubles sidelines, v: 0..100 far..near baselines) to 2D SVG coords
  const toXY = (u: number, v: number): [number, number] => {
    const cu = Math.max(-12, Math.min(112, u));
    const cv = Math.max(-9, Math.min(109, v));
    if (orientation === 0) {
      // Behind Near Baseline: FAR top, NEAR bottom, LEFT left, RIGHT right
      return [Number((cX + (cu / 100) * cW).toFixed(1)), Number((cY + (cv / 100) * cH).toFixed(1))];
    }
    if (orientation === 2) {
      // Behind Far Baseline (180°): NEAR top, FAR bottom
      return [
        Number((cX + ((100 - cu) / 100) * cW).toFixed(1)),
        Number((cY + ((100 - cv) / 100) * cH).toFixed(1)),
      ];
    }
    if (orientation === 1) {
      // Sideline Right (90° CW): NEAR left, FAR right, net vertical
      return [
        Number((cX + ((100 - cv) / 100) * cW).toFixed(1)),
        Number((cY + (cu / 100) * cH).toFixed(1)),
      ];
    }
    // Sideline Left (270° CW): FAR left, NEAR right, net vertical
    return [
      Number((cX + (cv / 100) * cW).toFixed(1)),
      Number((cY + ((100 - cu) / 100) * cH).toFixed(1)),
    ];
  };

  // Zero-React-re-render 60fps GPU canvas overlay for the live TrackNet moving yellow ball trail on 2D court!
  useEffect(() => {
    if (!liveBallTrailRef) return;
    let cancelled = false;
    let raf = 0;
    let lastSig = '';
    const dpr = Math.min(2, window.devicePixelRatio || 1);

    const draw = () => {
      if (cancelled) return;
      raf = window.requestAnimationFrame(draw);
      const canvas = trailCanvasRef.current;
      if (!canvas) return;
      const pts = liveBallTrailRef.current;
      const last = pts.length > 0 ? pts[pts.length - 1] : null;
      const sig = `${ballTrailEnabled ? 1 : 0}_${orientation}_${pts.length}_${last ? `${last.ts}_${last.x}_${last.y}` : 'empty'}`;
      if (sig === lastSig) return;
      lastSig = sig;

      const cw = vbW * dpr;
      const ch = vbH * dpr;
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, vbW, vbH);
      if (!ballTrailEnabled || pts.length < 2) return;

      const projPts = pts.map((pt) => {
        const u = typeof pt.u === 'number' ? pt.u : pt.x / 10;
        const v = typeof pt.v === 'number' ? pt.v : pt.y / 10;
        return toXY(u, v);
      });

      ctx.save();
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.55)';
      ctx.lineWidth = 5.0;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(projPts[0][0], projPts[0][1]);
      for (let i = 1; i < projPts.length - 1; i += 1) {
        const midX = (projPts[i][0] + projPts[i + 1][0]) / 2;
        const midY = (projPts[i][1] + projPts[i + 1][1]) / 2;
        ctx.quadraticCurveTo(projPts[i][0], projPts[i][1], midX, midY);
      }
      const tail = projPts[projPts.length - 1];
      ctx.lineTo(tail[0], tail[1]);
      ctx.stroke();

      ctx.strokeStyle = '#eaff2a';
      ctx.lineWidth = 2.8;
      ctx.stroke();

      // Glowing live ball head
      ctx.fillStyle = 'rgba(234, 255, 42, 0.28)';
      ctx.beginPath();
      ctx.arc(tail[0], tail[1], 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#eaff2a';
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(tail[0], tail[1], 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    };

    raf = window.requestAnimationFrame(draw);
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(raf);
    };
  }, [liveBallTrailRef, ballTrailEnabled, orientation, vbW, vbH]);

  const activeBounce = bounces[selectedIdx] || bounces[bounces.length - 1] || null;
  const prevBounce = selectedIdx > 0 ? bounces[selectedIdx - 1] : null;
  const isStop =
    activeBounce &&
    (activeBounce.label === 'OUT' || activeBounce.label === 'FAULT' || activeBounce.label === 'NET');
  const nowClock = nowMs || Date.now();

  // Compute shot origin -> bounce line for the active verified bounce
  const originU = prevBounce ? prevBounce.x : activeBounce && activeBounce.y < 50 ? 52 : 48;
  const originV = prevBounce ? prevBounce.y : activeBounce && activeBounce.y < 50 ? 96 : 4;
  const startPt = activeBounce ? toXY(originU, originV) : null;
  const bouncePt = activeBounce ? toXY(activeBounce.x, activeBounce.y) : null;

  // Singles alleys polygons (dimmed subtly in Singles mode so active boundary lines are unmistakable!)
  const rectFromUV = (u1: number, v1: number, u2: number, v2: number) => {
    const [x1, y1] = toXY(u1, v1);
    const [x2, y2] = toXY(u2, v2);
    return {
      x: Math.min(x1, x2),
      y: Math.min(y1, y2),
      width: Math.abs(x2 - x1),
      height: Math.abs(y2 - y1),
    };
  };
  const leftAlley = rectFromUV(0, 0, 13, 100);
  const rightAlley = rectFromUV(87, 0, 100, 100);

  // Court line segments in canonical (u, v)
  const outerLines: Array<[[number, number], [number, number]]> = [
    [[0, 0], [100, 0]],
    [[0, 100], [100, 100]],
    [[0, 0], [0, 100]],
    [[100, 0], [100, 100]],
  ];
  const singlesLines: Array<[[number, number], [number, number]]> = [
    [[13, 0], [13, 100]],
    [[87, 0], [87, 100]],
  ];
  const serviceLines: Array<[[number, number], [number, number]]> = [
    [[13, 23], [87, 23]],
    [[13, 77], [87, 77]],
    [[50, 23], [50, 77]],
    // Center service hash marks on baselines
    [[50, 0], [50, 3]],
    [[50, 97], [50, 100]],
  ];
  const netEnds = [toXY(-5, 50), toXY(105, 50)];

  // Camera position badge along bottom edge (always oriented so camera is at the bottom of the 2D map!)
  const camBadgeX = isVertical
    ? Math.max(54, Math.min(vbW - 54, cX + camOffsetNorm * cW))
    : vbW / 2;
  const camBadgeY = vbH - 13;

  // End labels matching the active orientation
  const topLabel = orientation === 0 ? 'FAR BASELINE' : orientation === 2 ? 'NEAR BASELINE' : '';
  const leftLabel = orientation === 1 ? 'NEAR' : orientation === 3 ? 'FAR' : '';
  const rightLabel = orientation === 1 ? 'FAR' : orientation === 3 ? 'NEAR' : '';

  const inCnt = bounces.filter((b) => b.label === 'IN').length;
  const outCnt = bounces.filter((b) => b.label === 'OUT').length;
  const faultCnt = bounces.filter((b) => b.label === 'FAULT').length;
  const netCnt = bounces.filter((b) => b.label === 'NET').length;

  return (
    <div className="studio-companion-box is-2d-court-box">
      <div className="court2d-header">
        <div className="court2d-top">
          <div className="court2d-status-group">
            {matchTurnState ? (
              <button
                type="button"
                className="court2d-turn-pill"
                onClick={onToggleServerSide}
                title="Switch serving side"
              >
                <span className="serve-indicator-dot" aria-hidden="true" />
                <span>
                  Pt {matchTurnState.pointNumber} · {matchTurnState.serverSide === 'near' ? 'Near' : 'Far'}
                  {matchTurnState.phase === 'in_rally'
                    ? ` · Rally (${matchTurnState.rallyShots})`
                    : matchTurnState.phase === 'point_over'
                      ? ' · Point Over'
                      : ` · ${matchTurnState.serveNumber === 1 ? '1st' : '2nd'} Serve`}
                </span>
              </button>
            ) : (
              <span className="court2d-window-lbl">
                {windowLabel || `${bounces.length} bounce${bounces.length === 1 ? '' : 's'}`}
              </span>
            )}
          </div>

          <div className="studio-2d-orient-controls">
            {onToggleMapScope && (
              <button
                type="button"
                className={`studio-orient-btn ${mapScope === 'rally' ? 'is-active-scope' : ''}`}
                onClick={onToggleMapScope}
                title={
                  mapScope === 'rally'
                    ? 'Auto-clears when each new rally starts — tap to show all bounces'
                    : 'Showing all recent bounces — tap to auto-clear per rally'
                }
              >
                <IconLayers size={12} />
                <span>{mapScope === 'rally' ? 'Rally' : 'All'}</span>
              </button>
            )}
            {onClearMap && bounces.length > 0 && (
              <button
                type="button"
                className="studio-orient-btn"
                onClick={onClearMap}
                title="Clear 2D court map"
              >
                <IconTrash size={12} />
                <span>Clear</span>
              </button>
            )}
            {!isAutoOriented && onResetAutoOrientation && (
              <button
                type="button"
                className="studio-orient-btn"
                onClick={onResetAutoOrientation}
                title="Auto-align 2D court to camera position"
              >
                Auto
              </button>
            )}
            <button
              type="button"
              className="studio-orient-btn is-icon-only"
              onClick={onCycleOrientation}
              aria-label={`Rotate 2D court (${ORIENTATION_LABELS[orientation]})`}
              title={`Rotate 2D court (${ORIENTATION_LABELS[orientation]})`}
            >
              <IconRotateCw size={13} />
            </button>
          </div>
        </div>

        <div className="court2d-stats">
          <span className="studio-legend-dots">
            <em className="dot-in">● IN {inCnt}</em>
            <em className="dot-out">● OUT {outCnt}</em>
            <em className="dot-fault">● FLT {faultCnt}</em>
            {netCnt > 0 && <em className="dot-net">● NET {netCnt}</em>}
          </span>
          <span className="court2d-metric-readout">
            {distanceMetrics?.lastBounceMarginLabel ||
              (distanceMetrics && distanceMetrics.players.length > 0
                ? `${distanceMetrics.players.length} players`
                : '')}
          </span>
        </div>
      </div>

      <div
        className={`studio-court-canvas-wrap ${isVertical ? 'is-vertical-2d' : 'is-horizontal-2d'}`}
      >
        <svg
          viewBox={`0 0 ${vbW} ${vbH}`}
          className="studio-2d-svg"
          role="img"
          aria-label="Camera-aligned 2D tennis court bounce map"
        >
          {/* Outer green surround (OUT area) */}
          <rect
            x="10"
            y="10"
            width={vbW - 20}
            height={vbH - 20}
            rx="12"
            fill="#276b5e"
            stroke="rgba(255,255,255,0.12)"
            strokeWidth="1"
          />

          {/* Inner blue playing court */}
          <rect x={cX} y={cY} width={cW} height={cH} fill="#396ca3" />

          {/* Subtle shading on doubles alleys when in Singles mode so active lines are unmistakable */}
          {courtMode === 'singles' && (
            <>
              <rect {...leftAlley} fill="rgba(15, 23, 42, 0.24)" />
              <rect {...rightAlley} fill="rgba(15, 23, 42, 0.24)" />
            </>
          )}

          {/* Outer doubles boundary lines */}
          {outerLines.map(([a, b], idx) => {
            const [x1, y1] = toXY(a[0], a[1]);
            const [x2, y2] = toXY(b[0], b[1]);
            return (
              <line
                key={`outer_${idx}`}
                x1={x1}
                y1={y1}
                x2={x2}
                y2={y2}
                stroke="#ffffff"
                strokeWidth={courtMode === 'doubles' ? '2.2' : '1.4'}
                strokeOpacity={courtMode === 'doubles' ? 0.96 : 0.65}
              />
            );
          })}

          {/* Inner singles sidelines */}
          {singlesLines.map(([a, b], idx) => {
            const [x1, y1] = toXY(a[0], a[1]);
            const [x2, y2] = toXY(b[0], b[1]);
            return (
              <line
                key={`singles_${idx}`}
                x1={x1}
                y1={y1}
                x2={x2}
                y2={y2}
                stroke="#ffffff"
                strokeWidth={courtMode === 'singles' ? '2.2' : '1.35'}
                strokeOpacity={courtMode === 'singles' ? 0.96 : 0.72}
              />
            );
          })}

          {/* Service lines & center baseline marks */}
          {serviceLines.map(([a, b], idx) => {
            const [x1, y1] = toXY(a[0], a[1]);
            const [x2, y2] = toXY(b[0], b[1]);
            return (
              <line
                key={`svc_${idx}`}
                x1={x1}
                y1={y1}
                x2={x2}
                y2={y2}
                stroke="#ffffff"
                strokeWidth="1.5"
                strokeOpacity="0.9"
              />
            );
          })}

          {/* Net posts & crisp dashed net line */}
          <line
            x1={netEnds[0][0]}
            y1={netEnds[0][1]}
            x2={netEnds[1][0]}
            y2={netEnds[1][1]}
            stroke="#f8fafc"
            strokeWidth="2.6"
            strokeDasharray="5 3"
          />
          <circle cx={netEnds[0][0]} cy={netEnds[0][1]} r="3" fill="#e2e8f0" />
          <circle cx={netEnds[1][0]} cy={netEnds[1][1]} r="3" fill="#e2e8f0" />

          {/* Clear orientation labels so viewer never has to guess which end is which */}
          {topLabel && (
            <text
              x={vbW / 2}
              y="28"
              textAnchor="middle"
              fill="rgba(226, 232, 240, 0.72)"
              fontSize="9.5"
              fontWeight="700"
              letterSpacing="0.12em"
              fontFamily="system-ui, -apple-system, sans-serif"
            >
              {topLabel}
            </text>
          )}
          {leftLabel && (
            <text
              x="27"
              y={vbH / 2}
              textAnchor="middle"
              fill="rgba(226, 232, 240, 0.72)"
              fontSize="9.5"
              fontWeight="700"
              letterSpacing="0.1em"
              transform={`rotate(-90 27 ${vbH / 2})`}
              fontFamily="system-ui, -apple-system, sans-serif"
            >
              {leftLabel}
            </text>
          )}
          {rightLabel && (
            <text
              x={vbW - 27}
              y={vbH / 2}
              textAnchor="middle"
              fill="rgba(226, 232, 240, 0.72)"
              fontSize="9.5"
              fontWeight="700"
              letterSpacing="0.1em"
              transform={`rotate(90 ${vbW - 27} ${vbH / 2})`}
              fontFamily="system-ui, -apple-system, sans-serif"
            >
              {rightLabel}
            </text>
          )}

          {/* Active server position indicator on the serving baseline (Deuce vs Ad side!) */}
          {matchTurnState && (() => {
            const isNearSrv = matchTurnState.serverSide === 'near';
            const isDeuce = matchTurnState.serveBox === 'deuce';
            const srvU = isNearSrv ? (isDeuce ? 68 : 32) : isDeuce ? 32 : 68;
            const srvV = isNearSrv ? 103.5 : -3.5;
            const [sx, sy] = toXY(srvU, srvV);
            const isServingNow = matchTurnState.phase === 'serving' || matchTurnState.phase === 'ready_to_serve';
            return (
              <g aria-label="Active server position" opacity={isServingNow ? 1 : 0.65}>
                <circle
                  cx={sx}
                  cy={sy}
                  r="5.5"
                  fill={isServingNow ? '#d9f93b' : 'rgba(217,249,59,0.45)'}
                  stroke="#0f172a"
                  strokeWidth="1.2"
                />
                <text
                  x={sx}
                  y={sy + 2.5}
                  textAnchor="middle"
                  fill="#0f172a"
                  fontSize="6.8"
                  fontWeight="800"
                  fontFamily="-apple-system, system-ui, sans-serif"
                >
                  S{matchTurnState.serveNumber}
                </text>
              </g>
            );
          })()}

          {/* Live moving player markers & subtle footwork trails (human-scale court positioning!) */}
          {distanceMetrics &&
            distanceMetrics.players.map((pl) => {
              const clampedV = Math.max(-6, Math.min(101.5, pl.v));
              const [px, py] = toXY(pl.u, clampedV);
              const col = pl.side === 'near' ? '#38bdf8' : '#fb923c';
              return (
                <g key={pl.id} aria-label={`Player ${pl.label} at ${pl.distToNetFt}ft from net`}>
                  {pl.trail.length >= 2 && (
                    <polyline
                      points={pl.trail
                        .map((pt) => toXY(pt.u, Math.max(-6, Math.min(101.5, pt.v))).join(','))
                        .join(' ')}
                      fill="none"
                      stroke={col}
                      strokeWidth="1.6"
                      strokeDasharray="2 3"
                      opacity="0.45"
                    />
                  )}
                  <circle cx={px} cy={py} r="7.5" fill={col} fillOpacity="0.24" stroke={col} strokeWidth="1.4" />
                  <circle cx={px} cy={py} r="5.2" fill={col} stroke="#0f172a" strokeWidth="1.2" />
                  <text
                    x={px}
                    y={py + 2.4}
                    textAnchor="middle"
                    fill="#0f172a"
                    fontSize="6.5"
                    fontWeight="900"
                    fontFamily="system-ui, -apple-system, sans-serif"
                  >
                    {pl.label}
                  </text>
                </g>
              );
            })}

          {/* Camera vantage indicator along bottom edge (subtle, never collides with S1 marker) */}
          <g aria-label="Camera position">
            <text
              x={camBadgeX}
              y={vbH - 12}
              textAnchor="middle"
              fill="rgba(245, 245, 247, 0.45)"
              fontSize="7.5"
              fontWeight="700"
              letterSpacing="0.1em"
              fontFamily="-apple-system, system-ui, sans-serif"
            >
              ▲ {camCornerLabel}
            </text>
          </g>

          {/* Shot trajectory arrow for the active verified call */}
          {showShotArrow && ballTrailEnabled && activeBounce && startPt && bouncePt && (
            <g>
              <line
                x1={startPt[0]}
                y1={startPt[1]}
                x2={bouncePt[0]}
                y2={bouncePt[1]}
                stroke={isStop ? '#f87171' : '#fde047'}
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeDasharray="5 4"
                opacity="0.88"
              />
              <circle
                cx={startPt[0]}
                cy={startPt[1]}
                r="3.2"
                fill="none"
                stroke="#ffffff"
                strokeWidth="1.5"
              />
            </g>
          )}

          {/* Real-time on-device detected bounces (color-coded IN/OUT/FAULT/NET) */}
          {liveDetectedBounces.slice(-40).map((b, i, arr) => {
            const u = typeof b.u === 'number' ? b.u : b.x / 10;
            const v = typeof b.v === 'number' ? b.v : b.y / 10;
            const [bx, by] = toXY(u, v);
            const ageMs = Math.max(0, nowClock - b.ts);
            const isNewest = i === arr.length - 1 && ageMs < 4000;
            const opacity = Math.max(0.38, 1 - ageMs / (10 * 60 * 1000));
            const lbl = b.label || 'IN';
            const fill =
              lbl === 'NET'
                ? '#facc15'
                : lbl === 'FAULT'
                  ? '#f97316'
                  : lbl === 'OUT'
                    ? '#ef4444'
                    : '#4ade80';
            return (
              <g key={`td_live_${b.ts}_${i}`} opacity={opacity}>
                {isNewest && (
                  <circle
                    cx={bx}
                    cy={by}
                    r="10"
                    fill="none"
                    stroke={fill}
                    strokeWidth="1.8"
                    opacity="0.82"
                  />
                )}
                <circle
                  cx={bx}
                  cy={by}
                  r="4.8"
                  fill={fill}
                  stroke="#0f172a"
                  strokeWidth="1.3"
                />
                <title>
                  {[lbl, b.margin, b.speedMph ? `~${b.speedMph} mph` : ''].filter(Boolean).join(' • ')}
                </title>
              </g>
            );
          })}

          {/* Fallback React-state ball trail (when liveBallTrailRef isn't passed, e.g. Replay mode) */}
          {!liveBallTrailRef && ballTrailEnabled && liveBallTrail.length >= 2 && (
            <polyline
              points={liveBallTrail
                .map((p) => {
                  const u = typeof p.u === 'number' ? p.u : p.x / 10;
                  const v = typeof p.v === 'number' ? p.v : p.y / 10;
                  return toXY(u, v).join(',');
                })
                .join(' ')}
              fill="none"
              stroke="#eaff2a"
              strokeWidth="2.6"
              strokeLinecap="round"
              strokeLinejoin="round"
              opacity="0.9"
            />
          )}

          {/* Unified numbered IN / OUT / FAULT / NET bounce markers */}
          {bounces.map((b, idx) => {
            const [cx, cy] = toXY(b.x, b.y);
            const isSel = idx === selectedIdx;
            const fill =
              b.label === 'NET'
                ? '#facc15'
                : b.label === 'FAULT'
                  ? '#f97316'
                  : b.label === 'OUT'
                    ? '#ef4444'
                    : '#22c55e';
            const numColor = b.label === 'NET' || b.label === 'IN' ? '#0b1018' : '#ffffff';
            let dotOpacity = 1;
            if (!isSel && nowMs && b.capturedAtMs) {
              const ageRatio = Math.max(0, Math.min(1, (nowMs - b.capturedAtMs) / (10 * 60 * 1000)));
              dotOpacity = Number((1 - ageRatio * 0.42).toFixed(2));
            }
            const showPill =
              isSel || b.label === 'OUT' || b.label === 'FAULT' || b.label === 'NET';
            const pillW = Math.max(22, b.label.length * 6.2 + 8);
            const pillX = Math.max(12, Math.min(vbW - 12 - pillW, cx - pillW / 2));
            const pillY = cy < 34 ? cy + 11 : cy - 23;
            return (
              <g
                key={b.id}
                className="studio-bounce-dot"
                opacity={dotOpacity}
                onClick={() => {
                  onSelectIdx(idx);
                  onInspectBounce?.(b);
                }}
              >
                {isSel && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r="11.5"
                    fill={
                      b.label === 'OUT'
                        ? 'rgba(239,68,68,0.26)'
                        : b.label === 'FAULT'
                          ? 'rgba(249,115,22,0.24)'
                          : b.label === 'NET'
                            ? 'rgba(250,204,21,0.22)'
                            : 'rgba(34,197,94,0.22)'
                    }
                    stroke={b.label === 'IN' ? '#fde047' : fill}
                    strokeWidth="2.1"
                    opacity="0.96"
                  />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={isSel ? 7 : 5.8}
                  fill={fill}
                  stroke="#0f172a"
                  strokeWidth="1.4"
                />
                <text
                  x={cx}
                  y={cy + 2.6}
                  textAnchor="middle"
                  fill={numColor}
                  fontSize={isSel ? '7.8' : '6.8'}
                  fontWeight="900"
                  fontFamily="system-ui, -apple-system, sans-serif"
                  style={{ pointerEvents: 'none' }}
                >
                  {idx + 1}
                </text>
                {showPill && (
                  <g style={{ pointerEvents: 'none' }}>
                    <rect
                      x={pillX}
                      y={pillY}
                      width={pillW}
                      height="12.5"
                      rx="4"
                      fill={b.label === 'IN' ? 'rgba(20,83,45,0.92)' : 'rgba(15,23,42,0.92)'}
                      stroke={fill}
                      strokeWidth="1"
                    />
                    <text
                      x={pillX + pillW / 2}
                      y={pillY + 9}
                      textAnchor="middle"
                      fill={b.label === 'IN' ? '#86efac' : '#ffffff'}
                      fontSize="7.6"
                      fontWeight="900"
                      fontFamily="system-ui, -apple-system, sans-serif"
                    >
                      {b.label}
                    </text>
                  </g>
                )}
                <title>
                  {`#${idx + 1} ${b.label}${b.margin ? ` • ${b.margin}` : ''}${b.speedMph ? ` • ~${b.speedMph} mph` : ''}`}
                </title>
              </g>
            );
          })}
        </svg>
        {liveBallTrailRef && <canvas ref={trailCanvasRef} className="live-court-trail-canvas" />}
      </div>

      {showStepper ? (
        <div className="studio-bounce-stepper">
          <button
            type="button"
            className="studio-step-btn"
            disabled={bounces.length === 0}
            onClick={() =>
              onSelectIdx(bounces.length > 0 ? (selectedIdx - 1 + bounces.length) % bounces.length : 0)
            }
            aria-label="Previous bounce"
          >
            ‹
          </button>
          <button
            type="button"
            className="studio-step-label"
            disabled={!activeBounce}
            onClick={() => {
              if (activeBounce) onInspectBounce?.(activeBounce);
            }}
          >
            {activeBounce ? (
              <>
                <strong className={activeBounce.label === 'IN' ? 'is-in-txt' : 'is-stop-txt'}>
                  {activeBounce.label}
                </strong>{' '}
                #{selectedIdx + 1}/{bounces.length} • {formatMMSS(activeBounce.timestampSec)}
                {activeBounce.call ? ' (Inspect)' : ''}
              </>
            ) : (
              'Select a bounce'
            )}
          </button>
          <button
            type="button"
            className="studio-step-btn"
            disabled={bounces.length === 0}
            onClick={() =>
              onSelectIdx(bounces.length > 0 ? (selectedIdx + 1) % bounces.length : 0)
            }
            aria-label="Next bounce"
          >
            ›
          </button>
        </div>
      ) : (
        <div className="studio-companion-foot">
          {activeBounce ? (
            <span>
              <strong className={isStop ? 'is-stop-txt' : 'is-in-txt'}>{activeBounce.label}</strong>
              {' • '}
              {activeBounce.shotType}
              {activeBounce.speedMph ? ` • ~${activeBounce.speedMph} mph` : ''}
              {activeBounce.margin ? ` • ${activeBounce.margin}` : ''}
            </span>
          ) : (
            <span className="muted">2D court aligned to camera — live bounces &amp; trail update here</span>
          )}
        </div>
      )}
    </div>
  );
}

/**
 * 4-Track Audio & Umpire Event Timeline (`Sounds` tab) matching the reference UI:
 * Racket | Bounce | Fault / Out | Loud Call
 */
function SoundsEventTracks({
  durationSec,
  currentSec,
  bounces,
  onSelectEvent,
}: {
  durationSec: number;
  currentSec: number;
  bounces: BouncePoint[];
  onSelectEvent: (b: BouncePoint) => void;
}) {
  const span = Math.max(10, durationSec, ...bounces.map((b) => b.timestampSec + 1));
  const playheadPct = Math.max(0, Math.min(100, (currentSec / span) * 100));

  // Derive realistic per-track markers grounded in detected shots & calls
  const racketEvents = bounces.map((b) => ({
    ...b,
    ts: Math.max(0.2, b.timestampSec - 0.55),
  }));
  const faultOutEvents = bounces.filter((b) => b.label === 'OUT' || b.label === 'FAULT');

  const rows: Array<{
    name: string;
    color: string;
    items: Array<{ id: string; ts: number; bounce: BouncePoint; wide?: boolean }>;
  }> = [
    {
      name: 'Racket',
      color: '#60a5fa',
      items: racketEvents.map((e) => ({ id: `r_${e.id}`, ts: e.ts, bounce: e })),
    },
    {
      name: 'Bounce',
      color: '#34d399',
      items: bounces.map((b) => ({ id: `b_${b.id}`, ts: b.timestampSec, bounce: b })),
    },
    {
      name: 'Fault / Out',
      color: '#ef4444',
      items: faultOutEvents.map((b) => ({ id: `f_${b.id}`, ts: b.timestampSec, bounce: b })),
    },
    {
      name: 'Loud Call',
      color: '#f59e0b',
      items: faultOutEvents.map((b) => ({
        id: `c_${b.id}`,
        ts: Math.min(span, b.timestampSec + 0.3),
        bounce: b,
        wide: true,
      })),
    },
  ];

  return (
    <div className="studio-companion-box is-sounds">
      <div className="studio-sounds-grid">
        {rows.map((row) => (
          <div key={row.name} className="studio-sound-row">
            <span className="studio-sound-lbl">{row.name}</span>
            <div className="studio-sound-track">
              <div className="studio-sound-axis" />
              <div className="studio-sound-playhead" style={{ left: `${playheadPct}%` }} />
              {row.items.map((item) => {
                const leftPct = Math.max(2, Math.min(97, (item.ts / span) * 100));
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`studio-sound-tick ${item.wide ? 'is-wide' : ''}`}
                    style={{ left: `${leftPct}%`, backgroundColor: row.color }}
                    title={`${row.name} at ${formatMMSS(item.ts)} — click to hear & inspect`}
                    onClick={() => {
                      unlockUmpireAudio();
                      if (
                        item.bounce.label === 'FAULT' ||
                        item.bounce.label === 'OUT' ||
                        item.bounce.label === 'NET'
                      ) {
                        announceUmpireCall({
                          label: item.bounce.label,
                          lineName: item.bounce.lineName,
                          margin: item.bounce.margin,
                          enabled: true,
                          includeStopPlayRepeat: false,
                        });
                      }
                      onSelectEvent(item.bounce);
                    }}
                  />
                );
              })}
            </div>
          </div>
        ))}
      </div>
      <div className="studio-companion-foot">
        <span className="muted">
          {bounces.length > 0
            ? 'Select a tick to hear the callout and jump straight to that moment.'
            : 'Audio & line-call event ticks stream here live during play.'}
        </span>
      </div>
    </div>
  );
}

function formatTimeSecTenths(sec: number): string {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${String(m).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`;
}

function RallyTimeSeries({
  events,
  compact = false,
  onSeekTo,
  onClear,
}: {
  events: RallyTimelineEvent[];
  compact?: boolean;
  onSeekTo?: (sec: number) => void;
  onClear?: () => void;
}) {
  const [copied, setCopied] = useState(false);
  const newestFirst = useMemo(() => [...events].reverse(), [events]);

  const handleCopy = async () => {
    const lines = events
      .map(
        (ev) =>
          `${formatTimeSecTenths(ev.timestampSec)}  [${ev.badge}]  Pt #${ev.pointNumber}  ${ev.detail}`
      )
      .join('\n');
    try {
      await navigator.clipboard.writeText(lines);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <div className={`studio-ts-panel ${compact ? 'is-compact' : 'is-full'}`}>
      <div className="studio-ts-head">
        <span className="studio-ts-title">
          Match Commentary ({events.length})
        </span>
        <div className="studio-ts-actions">
          {events.length > 0 && (
            <button
              type="button"
              className="studio-orient-btn"
              onClick={() => void handleCopy()}
              title="Copy timestamped event log"
            >
              {copied ? 'Copied!' : 'Copy Log'}
            </button>
          )}
          {onClear && events.length > 0 && (
            <button
              type="button"
              className="studio-orient-btn"
              onClick={onClear}
              title="Clear event timeline"
            >
              Clear
            </button>
          )}
        </div>
      </div>
      <div className="studio-ts-list">
        {newestFirst.length === 0 ? (
          <div className="studio-ts-empty">
            Play-by-play commentary appears here as each serve, rally, fault, out, net, or winner happens.
          </div>
        ) : (
          newestFirst.map((ev) => (
            <button
              key={ev.id}
              type="button"
              className={`studio-ts-row is-${ev.kind} ${onSeekTo ? 'is-clickable' : ''}`}
              onClick={() => {
                if (onSeekTo) onSeekTo(Math.max(0, ev.timestampSec - 0.5));
              }}
              title={onSeekTo ? `Jump to ${formatTimeSecTenths(ev.timestampSec)}` : ev.detail}
            >
              <span className="studio-ts-time">{formatTimeSecTenths(ev.timestampSec)}</span>
              <span className={`studio-ts-badge is-${ev.kind}`}>{ev.badge}</span>
              <span className="studio-ts-pt">P{ev.pointNumber}</span>
              <span className="studio-ts-detail">{ev.detail}</span>
            </button>
          ))
        )}
      </div>
    </div>
  );
}

export default function TennisVideoStudio({
  mode,
  active,
  elapsedSec,
  durationSec,
  playing,
  playbackRate = 1,
  onChangePlaybackRate,
  onTogglePlayPause,
  onSeekTo,
  voiceEnabled,
  onToggleVoice,
  showBoxes,
  onToggleBoxes,
  ballTrailEnabled,
  onToggleBallTrail,
  waveformBars,
  lineCalls,
  placements,
  highlights = [],
  lowlights = [],
  sampledFrames,
  onInspectCall,
  onInspectFrame,
  videoSlot,
  footerNote,
  pipMode = false,
  defaultTab = 'ball_path',
  bounceWindowMinutes,
  nowMs,
  videoPreviewMode = 'full',
  onChangeVideoPreviewMode,
  previewLabel,
  fullScreenLive = false,
  splitWatchLive = false,
  liveHudLeft,
  liveHudRight,
  liveHudBottomLeft,
  livePlaybackBar,
  liveAlertBanner,
  liveBallTrail = [],
  liveBallTrailRef,
  liveDetectedBounces = [],
  rallyStartMs = 0,
  timelineEvents = [],
  onClearTimeline,
  onClearCourtMap,
  courtCalibration = null,
  courtMode = 'doubles',
  matchTurnState = null,
  distanceMetrics = null,
  onToggleServerSide,
}: TennisVideoStudioProps) {
  const [tab, setTab] = useState<StudioTab>(defaultTab);
  const [mapScope, setMapScope] = useState<'rally' | 'all'>('rally');
  const [manualOrientation, setManualOrientation] = useState<CourtOrientation2D | null>(null);
  const [selectedBounceIdx, setSelectedBounceIdx] = useState<number>(0);
  const [framesOpen, setFramesOpen] = useState<boolean>(false);
  const [sampleFps, setSampleFps] = useState<1 | 2 | 4>(2);
  const [floatingLogOpen, setFloatingLogOpen] = useState<boolean>(false);
  const [floatPos, setFloatPos] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const dragStartRef = useRef<{ px: number; py: number; ox: number; oy: number } | null>(null);
  const waveRef = useRef<HTMLDivElement | null>(null);

  const onFloatPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest('button')) return;
    dragStartRef.current = { px: e.clientX, py: e.clientY, ox: floatPos.x, oy: floatPos.y };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onFloatPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = dragStartRef.current;
    if (!d) return;
    const nx = Math.max(-24, Math.min(600, d.ox + (e.clientX - d.px)));
    const ny = Math.max(-520, Math.min(60, d.oy + (e.clientY - d.py)));
    setFloatPos({ x: nx, y: ny });
  };
  const onFloatPointerUp = () => {
    dragStartRef.current = null;
  };

  const inferredCam = useMemo(() => inferCameraOrientation2D(courtCalibration), [courtCalibration]);
  const activeOrientation: CourtOrientation2D = manualOrientation ?? inferredCam.orientation;

  const windowCutoffMs =
    bounceWindowMinutes && nowMs ? nowMs - bounceWindowMinutes * 60 * 1000 : 0;
  const effectiveCutoffMs =
    mode === 'live' && mapScope === 'rally' && rallyStartMs > 0
      ? Math.max(windowCutoffMs, rallyStartMs)
      : windowCutoffMs;

  // Merge lineCalls & placements into a clean ordered list of bounces (scoped to active rally or last N minutes)
  const bounces = useMemo<BouncePoint[]>(() => {
    const out: BouncePoint[] = [];
    const cutoffMs = effectiveCutoffMs;
    const chronologicalCalls = [...lineCalls].reverse();
    chronologicalCalls.forEach((c, idx) => {
      if (cutoffMs > 0 && c.captured_at_ms && c.captured_at_ms < cutoffMs) {
        return;
      }
      const lbl = getCallLabel(c);
      if (lbl !== 'IN' && lbl !== 'OUT' && lbl !== 'FAULT' && lbl !== 'NET') return;
      let x = 50;
      let y = 20;
      if (Array.isArray(c.court_xy) && c.court_xy.length === 2) {
        x = c.court_xy[0];
        y = c.court_xy[1];
      } else {
        const jitter = ((idx * 19) % 44) - 22;
        const line = (c.line_name || '').toLowerCase();
        const isNear = (c.court_side || '').toLowerCase() === 'near';
        if (lbl === 'NET' || line === 'net') {
          x = Math.max(20, Math.min(80, 50 + jitter));
          y = 50;
        } else if (lbl === 'FAULT' || line.includes('service')) {
          x = Math.max(16, Math.min(84, 50 + jitter));
          y = isNear ? (lbl === 'IN' ? 71 : 79) : lbl === 'IN' ? 29 : 21;
        } else if (line.includes('sideline')) {
          x = lbl === 'IN' ? (idx % 2 === 0 ? 17 : 83) : idx % 2 === 0 ? 5 : 95;
          y = isNear
            ? Math.max(58, Math.min(92, 64 + ((idx * 17) % 28)))
            : Math.max(8, Math.min(42, 12 + ((idx * 17) % 28)));
        } else {
          x = Math.max(16, Math.min(84, 50 + jitter));
          y = isNear ? (lbl === 'IN' ? 88 : 104) : lbl === 'IN' ? 12 : -4;
        }
      }
      out.push({
        id: `lc_${idx}_${c.captured_at_ms || idx}`,
        x,
        y,
        label: lbl,
        timestampSec: typeof c.timestamp_sec === 'number' ? c.timestamp_sec : idx * 2.5,
        shotType: c.shot_type && c.shot_type !== 'unknown' ? c.shot_type : lbl === 'FAULT' ? 'serve' : 'groundstroke',
        speedMph: c.est_speed_mph || 0,
        lineName: c.line_name || 'baseline',
        margin: c.margin || '',
        confidence: c.confidence || 0,
        capturedAtMs: c.captured_at_ms,
        call: c,
      });
    });

    if (out.length === 0 && placements.length > 0 && !cutoffMs) {
      placements.forEach((p, idx) => {
        const oc = (p.outcome || 'in').toLowerCase();
        const isOut = oc === 'out' || oc === 'error';
        const isServe = (p.shot_type || '').toLowerCase() === 'serve';
        out.push({
          id: `pl_${idx}`,
          x: p.x,
          y: p.y,
          label: isOut ? (isServe ? 'FAULT' : 'OUT') : 'IN',
          timestampSec: idx * 3,
          shotType: p.shot_type || 'forehand',
          speedMph: p.speed_mph || 0,
          lineName: isServe ? 'service_line' : 'baseline',
          margin: '',
          confidence: 0.85,
        });
      });
    }
    return out;
  }, [lineCalls, placements, effectiveCutoffMs]);

  // Deduplicate live on-device bounces against verified Qwen4 calls (within 1.4s & 12 court units)
  const uniqueLiveBounces = useMemo<LiveBallSample[]>(() => {
    const cutoffMs = effectiveCutoffMs;
    return liveDetectedBounces.filter((lb) => {
      if (cutoffMs > 0 && lb.ts < cutoffMs) return false;
      const lu = typeof lb.u === 'number' ? lb.u : lb.x / 10;
      const lv = typeof lb.v === 'number' ? lb.v : lb.y / 10;
      return !bounces.some((vb) => {
        const dtMs = vb.capturedAtMs ? Math.abs(vb.capturedAtMs - lb.ts) : Infinity;
        const dtSec =
          typeof lb.timestampSec === 'number' ? Math.abs(vb.timestampSec - lb.timestampSec) : Infinity;
        const closeTime = dtMs <= 1400 || dtSec <= 1.4;
        const closeSpace = Math.hypot(vb.x - lu, vb.y - lv) < 12;
        return closeTime && closeSpace;
      });
    });
  }, [liveDetectedBounces, bounces, effectiveCutoffMs]);

  const mergedBounces = useMemo<BouncePoint[]>(() => {
    const liveAsPoints: BouncePoint[] = uniqueLiveBounces.map((lb, idx) => {
      const lu = typeof lb.u === 'number' ? lb.u : lb.x / 10;
      const lv = typeof lb.v === 'number' ? lb.v : lb.y / 10;
      const lbl = lb.label || 'IN';
      return {
        id: `live_${lb.ts}_${idx}`,
        x: lu,
        y: lv,
        label: lbl,
        timestampSec: typeof lb.timestampSec === 'number' ? lb.timestampSec : idx * 2,
        shotType: lbl === 'FAULT' && lv !== 50 ? 'serve' : lbl === 'NET' ? 'serve' : 'groundstroke',
        speedMph: lb.speedMph || 0,
        lineName: lbl === 'NET' || lv === 50 ? 'net' : 'baseline',
        margin: lb.margin || '',
        confidence: 0.86,
        capturedAtMs: lb.ts,
      };
    });
    const combined = [...bounces, ...liveAsPoints].sort((a, b) => {
      const ta = a.capturedAtMs || a.timestampSec * 1000;
      const tb = b.capturedAtMs || b.timestampSec * 1000;
      return ta - tb;
    });
    return mode === 'live' ? combined.slice(-40) : combined;
  }, [bounces, uniqueLiveBounces, mode]);

  const totalBounceCount = mergedBounces.length;

  useEffect(() => {
    if (mergedBounces.length > 0) {
      setSelectedBounceIdx(mergedBounces.length - 1);
    } else {
      setSelectedBounceIdx(0);
    }
  }, [mergedBounces.length]);

  // Dynamic "Jump to" quick links (Serve, Fault, Out, Highlights, Final shot)
  const jumpEvents = useMemo<StudioJumpEvent[]>(() => {
    const events: StudioJumpEvent[] = [];
    const latestFault = lineCalls.find((c) => getCallLabel(c) === 'FAULT');
    const latestOut = lineCalls.find((c) => getCallLabel(c) === 'OUT');
    const firstServe = [...lineCalls].reverse().find((c) => (c.shot_type || '').toLowerCase() === 'serve');

    if (firstServe) {
      events.push({
        id: 'jump_serve',
        label: 'Serve',
        timestampSec: firstServe.timestamp_sec || 0,
        kind: 'serve',
        call: firstServe,
      });
    }
    if (latestFault) {
      events.push({
        id: 'jump_fault',
        label: 'Latest Fault',
        timestampSec: latestFault.timestamp_sec || 0,
        kind: 'fault',
        call: latestFault,
      });
    }
    if (latestOut) {
      events.push({
        id: 'jump_out',
        label: 'Latest Out',
        timestampSec: latestOut.timestamp_sec || 0,
        kind: 'out',
        call: latestOut,
      });
    }
    highlights.slice(0, 2).forEach((h, i) => {
      events.push({
        id: `jump_hi_${i}`,
        label: h.title ? h.title.slice(0, 22) : `Highlight ${i + 1}`,
        timestampSec: Number(h.timestamp_sec || 0),
        kind: 'highlight',
      });
    });
    if (events.length < 3 && lowlights.length > 0) {
      events.push({
        id: 'jump_lo_0',
        label: lowlights[0].title ? lowlights[0].title.slice(0, 22) : 'Key Fix',
        timestampSec: Number(lowlights[0].timestamp_sec || 0),
        kind: 'lowlight',
      });
    }
    if (bounces.length > 1) {
      const last = bounces[bounces.length - 1];
      events.push({
        id: 'jump_final',
        label: 'Final shot',
        timestampSec: last.timestampSec,
        kind: 'rally',
        call: last.call,
      });
    }
    return events.slice(0, 5);
  }, [lineCalls, highlights, lowlights, bounces]);

  // Filter sampled frames according to the selected 1 fps / 2 fps / 4 fps density pill
  const visibleSampledFrames = useMemo(() => {
    if (sampledFrames.length === 0) return [];
    const targetCount = sampleFps === 1 ? 3 : sampleFps === 2 ? 4 : 8;
    if (sampledFrames.length <= targetCount) return sampledFrames;
    const step = (sampledFrames.length - 1) / Math.max(1, targetCount - 1);
    const picked: StudioSampledFrame[] = [];
    for (let i = 0; i < targetCount; i += 1) {
      picked.push(sampledFrames[Math.round(i * step)]);
    }
    return picked;
  }, [sampledFrames, sampleFps]);

  const headline =
    tab === 'ball_path'
      ? 'What path did the ball take between shots?'
      : tab === 'bounces'
        ? 'Where did each shot land — IN, OUT, or FAULT?'
        : 'What happened on court — hits, bounces & loud calls?';

  const totalDur = Math.max(1, durationSec || elapsedSec || 1);
  const progressRatio = mode === 'live' ? 1 : Math.max(0, Math.min(1, elapsedSec / totalDur));
  const bars = waveformBars.length > 0 ? waveformBars : Array.from({ length: 64 }, (_, i) => 16 + ((i * 23) % 34));

  const cycleRate = () => {
    if (!onChangePlaybackRate) return;
    const order: Array<0.25 | 0.5 | 1 | 1.5> = [0.25, 0.5, 1, 1.5];
    const next = order[(order.indexOf(playbackRate) + 1) % order.length];
    onChangePlaybackRate(next);
  };

  const handleWaveClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!onSeekTo || !waveRef.current || totalDur <= 0) return;
    const rect = waveRef.current.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    onSeekTo(frac * totalDur);
  };

  return (
    <section
      className={`studio-card ${pipMode ? 'is-pip-mode' : ''} ${
        fullScreenLive && !pipMode ? 'is-fullscreen-live' : ''
      } ${fullScreenLive && splitWatchLive && !pipMode ? 'is-split-watch' : ''}`}
      aria-label="Tennis Video Understanding Studio"
    >
      {!pipMode && fullScreenLive && (
        <div className="live-fs-topbar">
          <div className="live-fs-hud-left">{liveHudLeft}</div>
          <div className="live-fs-center-group">
            <div className="live-fs-view-seg" role="tablist" aria-label="2D Court view">
              <button
                type="button"
                role="tab"
                aria-selected={tab === 'ball_path'}
                className={`live-fs-seg-btn ${tab === 'ball_path' ? 'is-active' : ''}`}
                onClick={() => setTab('ball_path')}
              >
                <IconTarget size={13} />
                <span>Court</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={tab === 'bounces'}
                className={`live-fs-seg-btn ${tab === 'bounces' ? 'is-active' : ''}`}
                onClick={() => setTab('bounces')}
              >
                <IconActivity size={13} />
                <span>Bounces{totalBounceCount > 0 ? ` (${totalBounceCount})` : ''}</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={tab === 'timeline'}
                className={`live-fs-seg-btn ${tab === 'timeline' ? 'is-active' : ''}`}
                onClick={() => setTab('timeline')}
              >
                <IconClock size={13} />
                <span>Timeline</span>
              </button>
            </div>
            <button
              type="button"
              className={`live-hud-icon-btn ${floatingLogOpen ? 'is-active' : ''}`}
              onClick={() => setFloatingLogOpen((v) => !v)}
              aria-label="Toggle floating commentary window"
              title="Toggle floating commentary window"
            >
              <IconMessage size={15} />
              {timelineEvents.length > 0 && (
                <span className="live-icon-badge">{timelineEvents.length}</span>
              )}
            </button>
          </div>
          <div className="live-fs-hud-right">{liveHudRight}</div>
        </div>
      )}

      {!pipMode && fullScreenLive && liveAlertBanner}

      {!pipMode && !fullScreenLive && (
        <>
          {/* Top Bar: Segmented Mode Tabs + Play/Pause or Live Status */}
          <div className="studio-header">
            <div className="studio-tabs" role="tablist" aria-label="Analysis views">
              <button
                type="button"
                role="tab"
                aria-selected={tab === 'ball_path'}
                className={`studio-tab ${tab === 'ball_path' ? 'is-active' : ''}`}
                onClick={() => setTab('ball_path')}
              >
                Ball path
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={tab === 'bounces'}
                className={`studio-tab ${tab === 'bounces' ? 'is-active' : ''}`}
                onClick={() => setTab('bounces')}
              >
                Bounces{totalBounceCount > 0 ? ` (${totalBounceCount})` : ''}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={tab === 'sounds'}
                className={`studio-tab ${tab === 'sounds' ? 'is-active' : ''}`}
                onClick={() => setTab('sounds')}
              >
                Sounds
              </button>
            </div>

            <div className="studio-header-right">
              <button
                type="button"
                className={`studio-preview-toggle ${floatingLogOpen ? 'is-on' : ''}`}
                onClick={() => setFloatingLogOpen((v) => !v)}
                title="Toggle floating commentary window"
              >
                <IconMessage size={14} /> Commentary{timelineEvents.length > 0 ? ` (${timelineEvents.length})` : ''}
              </button>
              {onChangeVideoPreviewMode && active && (
                <button
                  type="button"
                  className={`studio-preview-toggle ${videoPreviewMode !== 'hidden' ? 'is-on' : ''}`}
                  onClick={() => {
                    const next: VideoPreviewMode =
                      videoPreviewMode === 'thumbnail'
                        ? 'full'
                        : videoPreviewMode === 'full'
                          ? 'hidden'
                          : 'thumbnail';
                    onChangeVideoPreviewMode(next);
                  }}
                >
                  {videoPreviewMode === 'thumbnail'
                    ? 'Expand Cam'
                    : videoPreviewMode === 'full'
                      ? 'Hide Cam'
                      : previewLabel || 'Mini Cam'}
                </button>
              )}
              {mode === 'replay' && onTogglePlayPause ? (
                <button type="button" className="studio-play-btn" onClick={onTogglePlayPause}>
                  {playing ? <><IconPause size={13} /> Pause</> : <><IconPlay size={13} /> Play</>}
                </button>
              ) : (
                <span className={`studio-live-status ${active ? 'is-live' : ''}`}>
                  {active ? (
                    <>
                      <span className="rec-dot-pulse is-inline" /> Live
                    </>
                  ) : (
                    'Ready'
                  )}
                </span>
              )}
            </div>
          </div>

          {/* Dynamic Prompt Headline matching the reference design */}
          <h2 className="studio-question">{headline}</h2>
        </>
      )}

      {/* Split Stage: Video (Floating PiP Thumbnail in Full-Screen Live, or Side-by-Side in Split Watch / Replay) + Court Ball Path */}
      <div
        className={`studio-split ${pipMode ? 'is-pip-only' : ''} ${
          fullScreenLive && !pipMode
            ? splitWatchLive
              ? 'is-split-watch-stage'
              : 'is-fs-stage'
            : ''
        } ${!pipMode && !fullScreenLive && videoPreviewMode === 'hidden' ? 'is-video-hidden' : ''} ${
          !pipMode && !fullScreenLive && videoPreviewMode === 'thumbnail' ? 'is-video-thumb' : ''
        }`}
      >
        <div
          className={`studio-video-col ${
            fullScreenLive && !pipMode
              ? splitWatchLive
                ? 'is-split-watch-video'
                : videoPreviewMode === 'full'
                  ? 'is-live-pip is-expanded-aim'
                  : videoPreviewMode === 'hidden'
                    ? 'is-visually-hidden'
                    : 'is-live-pip'
              : !pipMode && videoPreviewMode === 'hidden'
                ? 'is-visually-hidden'
                : !pipMode && videoPreviewMode === 'thumbnail'
                  ? 'is-thumb-col'
                  : ''
          }`}
        >
          {videoSlot}
          {!pipMode && fullScreenLive && !splitWatchLive && active && onChangeVideoPreviewMode && (
            <button
              type="button"
              className="live-pip-toggle-btn"
              onClick={() =>
                onChangeVideoPreviewMode(videoPreviewMode === 'full' ? 'thumbnail' : 'full')
              }
              title={videoPreviewMode === 'full' ? 'Shrink to thumbnail' : 'Expand camera preview'}
            >
              {videoPreviewMode === 'full' ? 'Minimize' : 'Expand'}
            </button>
          )}
          {!pipMode && !fullScreenLive && videoPreviewMode === 'thumbnail' && active && onChangeVideoPreviewMode && (
            <div className="studio-thumb-caption">
              <span>Camera framing preview — aim at white lines</span>
              <div className="studio-thumb-btns">
                <button
                  type="button"
                  className="tennis-mini-ctrl"
                  onClick={() => onChangeVideoPreviewMode('full')}
                >
                  Bigger
                </button>
                <button
                  type="button"
                  className="tennis-mini-ctrl"
                  onClick={() => onChangeVideoPreviewMode('hidden')}
                >
                  Hide
                </button>
              </div>
            </div>
          )}
        </div>

        {!pipMode && (
          <div className={`studio-companion-col ${fullScreenLive ? 'is-fs-court' : ''}`}>
            {(tab === 'ball_path' || tab === 'bounces') && (
              <CourtMap2D
                bounces={mergedBounces}
                selectedIdx={selectedBounceIdx}
                orientation={activeOrientation}
                camOffsetNorm={manualOrientation === null ? inferredCam.camOffsetNorm : 0.5}
                camCornerLabel={
                  manualOrientation === null
                    ? inferredCam.camCornerLabel
                    : ORIENTATION_LABELS[activeOrientation].toUpperCase()
                }
                isAutoOriented={manualOrientation === null}
                courtMode={courtMode}
                ballTrailEnabled={ballTrailEnabled}
                showShotArrow={false}
                showStepper={tab === 'bounces'}
                windowLabel={
                  mode === 'live' && mapScope === 'rally'
                    ? `Pt #${matchTurnState?.pointNumber || 1} • This Rally (${totalBounceCount})`
                    : bounceWindowMinutes
                      ? `Last ${bounceWindowMinutes} min • ${totalBounceCount} bounce${totalBounceCount === 1 ? '' : 's'}`
                      : `${totalBounceCount} bounce${totalBounceCount === 1 ? '' : 's'}`
                }
                liveBallTrail={liveBallTrail}
                liveBallTrailRef={liveBallTrailRef}
                liveDetectedBounces={[]}
                nowMs={nowMs}
                matchTurnState={matchTurnState}
                distanceMetrics={distanceMetrics}
                onToggleServerSide={onToggleServerSide}
                onCycleOrientation={() =>
                  setManualOrientation(((activeOrientation + 1) % 4) as CourtOrientation2D)
                }
                onResetAutoOrientation={() => setManualOrientation(null)}
                mapScope={mode === 'live' ? mapScope : undefined}
                onToggleMapScope={
                  mode === 'live'
                    ? () => setMapScope((prev) => (prev === 'rally' ? 'all' : 'rally'))
                    : undefined
                }
                onClearMap={mode === 'live' ? onClearCourtMap : undefined}
                onSelectIdx={(idx) => {
                  setSelectedBounceIdx(idx);
                  const b = mergedBounces[idx];
                  if (b && onSeekTo) {
                    onSeekTo(Math.max(0, b.timestampSec - 0.8));
                  }
                }}
                onInspectBounce={(b) => {
                  if (onSeekTo && mode === 'live') {
                    onSeekTo(Math.max(0, b.timestampSec - 0.8));
                  } else if (b.call && onInspectCall) {
                    onInspectCall(b.call);
                  } else if (onSeekTo) {
                    onSeekTo(Math.max(0, b.timestampSec - 0.8));
                  }
                }}
              />
            )}

            {tab === 'timeline' && (
              <RallyTimeSeries
                events={timelineEvents}
                onSeekTo={onSeekTo}
                onClear={onClearTimeline}
              />
            )}

            {tab === 'sounds' && (
              <SoundsEventTracks
                durationSec={totalDur}
                currentSec={elapsedSec}
                bounces={bounces}
                onSelectEvent={(b) => {
                  const idx = bounces.findIndex((item) => item.id === b.id);
                  if (idx >= 0) setSelectedBounceIdx(idx);
                  if (b.call && onInspectCall && isFaultOrOut(b.call)) {
                    onInspectCall(b.call);
                  } else if (onSeekTo && mode === 'replay') {
                    onSeekTo(Math.max(0, b.timestampSec - 1.0));
                  }
                }}
              />
            )}
          </div>
        )}
      </div>

      {!pipMode && fullScreenLive && livePlaybackBar && (
        <div className="live-playback-bar">{livePlaybackBar}</div>
      )}

      {!pipMode && fullScreenLive && !livePlaybackBar && liveHudBottomLeft && (
        <div className="live-fs-bottom-left">{liveHudBottomLeft}</div>
      )}

      {!pipMode && !fullScreenLive && (
        <>

      {/* Interactive Audio / Activity Waveform Scrubber Bar */}
      <div className="studio-timeline-row">
        <span className="studio-time-num">{formatMMSS(elapsedSec)}</span>

        <div
          ref={waveRef}
          className={`studio-waveform ${onSeekTo ? 'is-seekable' : ''}`}
          onClick={handleWaveClick}
          role={onSeekTo ? 'slider' : undefined}
          aria-label="Timeline waveform"
          aria-valuenow={Math.round(elapsedSec)}
          aria-valuemax={Math.round(totalDur)}
        >
          {bars.map((amp, i) => {
            const barFrac = i / Math.max(1, bars.length - 1);
            const passed = barFrac <= progressRatio;
            const hPct = Math.max(12, Math.min(100, amp));
            return (
              <span
                key={i}
                className={`studio-wave-bar ${passed ? 'is-passed' : ''}`}
                style={{ height: `${hPct}%` }}
              />
            );
          })}
          {/* Playhead thumb */}
          <span
            className="studio-wave-playhead"
            style={{ left: `${Math.max(0, Math.min(100, progressRatio * 100))}%` }}
          />
          {/* Clickable commentary pins right along the waveform */}
          {timelineEvents.map((ev) => {
            const pct = Math.max(1.5, Math.min(98.5, (ev.timestampSec / totalDur) * 100));
            return (
              <button
                key={ev.id}
                type="button"
                className={`studio-wave-pin is-${ev.kind}`}
                style={{ left: `${pct}%` }}
                title={`${formatTimeSecTenths(ev.timestampSec)} · [${ev.badge}] P${ev.pointNumber} ${ev.detail}`}
                onClick={(e) => {
                  e.stopPropagation();
                  if (onSeekTo) onSeekTo(Math.max(0, ev.timestampSec - 0.5));
                }}
              />
            );
          })}
          {/* Red fault/out markers right along the waveform */}
          {bounces
            .filter((b) => b.label === 'FAULT' || b.label === 'OUT')
            .map((b) => {
              const pct = Math.max(2, Math.min(98, (b.timestampSec / totalDur) * 100));
              return (
                <span
                  key={b.id}
                  className={`studio-wave-marker ${b.label === 'FAULT' ? 'is-fault' : ''}`}
                  style={{ left: `${pct}%` }}
                  title={`${b.label} at ${formatMMSS(b.timestampSec)}`}
                />
              );
            })}
        </div>

        <span className="studio-time-num">{mode === 'live' && active ? 'LIVE' : formatMMSS(totalDur)}</span>

        <div className="studio-timeline-icons">
          {onChangePlaybackRate && (
            <button
              type="button"
              className="studio-tiny-btn"
              title="Change playback speed"
              onClick={cycleRate}
            >
              {playbackRate}×
            </button>
          )}
          <button
            type="button"
            className={`studio-tiny-btn ${showBoxes ? 'is-on' : ''}`}
            title="Toggle live bounding-box callouts on video"
            onClick={onToggleBoxes}
          >
            CC
          </button>
          <button
            type="button"
            className={`studio-tiny-btn ${voiceEnabled ? 'is-on' : ''}`}
            title={voiceEnabled ? 'Loud FAULT/OUT audio alerts ON' : 'Loud audio alerts muted'}
            onClick={() => {
              unlockUmpireAudio();
              onToggleVoice();
            }}
          >
            {voiceEnabled ? <IconVolumeOn size={14} /> : <IconVolumeOff size={14} />}
          </button>
        </div>
      </div>

      {/* Jump-to Links + Ball Trail Switch */}
      <div className="studio-meta-row">
        <div className="studio-jump-group">
          <span className="studio-jump-lbl">Jump to</span>
          {jumpEvents.length > 0 ? (
            jumpEvents.map((ev) => (
              <button
                key={ev.id}
                type="button"
                className={`studio-jump-link ${
                  ev.kind === 'fault' ? 'is-fault' : ev.kind === 'out' ? 'is-out' : ''
                }`}
                onClick={() => {
                  if (ev.call && onInspectCall && (ev.kind === 'fault' || ev.kind === 'out')) {
                    onInspectCall(ev.call);
                  } else if (onSeekTo) {
                    onSeekTo(ev.timestampSec);
                  }
                }}
              >
                {ev.label}
              </button>
            ))
          ) : (
            <span className="studio-jump-empty">Serve, faults &amp; highlights appear here as play starts</span>
          )}
        </div>

        <label className="studio-trail-toggle">
          <span>Ball trail</span>
          <button
            type="button"
            role="switch"
            aria-checked={ballTrailEnabled}
            className={`studio-switch ${ballTrailEnabled ? 'is-on' : ''}`}
            onClick={onToggleBallTrail}
          >
            <span className="studio-switch-knob" />
          </button>
        </label>
      </div>

      {/* Collapsible "Inspect sampled frames" Drawer (1 fps | 2 fps | 4 fps) */}
      <div className="studio-frames-drawer">
        <button
          type="button"
          className="studio-frames-toggle"
          aria-expanded={framesOpen}
          onClick={() => setFramesOpen((v) => !v)}
        >
          <span>Inspect sampled frames</span>
          <span className="studio-chevron">{framesOpen ? '⌃' : '⌄'}</span>
        </button>

        {framesOpen && (
          <div className="studio-frames-body">
            <p className="studio-frames-desc">
              DGX Spark inspects dense bounce frames around every hit and isolates the exact fault
              or out key frame against the painted white court lines.
            </p>
            <div className="studio-fps-bar">
              <div className="studio-fps-pills" role="radiogroup" aria-label="Sampled frame rate">
                {([1, 2, 4] as const).map((fps) => (
                  <button
                    key={fps}
                    type="button"
                    role="radio"
                    aria-checked={sampleFps === fps}
                    className={`studio-fps-pill ${sampleFps === fps ? 'is-active' : ''}`}
                    onClick={() => setSampleFps(fps)}
                  >
                    {fps} fps
                  </button>
                ))}
              </div>
              <span className="studio-fps-meta">
                {visibleSampledFrames.length > 0
                  ? `${formatMMSS(visibleSampledFrames[0].timestamp_sec)}–${formatMMSS(
                      visibleSampledFrames[visibleSampledFrames.length - 1].timestamp_sec
                    )} • ${visibleSampledFrames.length} frames`
                  : 'Start camera or stream to sample frames'}
              </span>
            </div>

            {visibleSampledFrames.length > 0 ? (
              <div className="studio-frames-strip">
                {visibleSampledFrames.map((fr, idx) => (
                  <button
                    key={`${fr.label}-${idx}`}
                    type="button"
                    className={`studio-frame-tile ${fr.is_bounce ? 'is-bounce' : ''}`}
                    onClick={() => onInspectFrame?.(fr)}
                  >
                    <img src={fr.data_url} alt={fr.label} />
                    <span className="studio-frame-cap">
                      {fr.verdict && fr.verdict !== 'UNCLEAR' ? `${fr.verdict} • ` : ''}
                      {fr.label}
                    </span>
                  </button>
                ))}
              </div>
            ) : (
              <div className="studio-frames-empty">
                No sampled frames yet — frames populate automatically as soon as your camera or
                court stream starts.
              </div>
            )}
          </div>
        )}
      </div>

          {footerNote && <div className="studio-footer-note">{footerNote}</div>}
        </>
      )}

      {!pipMode && floatingLogOpen && (
        <aside
          className="studio-floating-log"
          style={{ transform: `translate(${floatPos.x}px, ${floatPos.y}px)` }}
          aria-label="Floating match commentary"
        >
          <div
            className="studio-floating-log-head"
            onPointerDown={onFloatPointerDown}
            onPointerMove={onFloatPointerMove}
            onPointerUp={onFloatPointerUp}
            onPointerCancel={onFloatPointerUp}
          >
            <span className="studio-floating-log-title">
              <IconMessage size={14} /> Commentary{timelineEvents.length > 0 ? ` (${timelineEvents.length})` : ''}
            </span>
            <div className="studio-ts-actions">
              {onClearTimeline && timelineEvents.length > 0 && (
                <button
                  type="button"
                  className="studio-orient-btn"
                  onClick={onClearTimeline}
                  title="Clear commentary"
                >
                  Clear
                </button>
              )}
              <button
                type="button"
                className="studio-orient-btn is-icon-only"
                onClick={() => setFloatingLogOpen(false)}
                aria-label="Close floating commentary"
              >
                <IconClose size={13} />
              </button>
            </div>
          </div>
          <div className="studio-floating-log-body">
            {timelineEvents.length === 0 ? (
              <div className="studio-ts-empty">
                No commentary yet — serves, rallies, faults, outs, nets, and winners will appear here.
              </div>
            ) : (
              [...timelineEvents].reverse().map((ev) => (
                <button
                  key={ev.id}
                  type="button"
                  className={`studio-ts-row is-${ev.kind} ${onSeekTo ? 'is-clickable' : ''}`}
                  onClick={() => {
                    if (onSeekTo) onSeekTo(Math.max(0, ev.timestampSec - 0.5));
                  }}
                  title={onSeekTo ? `Jump to ${formatTimeSecTenths(ev.timestampSec)}` : ev.detail}
                >
                  <span className="studio-ts-time">{formatTimeSecTenths(ev.timestampSec)}</span>
                  <span className={`studio-ts-badge is-${ev.kind}`}>{ev.badge}</span>
                  <span className="studio-ts-pt">P{ev.pointNumber}</span>
                  <span className="studio-ts-detail">{ev.detail}</span>
                </button>
              ))
            )}
          </div>
        </aside>
      )}
    </section>
  );
}

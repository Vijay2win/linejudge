import React, { useEffect, useRef, useState } from 'react';
import {
  applyHomography,
  solveHomography,
  type CourtCalibration,
  type CourtQuad,
  type TrackedPlayer,
} from './onDeviceJudge';
import type { LiveBallSample } from './TennisVideoStudio';

export interface ActiveCallBox {
  bbox: [number, number, number, number];
  label: string;
  confidence: number;
  isStop: boolean;
}

interface LiveVideoBallOverlayProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  trailRef: React.MutableRefObject<LiveBallSample[]>;
  bounces: LiveBallSample[];
  active: boolean;
  ballTrailEnabled: boolean;
  showBoxes: boolean;
  courtCalibration?: CourtCalibration | null;
  activeCallBox?: ActiveCallBox | null;
  players?: TrackedPlayer[];
  editingCorners?: boolean;
  onChangeQuad?: (next: CourtQuad) => void;
}

/**
 * Computes the exact rendered video rectangle inside the <video> element's layout box,
 * accounting for `object-fit: contain` or `object-fit: cover`, so normalized (0..1000)
 * ball detections align pixel-accurately over the tennis ball at every screen aspect ratio.
 */
function getRenderedVideoRect(
  video: HTMLVideoElement,
  boxW: number,
  boxH: number
): { ox: number; oy: number; rw: number; rh: number } {
  const vw = video.videoWidth || boxW;
  const vh = video.videoHeight || boxH;
  if (vw <= 0 || vh <= 0 || boxW <= 0 || boxH <= 0) {
    return { ox: 0, oy: 0, rw: boxW, rh: boxH };
  }
  const fit = window.getComputedStyle(video).objectFit || 'cover';
  const videoAR = vw / vh;
  const boxAR = boxW / boxH;

  if (fit === 'fill') {
    return { ox: 0, oy: 0, rw: boxW, rh: boxH };
  }
  if (fit === 'contain') {
    if (videoAR > boxAR) {
      const rw = boxW;
      const rh = boxW / videoAR;
      return { ox: 0, oy: (boxH - rh) / 2, rw, rh };
    }
    const rh = boxH;
    const rw = boxH * videoAR;
    return { ox: (boxW - rw) / 2, oy: 0, rw, rh };
  }
  // Default: cover
  if (videoAR > boxAR) {
    const rh = boxH;
    const rw = boxH * videoAR;
    return { ox: (boxW - rw) / 2, oy: 0, rw, rh };
  }
  const rw = boxW;
  const rh = boxW / videoAR;
  return { ox: 0, oy: (boxH - rh) / 2, rw, rh };
}

/**
 * Zero-React-re-render 60fps GPU canvas overlay drawn directly over the live/uploaded <video>.
 * Renders:
 * - Smooth Hawk-Eye quadratic Bezier optic-yellow ball trajectory
 * - Glowing tracking box + reticle on the live tracked ball
 * - Pulsing bounce impact rings directly where bounces occur on video
 */
export default function LiveVideoBallOverlay({
  videoRef,
  trailRef,
  bounces,
  active,
  ballTrailEnabled,
  showBoxes,
  courtCalibration = null,
  activeCallBox = null,
  players = [],
  editingCorners = false,
  onChangeQuad,
}: LiveVideoBallOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const bouncesRef = useRef<LiveBallSample[]>(bounces);
  bouncesRef.current = bounces;
  const calRef = useRef<CourtCalibration | null>(courtCalibration);
  calRef.current = courtCalibration;
  const callBoxRef = useRef<ActiveCallBox | null>(activeCallBox);
  callBoxRef.current = activeCallBox;
  const playersRef = useRef<TrackedPlayer[]>(players);
  playersRef.current = players;
  const editingCornersRef = useRef<boolean>(editingCorners);
  editingCornersRef.current = editingCorners;
  const [draggingKey, setDraggingKey] = useState<keyof CourtQuad | null>(null);

  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    let raf = 0;
    let drawCount = 0;
    let trailDraws = 0;
    const dpr = Math.min(2, window.devicePixelRatio || 1);

    const draw = () => {
      if (cancelled) return;
      raf = window.requestAnimationFrame(draw);

      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (!canvas || !video) return;

      const cssW = canvas.clientWidth;
      const cssH = canvas.clientHeight;
      if (cssW < 8 || cssH < 8) return;

      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);

      const { ox, oy, rw, rh } = getRenderedVideoRect(video, cssW, cssH);
      const toPx = (nx: number, ny: number): [number, number] => [
        ox + (nx / 1000) * rw,
        oy + (ny / 1000) * rh,
      ];

      const now = Date.now();
      const pts = trailRef.current;
      const recentBounces = bouncesRef.current.filter((b) => now - b.ts < 4200);

      // 0. Calibrated 9-line court template overlay (doubles quad + singles sidelines + service lines + center T + net)
      const quad = calRef.current?.quad;
      const isEditing = editingCornersRef.current;
      if ((showBoxes || isEditing) && quad) {
        const pFL = toPx(quad.fl[0] * 1000, quad.fl[1] * 1000);
        const pFR = toPx(quad.fr[0] * 1000, quad.fr[1] * 1000);
        const pNR = toPx(quad.nr[0] * 1000, quad.nr[1] * 1000);
        const pNL = toPx(quad.nl[0] * 1000, quad.nl[1] * 1000);
        ctx.save();
        ctx.strokeStyle = isEditing ? 'rgba(234, 255, 42, 0.9)' : 'rgba(56, 189, 248, 0.45)';
        ctx.lineWidth = isEditing ? 2.0 : 1.4;
        ctx.setLineDash(isEditing ? [] : [5, 5]);
        ctx.beginPath();
        ctx.moveTo(pFL[0], pFL[1]);
        ctx.lineTo(pFR[0], pFR[1]);
        ctx.lineTo(pNR[0], pNR[1]);
        ctx.lineTo(pNL[0], pNL[1]);
        ctx.closePath();
        ctx.stroke();

        // Project all interior white lines + net via exact inverse homography so corner dragging locks dead-on!
        const invH = solveHomography(
          [
            [0, 0],
            [100, 0],
            [100, 100],
            [0, 100],
          ],
          [quad.fl, quad.fr, quad.nr, quad.nl]
        );
        if (invH) {
          const drawCourtSeg = (u0: number, v0: number, u1: number, v1: number) => {
            const a = applyHomography(invH, u0, v0);
            const b = applyHomography(invH, u1, v1);
            if (!a || !b) return;
            const pA = toPx(a.u * 1000, a.v * 1000);
            const pB = toPx(b.u * 1000, b.v * 1000);
            ctx.beginPath();
            ctx.moveTo(pA[0], pA[1]);
            ctx.lineTo(pB[0], pB[1]);
            ctx.stroke();
          };

          // Interior 5 lines: singles sidelines, far/near service lines, center service line
          ctx.strokeStyle = isEditing ? 'rgba(234, 255, 42, 0.78)' : 'rgba(56, 189, 248, 0.35)';
          ctx.lineWidth = isEditing ? 1.6 : 1.1;
          ctx.setLineDash(isEditing ? [] : [4, 4]);
          drawCourtSeg(12.5, 0, 12.5, 100);
          drawCourtSeg(87.5, 0, 87.5, 100);
          drawCourtSeg(12.5, 23.08, 87.5, 23.08);
          drawCourtSeg(12.5, 76.92, 87.5, 76.92);
          drawCourtSeg(50, 23.08, 50, 76.92);

          // Projected net line (v=50)
          ctx.strokeStyle = isEditing ? 'rgba(255, 255, 255, 0.92)' : 'rgba(250, 204, 21, 0.55)';
          ctx.lineWidth = isEditing ? 1.8 : 1.4;
          ctx.setLineDash([5, 4]);
          drawCourtSeg(0, 50, 100, 50);
        }
        ctx.setLineDash([]);
        ctx.fillStyle = isEditing ? '#eaff2a' : 'rgba(56, 189, 248, 0.85)';
        for (const corner of [pFL, pFR, pNR, pNL]) {
          ctx.beginPath();
          ctx.arc(corner[0], corner[1], isEditing ? 4 : 3, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // 0a. Human-scale live player foot-ground anchors + distance-to-net tags (as people move!)
      const activePlayers = playersRef.current;
      if (showBoxes && activePlayers.length > 0) {
        ctx.save();
        ctx.font = '700 10px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
        for (const pl of activePlayers) {
          const [fx, fy] = toPx(pl.footX * 1000, pl.footY * 1000);
          const col = pl.side === 'near' ? '#38bdf8' : '#fb923c';
          ctx.strokeStyle = col;
          ctx.fillStyle = pl.side === 'near' ? 'rgba(56, 189, 248, 0.22)' : 'rgba(251, 146, 60, 0.22)';
          ctx.lineWidth = 1.6;
          // Ground-contact foot ellipse
          ctx.beginPath();
          ctx.ellipse(fx, fy, 11, 4.5, 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();

          const tag = `${pl.label} • ${Math.round(pl.distToNetFt)}ft net`;
          const tw = ctx.measureText(tag).width + 10;
          const tx = Math.max(ox + 4, Math.min(ox + rw - tw - 4, fx - tw / 2));
          const ty = Math.min(oy + rh - 4, fy + 16);
          ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
          ctx.beginPath();
          ctx.roundRect(tx, ty - 11, tw, 14, 4);
          ctx.fill();
          ctx.fillStyle = col;
          ctx.fillText(tag, tx + 5, ty - 1);
        }
        ctx.restore();
      }

      // 0b. Verified call bounding box (aligned to exact rendered video rect — zero letterbox drift!)
      const cBox = callBoxRef.current;
      if (showBoxes && cBox) {
        const [x1, y1, x2, y2] = cBox.bbox;
        const [px1, py1] = toPx(x1, y1);
        const [px2, py2] = toPx(x2, y2);
        const bw = Math.max(18, px2 - px1);
        const bh = Math.max(18, py2 - py1);
        ctx.save();
        ctx.fillStyle = cBox.isStop ? 'rgba(239, 68, 68, 0.2)' : 'rgba(34, 197, 94, 0.18)';
        ctx.strokeStyle = cBox.isStop ? '#ef4444' : '#22c55e';
        ctx.lineWidth = 2.6;
        ctx.fillRect(px1, py1, bw, bh);
        ctx.strokeRect(px1, py1, bw, bh);

        const tag = `${cBox.label} ${Math.round(cBox.confidence * 100)}%`;
        ctx.font = '800 12px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
        const tw = ctx.measureText(tag).width + 14;
        const lx = Math.max(ox + 4, Math.min(ox + rw - tw - 4, px1));
        const ly = Math.max(oy + 24, py1 - 6);
        ctx.fillStyle = cBox.isStop ? 'rgba(220, 38, 38, 0.94)' : 'rgba(22, 163, 74, 0.94)';
        ctx.beginPath();
        ctx.roundRect(lx, ly - 18, tw, 22, 6);
        ctx.fill();
        ctx.fillStyle = '#ffffff';
        ctx.fillText(tag, lx + 7, ly - 3);
        ctx.restore();
      }

      // 1. Draw recent live detected bounce pulse rings directly on the video
      if (showBoxes && recentBounces.length > 0) {
        for (const b of recentBounces) {
          const age = (now - b.ts) / 4200;
          const alpha = Math.max(0, 1 - age);
          const [bx, by] = toPx(b.x, b.y);
          const ringR = 10 + age * 18;
          ctx.save();
          ctx.globalAlpha = alpha * 0.92;
          ctx.strokeStyle = '#facc15';
          ctx.lineWidth = 2.4;
          ctx.beginPath();
          ctx.arc(bx, by, ringR, 0, Math.PI * 2);
          ctx.stroke();

          ctx.fillStyle = 'rgba(250, 204, 21, 0.25)';
          ctx.beginPath();
          ctx.arc(bx, by, 5.5, 0, Math.PI * 2);
          ctx.fill();

          if (age < 0.55) {
            ctx.font = '700 10px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
            const tag = 'BOUNCE';
            const tw = ctx.measureText(tag).width + 10;
            const lx = Math.max(4, Math.min(cssW - tw - 4, bx - tw / 2));
            const ly = Math.max(16, by - ringR - 8);
            ctx.fillStyle = 'rgba(15, 23, 42, 0.86)';
            ctx.beginPath();
            ctx.roundRect(lx, ly - 11, tw, 15, 5);
            ctx.fill();
            ctx.fillStyle = '#fde047';
            ctx.fillText(tag, lx + 5, ly);
          }
          ctx.restore();
        }
      }

      // 2. Draw smooth quadratic Bezier optic-yellow ball trajectory + live tracking box
      if (pts.length >= 2) {
        const mapped = pts.map((pt) => toPx(pt.x, pt.y));

        if (ballTrailEnabled) {
          ctx.save();
          // High-contrast dark halo underneath so the trail pops over white court lines
          ctx.strokeStyle = 'rgba(15, 23, 42, 0.65)';
          ctx.lineWidth = 5.2;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          ctx.beginPath();
          ctx.moveTo(mapped[0][0], mapped[0][1]);
          for (let i = 1; i < mapped.length - 1; i += 1) {
            const mx = (mapped[i][0] + mapped[i + 1][0]) / 2;
            const my = (mapped[i][1] + mapped[i + 1][1]) / 2;
            ctx.quadraticCurveTo(mapped[i][0], mapped[i][1], mx, my);
          }
          const tail = mapped[mapped.length - 1];
          ctx.lineTo(tail[0], tail[1]);
          ctx.stroke();

          // Bright optic-yellow trajectory core
          ctx.strokeStyle = '#eaff2a';
          ctx.lineWidth = 2.8;
          ctx.stroke();
          ctx.restore();
        }

        const head = mapped[mapped.length - 1];
        ctx.save();
        // Glowing ball reticle
        ctx.fillStyle = 'rgba(234, 255, 42, 0.25)';
        ctx.beginPath();
        ctx.arc(head[0], head[1], 11, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = '#eaff2a';
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(head[0], head[1], 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Crisp live bounding-box reticle around the moving ball
        if (showBoxes) {
          const boxSize = Math.max(20, Math.min(34, rw * 0.036));
          const bx = head[0] - boxSize / 2;
          const by = head[1] - boxSize / 2;
          ctx.strokeStyle = '#eaff2a';
          ctx.lineWidth = 1.8;
          ctx.strokeRect(bx, by, boxSize, boxSize);

          ctx.font = '800 10px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
          const lbl = 'BALL';
          const lw = ctx.measureText(lbl).width + 8;
          const lx = Math.max(4, Math.min(cssW - lw - 4, bx));
          const ly = Math.max(15, by - 4);
          ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
          ctx.beginPath();
          ctx.roundRect(lx, ly - 11, lw, 13, 4);
          ctx.fill();
          ctx.fillStyle = '#eaff2a';
          ctx.fillText(lbl, lx + 4, ly - 1);
        }
        ctx.restore();
        trailDraws += 1;
      }

      drawCount += 1;
      (window as unknown as Record<string, unknown>).__lineJudgeVideoOverlay = {
        active: true,
        draws: drawCount,
        trailDraws,
        lastPointCount: pts.length,
        recentBounces: recentBounces.length,
      };
    };

    raf = window.requestAnimationFrame(draw);
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(raf);
    };
  }, [active, videoRef, trailRef, ballTrailEnabled, showBoxes]);

  if (!active) return null;

  const activeQuad: CourtQuad = courtCalibration?.quad || {
    fl: [courtCalibration?.farLeftX ?? 0.24, courtCalibration?.farY ?? 0.34],
    fr: [courtCalibration?.farRightX ?? 0.76, courtCalibration?.farY ?? 0.34],
    nr: [courtCalibration?.nearRightX ?? 0.92, courtCalibration?.nearY ?? 0.88],
    nl: [courtCalibration?.nearLeftX ?? 0.08, courtCalibration?.nearY ?? 0.88],
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!editingCorners || !draggingKey || !onChangeQuad) return;
    const video = videoRef.current;
    const rect = e.currentTarget.getBoundingClientRect();
    if (!video || rect.width < 10 || rect.height < 10) return;
    const { ox, oy, rw, rh } = getRenderedVideoRect(video, rect.width, rect.height);
    const nx = Math.max(0.01, Math.min(0.99, (e.clientX - rect.left - ox) / Math.max(1, rw)));
    const ny = Math.max(0.05, Math.min(0.99, (e.clientY - rect.top - oy) / Math.max(1, rh)));
    onChangeQuad({
      ...activeQuad,
      [draggingKey]: [Number(nx.toFixed(4)), Number(ny.toFixed(4))],
    });
  };

  const renderCornerHandles = () => {
    if (!editingCorners) return null;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || canvas.clientWidth < 10 || canvas.clientHeight < 10) return null;
    const { ox, oy, rw, rh } = getRenderedVideoRect(video, canvas.clientWidth, canvas.clientHeight);
    const items: Array<{ key: keyof CourtQuad; label: string; pt: [number, number] }> = [
      { key: 'fl', label: 'FL', pt: activeQuad.fl },
      { key: 'fr', label: 'FR', pt: activeQuad.fr },
      { key: 'nr', label: 'NR', pt: activeQuad.nr },
      { key: 'nl', label: 'NL', pt: activeQuad.nl },
    ];
    return (
      <div
        className="court-corner-editor-layer"
        onPointerMove={handlePointerMove}
        onPointerUp={() => setDraggingKey(null)}
        onPointerCancel={() => setDraggingKey(null)}
      >
        {items.map((item) => {
          const left = ox + item.pt[0] * rw;
          const top = oy + item.pt[1] * rh;
          return (
            <button
              key={item.key}
              type="button"
              className={`court-corner-handle ${draggingKey === item.key ? 'is-dragging' : ''}`}
              style={{ left: `${left}px`, top: `${top}px` }}
              onPointerDown={(ev) => {
                ev.stopPropagation();
                (ev.currentTarget.parentElement as HTMLElement | null)?.setPointerCapture?.(ev.pointerId);
                setDraggingKey(item.key);
              }}
              title={`Drag ${item.label} corner onto painted white doubles corner`}
            >
              {item.label}
            </button>
          );
        })}
      </div>
    );
  };

  return (
    <>
      <canvas
        ref={canvasRef}
        className="live-video-tracker-canvas"
        aria-hidden="true"
      />
      {renderCornerHandles()}
    </>
  );
}

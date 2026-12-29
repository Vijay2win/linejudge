/**
 * Human-Style 3D Perspective Scale, Player Movement & Metric Distance Engine.
 *
 * Judges depth and real-world distances on a monocular tennis camera the same way humans do:
 * 1. Official ITF metric court ruler (36 ft doubles width x 78 ft length; net at 39 ft,
 *    service lines at 18 ft & 60 ft, singles sidelines at 4.5 ft & 31.5 ft).
 * 2. Live player ground-contact detection: locates standing/moving players on the court,
 *    projects their FEET onto the exact calibrated court plane (xFt, yFt), tracks their
 *    real-world movement in feet, and uses known human stature (~5.75 ft) + local homography
 *    Jacobian to calibrate vertical pixel-per-foot scale (`pxPerFootY`) at every depth!
 * 3. 3D ball height & depth un-projection: prevents high lobs / serves from artificially
 *    spiking behind the far baseline on the 2D court map, distinguishes mid-air RACKET HITS
 *    inside a player's body from true GROUND BOUNCES, and reports exact feet/inches margins.
 */

import { applyHomography, solveHomography, type CourtCalibration } from './onDeviceJudge';

export const COURT_WIDTH_FT = 36.0;
export const COURT_LENGTH_FT = 78.0;
export const SINGLES_INSET_FT = 4.5;
export const SERVICE_LINE_FT = 18.0;
export const NET_Y_FT = 39.0;
export const AVG_HUMAN_HEIGHT_FT = 5.75;

export interface TrackedPlayer {
  id: string;
  label: string; // e.g. N1, N2, F1, F2
  side: 'near' | 'far';
  // Canonical court coordinates (u: 0..100, v: 0..100)
  u: number;
  v: number;
  // Exact metric court position in feet (xFt: 0..36 left..right, yFt: 0..78 far..near)
  xFt: number;
  yFt: number;
  // Distance from net in feet (0 at net, 39 at baseline)
  distToNetFt: number;
  // Distance from camera estimate in feet (perspective scale)
  cameraDistFt: number;
  // Cumulative real-world distance covered in feet
  distanceMovedFt: number;
  // Apparent height on screen (normalized 0..1) and calibrated px/ft ratio
  normHeight: number;
  footX: number; // normalized 0..1
  footY: number; // normalized 0..1
  bbox: [number, number, number, number]; // [x1, y1, x2, y2] in 0..1000
  lastSeenMs: number;
  // Recent court-space trail for subtle movement path
  trail: Array<{ u: number; v: number }>;
  // Instantaneous court velocity (m/s) & YOLOv8-pose flags
  speedMps?: number;
  overhead?: boolean;
  wristsBelowWaist?: boolean;
  bentOver?: boolean;
  poseConf?: number;
  minWristY?: number;
  headY?: number;
  hipY?: number;
  standingHeight?: number;
  seenCount?: number;
}

export interface CourtAwarenessPlayer {
  side: 'near' | 'far';
  u: number;
  v: number;
  speedMps: number;
  overhead: boolean;
  wristsBelowWaist: boolean;
  bentOver: boolean;
  poseConf: number;
}

export interface CourtAwarenessSnapshot {
  ts: number;
  playerCount: number;
  nearCount: number;
  farCount: number;
  maxPlayerSpeedMps: number;
  meanPlayerSpeedMps: number;
  movingPlayersCount: number;
  overheadNear: boolean;
  overheadFar: boolean;
  bentOverNear: boolean;
  bentOverFar: boolean;
  nearBaselineStationary: boolean;
  farBaselineStationary: boolean;
  serveReadyFormation: boolean;
  players: CourtAwarenessPlayer[];
}

export interface DistanceMetricsSnapshot {
  ballHeightFt: number;
  ballCameraDistFt: number;
  lastShotDistFt: number;
  lastBounceMarginFt: number;
  lastBounceMarginLabel: string;
  totalPlayerMovementFt: number;
  nearestPlayerDistFt: number | null;
  players: TrackedPlayer[];
}

interface RawPlayerCand {
  footX: number;
  footY: number;
  u: number;
  v: number;
  normHeight: number;
  bbox: [number, number, number, number];
  score: number;
  overhead?: boolean;
  wristsBelowWaist?: boolean;
  bentOver?: boolean;
  poseConf?: number;
  minWristY?: number;
  headY?: number;
  hipY?: number;
  standingHeight?: number;
  seenCount?: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function courtUvToFeet(u: number, v: number): { xFt: number; yFt: number } {
  return {
    xFt: (u / 100) * COURT_WIDTH_FT,
    yFt: (v / 100) * COURT_LENGTH_FT,
  };
}

/**
 * Exact real-world distance in feet & inches from a ground bounce (u, v) to the nearest painted line.
 * Negative = IN (distance inside boundary), Positive = OUT (distance beyond boundary).
 */
export function computeMetricLineMargin(
  u: number,
  v: number,
  courtMode: 'singles' | 'doubles',
  isServe = false
): {
  signedDistFt: number;
  absInches: number;
  absFeet: number;
  lineName: 'baseline' | 'sideline' | 'service_line';
  label: string;
  isOut: boolean;
} {
  const { xFt, yFt } = courtUvToFeet(u, v);
  const minX = courtMode === 'singles' ? SINGLES_INSET_FT : 0;
  const maxX = courtMode === 'singles' ? COURT_WIDTH_FT - SINGLES_INSET_FT : COURT_WIDTH_FT;
  const minY = isServe ? SERVICE_LINE_FT : 0;
  const maxY = isServe ? COURT_LENGTH_FT - SERVICE_LINE_FT : COURT_LENGTH_FT;

  const dLeft = minX - xFt; // >0 means wide left (OUT)
  const dRight = xFt - maxX; // >0 means wide right (OUT)
  const dFar = minY - yFt; // >0 means long far (OUT)
  const dNear = yFt - maxY; // >0 means long near (OUT)

  const sideSigned = Math.max(dLeft, dRight);
  const lengthSigned = Math.max(dFar, dNear);
  const signedDistFt = Math.max(sideSigned, lengthSigned);
  const isOut = signedDistFt > 0.12; // ~1.4 inches ball-radius tolerance (touching chalk is IN)

  const lineName: 'baseline' | 'sideline' | 'service_line' =
    sideSigned >= lengthSigned ? 'sideline' : isServe ? 'service_line' : 'baseline';

  const absFt = Math.abs(signedDistFt);
  const absIn = Math.round(absFt * 12);
  const distText = absFt >= 2.0 ? `${absFt.toFixed(1)} ft` : `${Math.max(1, absIn)} in`;
  const dirWord = isOut
    ? lineName === 'sideline'
      ? 'wide'
      : 'long'
    : 'inside';
  const label = `${isOut ? 'OUT' : 'IN'} • ${distText} ${dirWord}`;

  return {
    signedDistFt: Number(signedDistFt.toFixed(2)),
    absInches: absIn,
    absFeet: Number(absFt.toFixed(2)),
    lineName,
    label,
    isOut,
  };
}

/**
 * Computes the local horizontal perspective scale in normalized screen units per real-world foot
 * at court point (u, v) using the exact inverse homography Jacobian (screen width of 1 foot at depth v).
 * Because a camera has square pixels (corrected by frame aspect ratio), vertical scale per foot
 * is directly proportional to horizontal scale per foot!
 */
export function computeNormHeightPerFoot(
  cal: CourtCalibration,
  u: number,
  v: number,
  aspectRatio = 16 / 9
): number {
  const quad = cal.quad;
  if (quad) {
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
      const cu = clamp(u, -10, 110);
      const cv = clamp(v, -10, 110);
      // Sample 1 foot horizontally across the court (1 ft = 100/36 u-units)
      const du = 100 / COURT_WIDTH_FT;
      const pL = applyHomography(invH, cu - du * 0.5, cv);
      const pR = applyHomography(invH, cu + du * 0.5, cv);
      if (pL && pR) {
        // Screen distance in normalized X units (convert to normalized Y units via aspect ratio)
        const dxNorm = pR.u - pL.u;
        const dyNorm = pR.v - pL.v;
        const normXPerFt = Math.hypot(dxNorm, dyNorm / aspectRatio);
        // Normalized Y height of a 1-foot vertical object at this exact depth
        const normYPerFt = normXPerFt * aspectRatio * 0.92;
        if (normYPerFt > 0.004 && normYPerFt < 0.14) {
          return normYPerFt;
        }
      }
    }
  }
  // Fallback trapezoid scale estimate
  const t = clamp(v / 100, 0, 1);
  const courtWidthNorm = cal.farRightX - cal.farLeftX + (cal.nearRightX - cal.nearLeftX - (cal.farRightX - cal.farLeftX)) * t;
  return clamp((courtWidthNorm / COURT_WIDTH_FT) * aspectRatio * 0.9, 0.008, 0.09);
}

/**
 * Estimates real-world distance from camera lens to a court point (u, v) in feet using
 * standard smartphone ~26mm-eq horizontal FOV (~68 deg) + local perspective scale!
 */
export function estimateCameraDistanceFt(
  cal: CourtCalibration,
  u: number,
  v: number,
  aspectRatio = 16 / 9
): number {
  const normYPerFt = computeNormHeightPerFoot(cal, u, v, aspectRatio);
  // For a ~68 deg HFOV (16:9 -> ~42 deg VFOV), full frame height at distance D is ~0.77 * D
  // => normYPerFt = 1 / (0.77 * D) => D = 1 / (0.77 * normYPerFt)
  const distFt = 1 / Math.max(0.005, 0.77 * normYPerFt);
  return Math.round(clamp(distFt, 12, 160));
}

export class PlayerDepthTracker {
  private players: TrackedPlayer[] = [];
  private nextIdCounter = 1;
  private lastRunAt = 0;
  private totalMovementFt = 0;
  // Learned empirical scale correction factor from observed players' actual heights vs homography
  // (smoothly calibrates exact human stature ruler as people stand/move on court!)
  private humanScaleGain = 1.0;

  // Background model on the 320x180 calibration grid for crisp motion + standing-player foreground
  private bgW = 0;
  private bgH = 0;
  private bgRgb: Float32Array | null = null;
  private bgFrames = 0;

  // Scratch buffers for fast connected components on 80x45 coarse grid (~0.3ms!)
  private readonly gW = 80;
  private readonly gH = 45;
  private fgGrid = new Uint8Array(80 * 45);
  private compGrid = new Int16Array(80 * 45);
  private bfsQ = new Int32Array(80 * 45);

  reset(): void {
    this.players = [];
    this.nextIdCounter = 1;
    this.lastRunAt = 0;
    this.totalMovementFt = 0;
    this.humanScaleGain = 1.0;
    this.bgRgb = null;
    this.bgFrames = 0;
  }

  getPlayers(nowMs = Date.now()): TrackedPlayer[] {
    return this.players.filter((p) => nowMs - p.lastSeenMs < 2400);
  }

  getCourtAwarenessSnapshot(nowMs = Date.now()): CourtAwarenessSnapshot {
    const active = this.getPlayers(nowMs);
    let nearCount = 0;
    let farCount = 0;
    let maxPlayerSpeedMps = 0;
    let sumSpeed = 0;
    let movingPlayersCount = 0;
    let overheadNear = false;
    let overheadFar = false;
    let bentOverNear = false;
    let bentOverFar = false;
    let nearBaselineStationary = false;
    let farBaselineStationary = false;
    let hasBaselinePlayer = false;

    const players: CourtAwarenessPlayer[] = active.map((p) => {
      const speedMps = p.speedMps ?? 0;
      const overhead = Boolean(p.overhead);
      const wristsBelowWaist = Boolean(p.wristsBelowWaist);
      const bentOver = Boolean(p.bentOver);
      const poseConf = p.poseConf ?? 0;
      if (p.side === 'near') {
        nearCount += 1;
        if (overhead) overheadNear = true;
        if (bentOver) bentOverNear = true;
        if (p.v >= 78 && speedMps < 0.85 && !overhead) nearBaselineStationary = true;
        if (p.v >= 76) hasBaselinePlayer = true;
      } else {
        farCount += 1;
        if (overhead) overheadFar = true;
        if (bentOver) bentOverFar = true;
        if (p.v <= 22 && speedMps < 0.85 && !overhead) farBaselineStationary = true;
        if (p.v <= 24) hasBaselinePlayer = true;
      }
      if (speedMps > maxPlayerSpeedMps) maxPlayerSpeedMps = speedMps;
      sumSpeed += speedMps;
      if (speedMps >= 1.2) movingPlayersCount += 1;
      return {
        side: p.side,
        u: p.u,
        v: p.v,
        speedMps: Number(speedMps.toFixed(2)),
        overhead,
        wristsBelowWaist,
        bentOver,
        poseConf,
      };
    });

    const meanPlayerSpeedMps = active.length > 0 ? sumSpeed / active.length : 0;
    return {
      ts: nowMs,
      playerCount: active.length,
      nearCount,
      farCount,
      maxPlayerSpeedMps: Number(maxPlayerSpeedMps.toFixed(2)),
      meanPlayerSpeedMps: Number(meanPlayerSpeedMps.toFixed(2)),
      movingPlayersCount,
      overheadNear,
      overheadFar,
      bentOverNear,
      bentOverFar,
      nearBaselineStationary,
      farBaselineStationary,
      serveReadyFormation: hasBaselinePlayer && nearCount > 0 && farCount > 0,
      players,
    };
  }

  getTotalMovementFt(): number {
    return Math.round(this.totalMovementFt);
  }

  getHumanScaleGain(): number {
    return this.humanScaleGain;
  }

  /**
   * Calibrated vertical normalized-Y units per real-world foot at court location (u, v),
   * refined by live human stature observations as people move across the court!
   */
  getNormYPerFoot(cal: CourtCalibration, u: number, v: number, aspectRatio = 16 / 9): number {
    return computeNormHeightPerFoot(cal, u, v, aspectRatio) * this.humanScaleGain;
  }

  /**
   * Update live player positions & human-scale calibration from the 320x180 RGBA frame (~0.8ms, runs at ~8Hz).
   */
  updateFromFrame(
    data: Uint8ClampedArray,
    w: number,
    h: number,
    cal: CourtCalibration,
    courtMode: 'singles' | 'doubles',
    nowMs = Date.now()
  ): TrackedPlayer[] {
    if (!cal.locked || !cal.homography || !cal.quad) {
      return this.getPlayers(nowMs);
    }
    if (nowMs - this.lastRunAt < 110) {
      return this.getPlayers(nowMs);
    }
    this.lastRunAt = nowMs;

    const gW = this.gW;
    const gH = this.gH;
    const fg = this.fgGrid;
    fg.fill(0);

    // Maintain lightweight 80x45 background model (3 floats per cell)
    if (!this.bgRgb || this.bgW !== gW || this.bgH !== gH) {
      this.bgW = gW;
      this.bgH = gH;
      this.bgRgb = new Float32Array(gW * gH * 3);
      this.bgFrames = 0;
    }
    const bg = this.bgRgb;
    const alpha = this.bgFrames < 6 ? 0.25 : 0.015;
    const innerRgb = cal.innerRgb;
    const outerRgb = cal.outerRgb;
    const aspectRatio = w / Math.max(1, h);

    // 1. Sample 80x45 grid: classify cells that are non-court-surface OR moving foreground
    const yStart = Math.max(2, Math.floor((cal.farY - 0.16) * gH));
    for (let gy = yStart; gy < gH - 1; gy += 1) {
      const fy = (gy + 0.5) / gH;
      const py = Math.min(h - 1, Math.floor(fy * h));
      const rowOff = py * w;
      for (let gx = 1; gx < gW - 1; gx += 1) {
        const fx = (gx + 0.5) / gW;
        const px = Math.min(w - 1, Math.floor(fx * w));
        const p = (rowOff + px) * 4;
        const r = data[p];
        const g = data[p + 1];
        const b = data[p + 2];

        const bi = (gy * gW + gx) * 3;
        if (this.bgFrames === 0) {
          bg[bi] = r;
          bg[bi + 1] = g;
          bg[bi + 2] = b;
        }
        const bgDiff = Math.abs(r - bg[bi]) + Math.abs(g - bg[bi + 1]) + Math.abs(b - bg[bi + 2]);

        // Slowly adapt background for static pixels (not moving players)
        if (bgDiff < 45 || this.bgFrames < 3) {
          bg[bi] += (r - bg[bi]) * alpha;
          bg[bi + 1] += (g - bg[bi + 1]) * alpha;
          bg[bi + 2] += (b - bg[bi + 2]) * alpha;
        }

        // Check if pixel matches painted inner court, outer surround, white line, or dark court shadow
        let isSurface = false;
        const maxC = Math.max(r, g, b);
        const minC = Math.min(r, g, b);
        const sum = r + g + b;
        if (minC > 175 && maxC - minC < 38) {
          isSurface = true; // painted white line
        } else {
          // Chromaticity-invariant surface match so player SHADOWS (same hue, darker) count as court, not people!
          for (const ref of [innerRgb, outerRgb]) {
            if (!ref) continue;
            const refSum = Math.max(1, ref[0] + ref[1] + ref[2]);
            const cDist =
              Math.abs(r / Math.max(1, sum) - ref[0] / refSum) +
              Math.abs(g / Math.max(1, sum) - ref[1] / refSum) +
              Math.abs(b / Math.max(1, sum) - ref[2] / refSum);
            const brightRatio = sum / refSum;
            if (cDist < 0.085 && brightRatio > 0.28 && brightRatio < 1.5) {
              isSurface = true;
              break;
            }
          }
        }

        // Foreground = clearly NOT court-colored AND (moving vs slow background OR upright human clothing contrast).
        // Skip pixels near the thin net band unless strongly moving!
        const nearNetTape = Math.abs(fy - cal.netY) < 0.035;
        const isMoving = bgDiff > 40;
        if (!isSurface && !nearNetTape && (isMoving || this.bgFrames > 10) && fy >= cal.farY - 0.14) {
          // Verify cell lies inside or directly above our court footprint
          const proj = applyHomography(cal.homography, fx, Math.min(0.99, fy + 0.05));
          if (proj && proj.u >= -22 && proj.u <= 122 && proj.v >= -24 && proj.v <= 124) {
            fg[gy * gW + gx] = 1;
          }
        }
      }
    }
    this.bgFrames += 1;

    // 2. 8-connected components on 80x45 foreground grid -> extract upright human-sized player silhouettes
    const comp = this.compGrid;
    comp.fill(0);
    let nextComp = 0;

    const cands: RawPlayerCand[] = [];

    for (let gy = yStart; gy < gH - 1; gy += 1) {
      for (let gx = 1; gx < gW - 1; gx += 1) {
        const start = gy * gW + gx;
        if (!fg[start] || comp[start] !== 0) continue;
        nextComp += 1;
        let qh = 0;
        let qt = 0;
        this.bfsQ[qt++] = start;
        comp[start] = nextComp;

        let minX = gx;
        let maxX = gx;
        let minY = gy;
        let maxY = gy;
        let count = 0;
        let botSumX = 0;
        let botCnt = 0;

        while (qh < qt) {
          const idx = this.bfsQ[qh++];
          const cy = Math.floor(idx / gW);
          const cx = idx - cy * gW;
          count += 1;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) {
            maxY = cy;
            botSumX = cx;
            botCnt = 1;
          } else if (cy >= maxY - 1) {
            botSumX += cx;
            botCnt += 1;
          }

          // Connect 8-neighbors (plus 2-cell vertical bridge for shorts/legs separated by white line!)
          for (let dy = -2; dy <= 2; dy += 1) {
            const ny = cy + dy;
            if (ny < yStart || ny >= gH - 1) continue;
            for (let dx = -1; dx <= 1; dx += 1) {
              const nx = cx + dx;
              if (nx < 1 || nx >= gW - 1) continue;
              const ni = ny * gW + nx;
              if (fg[ni] && comp[ni] === 0) {
                comp[ni] = nextComp;
                this.bfsQ[qt++] = ni;
              }
            }
          }
        }

        const spanX = (maxX - minX + 1) / gW;
        const spanY = (maxY - minY + 1) / gH;
        // Players are upright silhouettes (taller than wide in screen pixels!)
        const pxSpanX = spanX * aspectRatio;
        const pxSpanY = spanY;
        if (count < 4 || pxSpanY < 0.055 || pxSpanY > 0.45) continue;
        if (pxSpanX > pxSpanY * 1.15) continue; // reject wide horizontal shadows/fences

        const footX = clamp((botCnt > 0 ? botSumX / botCnt : (minX + maxX) * 0.5) / gW, 0.02, 0.98);
        const footY = clamp((maxY + 0.8) / gH, 0.15, 0.99);
        const proj = applyHomography(cal.homography, footX, footY);
        if (!proj) continue;
        // Feet must be inside our court + reasonable behind-baseline runback area
        if (proj.u < -18 || proj.u > 118 || proj.v < -20 || proj.v > 122) continue;

        // Perspective stature check: compare apparent blob height vs expected 5.75ft human at (u, v)!
        const expectedH = computeNormHeightPerFoot(cal, proj.u, proj.v, aspectRatio) * AVG_HUMAN_HEIGHT_FT;
        const heightRatio = spanY / Math.max(0.03, expectedH);
        if (heightRatio < 0.42 || heightRatio > 1.95) continue;

        const bbox: [number, number, number, number] = [
          Math.round(clamp((minX / gW) * 1000, 0, 990)),
          Math.round(clamp((minY / gH) * 1000, 0, 990)),
          Math.round(clamp(((maxX + 1) / gW) * 1000, 10, 1000)),
          Math.round(clamp(((maxY + 1) / gH) * 1000, 10, 1000)),
        ];
        const statureFit = 1 / (1 + Math.abs(heightRatio - 1));
        cands.push({
          footX,
          footY,
          u: proj.u,
          v: proj.v,
          normHeight: spanY,
          bbox,
          score: count * statureFit,
        });
      }
    }

    return this.applyCandidates(cands, cal, courtMode, nowMs, aspectRatio);
  }

  /**
   * Neural player update: ingest YOLOv8n person boxes (normalized 0..1000), keep only people whose FEET
   * stand on / around OUR calibrated court (rejects spectators, fence walkers & adjacent-court players,
   * the same "choose players by court proximity" idea as abdullahtarek/tennis_analysis), then track them.
   */
  updateFromPersons(
    persons: Array<{
      x1: number;
      y1: number;
      x2: number;
      y2: number;
      conf: number;
      overhead?: boolean;
      wristsBelowWaist?: boolean;
      bentOver?: boolean;
      minWristY?: number;
      headY?: number;
      hipY?: number;
      poseConf?: number;
    }>,
    cal: CourtCalibration,
    courtMode: 'singles' | 'doubles',
    nowMs = Date.now(),
    aspectRatio = 16 / 9
  ): TrackedPlayer[] {
    if (!cal.locked || !cal.homography || !cal.quad) return this.getPlayers(nowMs);
    const cands: RawPlayerCand[] = [];
    for (const p of persons) {
      const bw = (p.x2 - p.x1) / 1000;
      const bh = (p.y2 - p.y1) / 1000;
      if (bh < 0.04 || bh > 0.6) continue;
      // Upright human: height at least ~1.1x width in real pixels
      if (bw * aspectRatio > bh * 1.05) continue;
      const footX = clamp((p.x1 + p.x2) / 2000, 0.01, 0.99);
      const footY = clamp(p.y2 / 1000, 0.1, 0.995);
      const proj = applyHomography(cal.homography, footX, footY);
      if (!proj) continue;
      // Feet must be on the court or in the realistic runback / alley surround of OUR court
      if (proj.u < -30 || proj.u > 130 || proj.v < -32 || proj.v > 132) continue;
      // Perspective stature sanity: apparent height vs a ~5.75 ft human at that depth
      const expectedH = computeNormHeightPerFoot(cal, proj.u, proj.v, aspectRatio) * AVG_HUMAN_HEIGHT_FT;
      const ratio = bh / Math.max(0.03, expectedH);
      if (ratio < 0.45 || ratio > 2.1) continue;
      const edgeDist = Math.max(0, -proj.u, proj.u - 100, -proj.v, proj.v - 100);
      const proximity = 1 / (1 + edgeDist / 40);
      cands.push({
        footX,
        footY,
        u: proj.u,
        v: proj.v,
        normHeight: bh,
        bbox: [p.x1, p.y1, p.x2, p.y2],
        score: p.conf * proximity * (1 / (1 + Math.abs(ratio - 1))),
        overhead: p.overhead,
        wristsBelowWaist: p.wristsBelowWaist,
        bentOver: p.bentOver,
        poseConf: p.poseConf,
        minWristY: p.minWristY,
        headY: p.headY,
        hipY: p.hipY,
      });
    }
    return this.applyCandidates(cands, cal, courtMode, nowMs, aspectRatio);
  }

  private applyCandidates(
    cands: RawPlayerCand[],
    cal: CourtCalibration,
    courtMode: 'singles' | 'doubles',
    nowMs: number,
    aspectRatio: number
  ): TrackedPlayer[] {
    // Keep top candidates per half (up to 2 per side in Doubles, 1 per side in Singles)
    const maxPerSide = courtMode === 'doubles' ? 2 : 1;
    const nearCands = cands
      .filter((c) => c.v >= 48)
      .sort((a, b) => b.score - a.score)
      .slice(0, maxPerSide);
    const farCands = cands
      .filter((c) => c.v < 48)
      .sort((a, b) => b.score - a.score)
      .slice(0, maxPerSide);
    const kept = [...nearCands, ...farCands];

    // Smoothly calibrate human-stature scale gain from high-confidence near/mid standing players
    for (const c of kept) {
      const expectedH = computeNormHeightPerFoot(cal, c.u, c.v, aspectRatio) * AVG_HUMAN_HEIGHT_FT;
      const obsGain = c.normHeight / Math.max(0.03, expectedH);
      if (obsGain >= 0.65 && obsGain <= 1.45) {
        this.humanScaleGain = this.humanScaleGain * 0.94 + obsGain * 0.06;
      }
    }

    // 3. Nearest-neighbor track association + real-world movement distance accumulation (in feet!)
    const usedIds = new Set<string>();
    for (const c of kept) {
      const side: 'near' | 'far' = c.v >= 48 ? 'near' : 'far';
      const { xFt, yFt } = courtUvToFeet(c.u, c.v);
      let bestMatch: TrackedPlayer | null = null;
      let bestDistFt = 11.5; // max plausible step per ~120ms + re-acquire radius

      for (const p of this.players) {
        if (usedIds.has(p.id) || p.side !== side) continue;
        const dFt = Math.hypot(xFt - p.xFt, yFt - p.yFt);
        if (dFt < bestDistFt) {
          bestDistFt = dFt;
          bestMatch = p;
        }
      }

      const camDistFt = estimateCameraDistanceFt(cal, c.u, c.v, aspectRatio);
      if (bestMatch) {
        usedIds.add(bestMatch.id);
        const smooth = 0.42;
        const nextU = bestMatch.u * (1 - smooth) + c.u * smooth;
        const nextV = bestMatch.v * (1 - smooth) + c.v * smooth;
        const nextFt = courtUvToFeet(nextU, nextV);
        const stepFt = Math.hypot(nextFt.xFt - bestMatch.xFt, nextFt.yFt - bestMatch.yFt);
        const dtSec = clamp((nowMs - bestMatch.lastSeenMs) / 1000, 0.08, 1.5);
        const instSpeedMps = clamp((stepFt * 0.3048) / dtSec, 0, 12);
        bestMatch.speedMps =
          bestMatch.speedMps !== undefined
            ? Number((bestMatch.speedMps * 0.55 + instSpeedMps * 0.45).toFixed(2))
            : Number(instSpeedMps.toFixed(2));
        // Ignore tiny <0.35ft jitter; accumulate real player footwork!
        if (stepFt >= 0.35 && stepFt <= 8.0) {
          bestMatch.distanceMovedFt += stepFt;
          this.totalMovementFt += stepFt;
        }
        bestMatch.u = Math.round(nextU * 10) / 10;
        bestMatch.v = Math.round(nextV * 10) / 10;
        bestMatch.xFt = Number(nextFt.xFt.toFixed(1));
        bestMatch.yFt = Number(nextFt.yFt.toFixed(1));
        bestMatch.distToNetFt = Number(Math.abs(nextFt.yFt - NET_Y_FT).toFixed(1));
        bestMatch.cameraDistFt = Math.round(bestMatch.cameraDistFt * 0.7 + camDistFt * 0.3);
        bestMatch.normHeight = bestMatch.normHeight * 0.7 + c.normHeight * 0.3;
        bestMatch.footX = bestMatch.footX * 0.6 + c.footX * 0.4;
        bestMatch.footY = bestMatch.footY * 0.6 + c.footY * 0.4;
        bestMatch.bbox = c.bbox;
        bestMatch.lastSeenMs = nowMs;
        if (c.poseConf !== undefined) {
          bestMatch.overhead = c.overhead;
          bestMatch.wristsBelowWaist = c.wristsBelowWaist;
          bestMatch.bentOver = c.bentOver;
          bestMatch.poseConf = c.poseConf;
          bestMatch.minWristY = c.minWristY;
          bestMatch.headY = c.headY;
          bestMatch.hipY = c.hipY;
        } else {
          // Universal relative-stature pose cues for ALL 4 players (near & far!)
          const seen = (bestMatch.seenCount ?? 1) + 1;
          bestMatch.seenCount = seen;
          const prevStand = bestMatch.standingHeight ?? c.normHeight;
          const hRatio = c.normHeight / Math.max(0.03, prevStand);
          if ((bestMatch.speedMps ?? 0) < 1.8 && hRatio >= 0.88 && hRatio <= 1.12) {
            bestMatch.standingHeight = prevStand * 0.94 + c.normHeight * 0.06;
          } else if (bestMatch.standingHeight === undefined) {
            bestMatch.standingHeight = c.normHeight;
          }
          const ready = seen >= 4;
          const oh = ready && c.normHeight >= 0.11 && hRatio >= 1.22;
          const bent = ready && hRatio <= 0.82;
          bestMatch.overhead = oh;
          bestMatch.bentOver = bent;
          bestMatch.wristsBelowWaist = ready && !oh && !bent && hRatio <= 1.06;
          bestMatch.poseConf = ready ? 0.75 : 0.15;
        }
        if (
          bestMatch.trail.length === 0 ||
          Math.hypot(
            bestMatch.u - bestMatch.trail[bestMatch.trail.length - 1].u,
            bestMatch.v - bestMatch.trail[bestMatch.trail.length - 1].v
          ) >= 2.2
        ) {
          bestMatch.trail = [...bestMatch.trail.slice(-14), { u: bestMatch.u, v: bestMatch.v }];
        }
      } else {
        const sameSideCount = this.players.filter((p) => p.side === side && nowMs - p.lastSeenMs < 2400).length;
        if (sameSideCount < maxPerSide) {
          const id = `p_${this.nextIdCounter++}`;
          const label = `${side === 'near' ? 'N' : 'F'}${sameSideCount + 1}`;
          usedIds.add(id);
          this.players.push({
            id,
            label,
            side,
            u: Math.round(c.u * 10) / 10,
            v: Math.round(c.v * 10) / 10,
            xFt: Number(xFt.toFixed(1)),
            yFt: Number(yFt.toFixed(1)),
            distToNetFt: Number(Math.abs(yFt - NET_Y_FT).toFixed(1)),
            cameraDistFt: camDistFt,
            distanceMovedFt: 0,
            normHeight: c.normHeight,
            footX: c.footX,
            footY: c.footY,
            bbox: c.bbox,
            lastSeenMs: nowMs,
            trail: [{ u: Math.round(c.u * 10) / 10, v: Math.round(c.v * 10) / 10 }],
            speedMps: 0,
            overhead: c.overhead,
            wristsBelowWaist: c.wristsBelowWaist,
            bentOver: c.bentOver,
            poseConf: c.poseConf,
            minWristY: c.minWristY,
            headY: c.headY,
            hipY: c.hipY,
            standingHeight: c.normHeight,
            seenCount: 1,
          });
        }
      }
    }

    // Prune stale tracks (>4s unseen)
    this.players = this.players.filter((p) => nowMs - p.lastSeenMs < 4000);
    // Keep stable readable labels (N1/N2, F1/F2)
    let ni = 1;
    let fi = 1;
    for (const p of this.players) {
      p.label = p.side === 'near' ? `N${ni++}` : `F${fi++}`;
    }
    return this.getPlayers(nowMs);
  }

  /**
   * Checks if a ball pixel (nx: 0..1000, ny: 0..1000) is currently inside a player's
   * hitting zone (waist/shoulder/overhead above their feet).
   * Used for human-like 3D depth anchoring AND distinguishing racket hits from ground bounces!
   */
  findPlayerContact(
    nx: number,
    ny: number,
    cal: CourtCalibration,
    nowMs = Date.now(),
    aspectRatio = 16 / 9
  ): { player: TrackedPlayer; heightFt: number; isElevatedAboveFeet: boolean } | null {
    const active = this.getPlayers(nowMs);
    for (const p of active) {
      const [x1, y1, x2, y2] = p.bbox;
      const bw = Math.max(24, x2 - x1);
      const bh = Math.max(40, y2 - y1);
      // Tighter racket reach so diagonal ground bounces near players' silhouettes aren't canceled as racket hits
      const inX = nx >= x1 - bw * 0.38 && nx <= x2 + bw * 0.38;
      const inY = ny >= y1 - bh * 0.32 && ny <= y2 + 12;
      if (!inX || !inY) continue;

      const normYPerFt = Math.max(0.008, this.getNormYPerFoot(cal, p.u, p.v, aspectRatio));
      const heightNorm = Math.max(0, p.footY - ny / 1000);
      const heightFt = clamp(heightNorm / normYPerFt, 0, 14);
      // Strictly above knee/waist height (> 35% of player height above feet & >= 2.2 ft) => racket hit/volley, NOT ground bounce!
      const isElevatedAboveFeet = ny < y2 - bh * 0.35 && heightFt >= 2.2;
      return { player: p, heightFt: Number(heightFt.toFixed(1)), isElevatedAboveFeet };
    }
    return null;
  }

  /**
   * Human-style 3D depth un-projection for a flying ball at (fx: 0..1, fy: 0..1):
   * Instead of naively projecting a 12-foot-high lob through the ground plane (which makes it
   * spike off behind the far baseline!), we anchor its depth using:
   * - Active player contact depth (when struck/served by a player)
   * - Smooth 3D height above the ground shadow along the calibrated vertical scale `normYPerFoot`
   * Returns exact ground-shadow (u, v), real-world height `heightFt`, and `cameraDistFt`.
   */
  estimateBall3D(
    fx: number,
    fy: number,
    cal: CourtCalibration,
    lastAnchor: { u: number; v: number; ts: number } | null,
    nowMs: number,
    aspectRatio = 16 / 9
  ): {
    u: number;
    v: number;
    heightFt: number;
    cameraDistFt: number;
    nearestPlayerDistFt: number | null;
    hitPlayer: TrackedPlayer | null;
  } {
    const H = cal.homography;
    const rawProj = H ? applyHomography(H, fx, fy) : null;
    const rawU = rawProj ? clamp(rawProj.u, -25, 125) : 50;
    const rawV = rawProj ? clamp(rawProj.v, -25, 125) : 50;

    // 1. Check if ball is elevated in a player's hitting zone -> anchor depth directly to that player (never hijack low ground bounces!)
    const contact = this.findPlayerContact(fx * 1000, fy * 1000, cal, nowMs, aspectRatio);
    if (contact && contact.isElevatedAboveFeet) {
      const p = contact.player;
      const camDist = estimateCameraDistanceFt(cal, p.u, p.v, aspectRatio);
      return {
        u: p.u,
        v: p.v,
        heightFt: contact.heightFt,
        cameraDistFt: camDist,
        nearestPlayerDistFt: 0,
        hitPlayer: p,
      };
    }

    // 2. If ball is visibly ABOVE the far baseline (fy < farY - 0.02), raw ground-plane projection
    // shoots behind the far baseline (`rawV < 0`) due to monocular height parallax!
    // Un-project vertically downward onto the court plane using our human-calibrated vertical scale
    // and smooth continuity from the last ground/hit anchor!
    let u = rawU;
    let v = rawV;
    let heightFt = 0;

    if (H && (fy < cal.farY - 0.015 || rawV < -8)) {
      const refV = lastAnchor && nowMs - lastAnchor.ts < 1400 ? clamp(lastAnchor.v, 5, 95) : 50;
      const refU = lastAnchor && nowMs - lastAnchor.ts < 1400 ? clamp(lastAnchor.u, 5, 95) : 50;
      // Find the ground point directly vertically beneath (fx, fy) that stays closest to our court flight path
      let bestDrop = 0;
      let bestU = refU;
      let bestV = refV;
      let bestCost = 1e9;
      for (let drop = 0.03; drop <= 0.44; drop += 0.025) {
        const gy = fy + drop;
        if (gy > 0.98) break;
        const cand = applyHomography(H, fx, gy);
        if (!cand || cand.u < -12 || cand.u > 112 || cand.v < -4 || cand.v > 106) continue;
        // Prefer physically realistic height (2..18 ft) & continuity from last court anchor
        const nyPerFt = this.getNormYPerFoot(cal, cand.u, cand.v, aspectRatio);
        const hFt = drop / Math.max(0.008, nyPerFt);
        if (hFt > 26) continue;
        const anchorDist = Math.hypot((cand.u - refU) * 0.36, (cand.v - refV) * 0.78);
        const cost = anchorDist + hFt * 0.45;
        if (cost < bestCost) {
          bestCost = cost;
          bestDrop = drop;
          bestU = cand.u;
          bestV = cand.v;
        }
      }
      if (bestDrop > 0) {
        u = clamp(bestU, -15, 115);
        v = clamp(bestV, -10, 110);
        const nyPerFt = this.getNormYPerFoot(cal, u, v, aspectRatio);
        heightFt = Number(clamp(bestDrop / Math.max(0.008, nyPerFt), 0.5, 26).toFixed(1));
      }
    } else if (H) {
      // Ball is below far baseline on screen: estimate modest flight height from elevation above net/ground
      const nyPerFt = this.getNormYPerFoot(cal, u, v, aspectRatio);
      const roughLift = Math.max(0, (cal.nearY - fy) * 0.08);
      heightFt = Number(clamp(roughLift / Math.max(0.01, nyPerFt), 0, 12).toFixed(1));
    }

    // Compute exact horizontal distance (feet) from ball's ground shadow to the nearest player
    const activePlayers = this.getPlayers(nowMs);
    let nearestPlayerDistFt: number | null = null;
    if (activePlayers.length > 0) {
      const bFt = courtUvToFeet(u, v);
      let minD = 1e9;
      for (const p of activePlayers) {
        const d = Math.hypot(bFt.xFt - p.xFt, bFt.yFt - p.yFt);
        if (d < minD) minD = d;
      }
      nearestPlayerDistFt = Number(minD.toFixed(1));
    }

    return {
      u: Math.round(u * 10) / 10,
      v: Math.round(v * 10) / 10,
      heightFt,
      cameraDistFt: estimateCameraDistanceFt(cal, u, v, aspectRatio),
      nearestPlayerDistFt,
      hitPlayer: null,
    };
  }
}

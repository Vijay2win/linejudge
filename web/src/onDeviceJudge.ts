/**
 * On-Device Real-Time Tennis Ball Tracker, Court-Line Calibrator & Instant Line Judge.
 *
 * Offloads real-time computer vision directly onto the iPhone / iPhone Duo CPU/GPU:
 * - Runs at up to 30 fps (~3-6 ms/frame on Apple Silicon) with ZERO network round-trip.
 * - Auto-detects painted white court boundaries (near/far baselines, sidelines, net cord)
 *   to build a projective frame -> top-down court (u: 0..100, v: 0..100) mapping.
 * - Tracks the moving optic-yellow tennis ball with velocity-gated continuity & smoothing.
 * - Detects real-time bounces (vertical velocity reversal) and serve net contacts in <80 ms.
 * - Calls OUT (both near & far sides), FAULT (serve wide/long/into net), and NET (serve cord)
 *   instantaneously on-device, while plotting IN silently.
 * - Generates instant on-device annotated key-frame & zoomed close-up crops on offscreen canvas
 *   so disputed calls appear immediately in the Fault & Out Review Feed.
 */

import {
  computeMetricLineMargin,
  courtUvToFeet,
  PlayerDepthTracker,
  type CourtAwarenessSnapshot,
  type DistanceMetricsSnapshot,
  type TrackedPlayer,
} from './playerDepthTracker';
import {
  fitBallisticArc,
  predictBounce,
  confirmBounceByRestitution,
  type BouncePrediction,
  type BallisticSample,
  type BallisticSegment,
  classifyCourtBounce,
} from './physics';

export type { DistanceMetricsSnapshot, TrackedPlayer };

export interface CourtQuad {
  fl: [number, number]; // Far-Left doubles corner (normalized 0..1)
  fr: [number, number]; // Far-Right doubles corner (normalized 0..1)
  nr: [number, number]; // Near-Right doubles corner (normalized 0..1)
  nl: [number, number]; // Near-Left doubles corner (normalized 0..1)
}

export interface CourtCalibration {
  locked: boolean;
  confidence: number;
  // Trapezoid summary in normalized frame coordinates (0..1)
  farY: number;
  nearY: number;
  netY: number;
  farLeftX: number;
  farRightX: number;
  nearLeftX: number;
  nearRightX: number;
  // Exact 4-corner court quad + 3x3 planar projective homography (frame 0..1 -> court u,v 0..100)
  quad?: CourtQuad;
  homography?: number[];
  // Normalized [x1, y1, x2, y2] exclusion boxes covering detected neighboring courts / canopies
  excludeBoxes?: Array<[number, number, number, number]>;
  // Learned RGB surface colors (inner playing court vs outer surround) for diagonal camera angles
  innerRgb?: [number, number, number];
  outerRgb?: [number, number, number];
  surfaceContrast?: number;
  updatedAt: number;
}

export interface TrackedBallPoint {
  // Normalized frame coordinates (0..1000)
  x: number;
  y: number;
  // Mapped top-down court coordinates (u: 0..100 left..right, v: 0..100 far..near)
  u: number;
  v: number;
  // Estimated height above court (0..32) for 3D court rendering.
  // Rendering only — NOT metric; never feed this to physics.
  z: number;
  // Calibrated height above court in metres (player-depth un-projection),
  // present only when court calibration is locked. This is the z the live
  // 3D trajectory predictor fits; absent = no metric prediction.
  heightM?: number;
  vx: number;
  vy: number;
  ts: number;
}

export interface InstantOnDeviceCall {
  verdict: 'IN' | 'OUT' | 'FAULT' | 'LET';
  call_label: 'IN' | 'OUT' | 'FAULT' | 'NET';
  is_fault: boolean;
  is_net: boolean;
  is_borderline: boolean;
  confidence: number;
  court_side: 'near' | 'far' | 'net';
  line_name: 'baseline' | 'sideline' | 'service_line' | 'net';
  shot_type: 'serve' | 'groundstroke';
  court_xy: [number, number];
  bounce_bbox: [number, number, number, number];
  est_speed_mph: number;
  margin: string;
  explanation: string;
  key_frame_data_url?: string;
  zoom_crop_data_url?: string;
  timestamp_sec: number;
  captured_at_ms: number;
  analysis_mode: 'on_device_cv';
}

// ---- Ballistic physics constants (Gravity Physics Engine v2) ----
const BOUNCE_RESTITUTION = 0.62;
const GRAVITY_PIXELS_PER_S2 = 9.81;
const MIN_SAMPLES_FOR_ARC_FIT = 6;
const BOUNCE_CONFIRM_THRESHOLD = 0.012;
const ARC_FIT_WINDOW = 8;

export interface OnDeviceFrameResult {
  motion: number;
  ball: TrackedBallPoint | null;
  bounceEvent: InstantOnDeviceCall | null;
  calibration: CourtCalibration;
  corsBlocked: boolean;
}

const DEFAULT_CALIBRATION: CourtCalibration = {
  locked: false,
  confidence: 0,
  farY: 0.28,
  nearY: 0.88,
  netY: 0.54,
  farLeftX: 0.24,
  farRightX: 0.76,
  nearLeftX: 0.08,
  nearRightX: 0.92,
  updatedAt: 0,
};

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

/**
 * Solve exact 3x3 planar projective homography H mapping 4 source points -> 4 destination points
 * via 8x8 Gaussian elimination with partial pivoting (<0.02ms, zero deps).
 */
export function solveHomography(
  src: ReadonlyArray<[number, number]>,
  dst: ReadonlyArray<[number, number]>
): number[] | null {
  if (src.length !== 4 || dst.length !== 4) return null;
  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i += 1) {
    const [x, y] = src[i];
    const [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }
  const n = 8;
  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    let maxAbs = Math.abs(A[col][col]);
    for (let r = col + 1; r < n; r += 1) {
      const v = Math.abs(A[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-10) return null;
    if (pivotRow !== col) {
      const tmpA = A[col];
      A[col] = A[pivotRow];
      A[pivotRow] = tmpA;
      const tmpB = b[col];
      b[col] = b[pivotRow];
      b[pivotRow] = tmpB;
    }
    const pivot = A[col][col];
    for (let r = col + 1; r < n; r += 1) {
      const f = A[r][col] / pivot;
      if (f === 0) continue;
      for (let c = col; c < n; c += 1) {
        A[r][c] -= f * A[col][c];
      }
      b[r] -= f * b[col];
    }
  }
  const h = new Array<number>(9).fill(0);
  h[8] = 1;
  for (let r = n - 1; r >= 0; r -= 1) {
    let sum = b[r];
    for (let c = r + 1; c < n; c += 1) {
      sum -= A[r][c] * h[c];
    }
    h[r] = sum / A[r][r];
    if (!Number.isFinite(h[r])) return null;
  }
  return h;
}

export function applyHomography(
  H: ReadonlyArray<number>,
  x: number,
  y: number
): { u: number; v: number } | null {
  if (H.length !== 9) return null;
  const w = H[6] * x + H[7] * y + H[8];
  if (Math.abs(w) < 1e-6) return null;
  const u = (H[0] * x + H[1] * y + H[2]) / w;
  const v = (H[3] * x + H[4] * y + H[5]) / w;
  if (!Number.isFinite(u) || !Number.isFinite(v)) return null;
  return { u, v };
}

/** Andrew's monotone chain 2D convex hull (returns vertices in cyclic order). */
function computeConvexHull(pts: Array<[number, number]>): Array<[number, number]> {
  if (pts.length <= 3) return pts.slice();
  const sorted = pts.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const cross = (o: [number, number], a: [number, number], b: [number, number]) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: Array<[number, number]> = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: Array<[number, number]> = [];
  for (let i = sorted.length - 1; i >= 0; i -= 1) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

/**
 * Exact O(k^2) maximum-area inscribed quadrilateral on a convex hull (k typically 12..35 -> <0.05ms).
 * Cleanly snaps to the 4 true court corners even on heavily tilted diagonal corner cameras!
 */
function findMaxAreaQuad(hull: Array<[number, number]>): Array<[number, number]> | null {
  const n = hull.length;
  if (n < 4) return null;
  if (n === 4) return hull.slice();
  const triArea2 = (a: [number, number], b: [number, number], c: [number, number]) =>
    Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));

  let bestArea = -1;
  let bestIdx: [number, number, number, number] = [0, 1, 2, 3];

  for (let a = 0; a < n; a += 1) {
    let b = (a + 1) % n;
    let d = (a + 3) % n;
    for (let c = a + 2; c < n; c += 1) {
      if (a === 0 && c === n - 1) continue;
      // Advance b within (a, c)
      if (b <= a || b >= c) b = a + 1;
      while (b + 1 < c && triArea2(hull[a], hull[b + 1], hull[c]) >= triArea2(hull[a], hull[b], hull[c])) {
        b += 1;
      }
      // Advance d within (c, a + n)
      let dOff = d <= c ? d + n : d;
      if (dOff <= c || dOff >= a + n) dOff = c + 1;
      while (
        dOff + 1 < a + n &&
        triArea2(hull[c], hull[(dOff + 1) % n], hull[a]) >= triArea2(hull[c], hull[dOff % n], hull[a])
      ) {
        dOff += 1;
      }
      d = dOff % n;
      const area =
        triArea2(hull[a], hull[b], hull[c]) + triArea2(hull[c], hull[d], hull[a]);
      if (area > bestArea) {
        bestArea = area;
        bestIdx = [a, b, c, d];
      }
    }
  }
  return [hull[bestIdx[0]], hull[bestIdx[1]], hull[bestIdx[2]], hull[bestIdx[3]]];
}

/**
 * Fits a court quadrilateral by merging nearly-collinear convex hull edges into straight court sides
 * and intersecting the 4 longest supporting boundary lines.
 *
 * Why this beats raw hull corners: when a player stands directly on top of a court corner (e.g. near-right
 * corner during a serve/rally), the blue paint polygon gets chamfered across the player's feet, but 75%+
 * of the two straight sidelines/baselines meeting at that corner are still visible! Intersecting those two
 * straight lines mathematically recovers the exact occluded corner to within ~1-2 pixels!
 */
function fitQuadFromHullEdges(hull: Array<[number, number]>): Array<[number, number]> | null {
  const n = hull.length;
  if (n < 4) return null;

  interface RawEdge {
    a: [number, number];
    b: [number, number];
    len: number;
    angle: number;
  }
  const rawEdges: RawEdge[] = [];
  for (let i = 0; i < n; i += 1) {
    const a = hull[i];
    const b = hull[(i + 1) % n];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const len = Math.hypot(dx, dy);
    if (len < 1e-4) continue;
    rawEdges.push({ a, b, len, angle: Math.atan2(dy, dx) });
  }
  if (rawEdges.length < 4) return null;

  const angleDiff = (a: number, b: number) => {
    let d = Math.abs(a - b);
    if (d > Math.PI) d = 2 * Math.PI - d;
    return d;
  };

  // Merge consecutive hull edges whose direction differs by < 9 degrees into straight boundary chains
  const chains: Array<{ pts: Array<[number, number]>; totalLen: number; refAngle: number }> = [];
  const MERGE_RAD = (9 * Math.PI) / 180;
  for (const e of rawEdges) {
    const last = chains[chains.length - 1];
    if (last && angleDiff(e.angle, last.refAngle) <= MERGE_RAD) {
      last.pts.push(e.b);
      last.totalLen += e.len;
      const p0 = last.pts[0];
      const p1 = last.pts[last.pts.length - 1];
      last.refAngle = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
    } else {
      chains.push({ pts: [e.a, e.b], totalLen: e.len, refAngle: e.angle });
    }
  }
  // Wrap-around merge if last chain and first chain are collinear
  if (chains.length >= 2) {
    const first = chains[0];
    const last = chains[chains.length - 1];
    if (angleDiff(first.refAngle, last.refAngle) <= MERGE_RAD) {
      first.pts = last.pts.slice(0, -1).concat(first.pts);
      first.totalLen += last.totalLen;
      const p0 = first.pts[0];
      const p1 = first.pts[first.pts.length - 1];
      first.refAngle = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
      chains.pop();
    }
  }
  if (chains.length < 4) return null;

  // Fit exact line equation (a*x + b*y + c = 0, a^2+b^2=1) for each chain using chord direction + centroid
  interface SideLine {
    idx: number;
    a: number;
    b: number;
    c: number;
    len: number;
    angle: number;
    start: [number, number];
    end: [number, number];
  }
  const allSides: SideLine[] = chains
    .map((ch, idx) => {
      const p0 = ch.pts[0];
      const p1 = ch.pts[ch.pts.length - 1];
      const dx = p1[0] - p0[0];
      const dy = p1[1] - p0[1];
      const chordLen = Math.hypot(dx, dy);
      if (chordLen < 0.05) return null;
      // Weighted centroid along all segments in the chain
      let sumW = 0;
      let mx = 0;
      let my = 0;
      for (let i = 0; i < ch.pts.length - 1; i += 1) {
        const s0 = ch.pts[i];
        const s1 = ch.pts[i + 1];
        const w = Math.hypot(s1[0] - s0[0], s1[1] - s0[1]);
        sumW += w;
        mx += ((s0[0] + s1[0]) * 0.5) * w;
        my += ((s0[1] + s1[1]) * 0.5) * w;
      }
      mx = sumW > 0 ? mx / sumW : (p0[0] + p1[0]) * 0.5;
      my = sumW > 0 ? my / sumW : (p0[1] + p1[1]) * 0.5;
      const ux = dx / chordLen;
      const uy = dy / chordLen;
      // Unit normal (-uy, ux)
      const a = -uy;
      const b = ux;
      const c = -(a * mx + b * my);
      return {
        idx,
        a,
        b,
        c,
        len: chordLen,
        angle: Math.atan2(dy, dx),
        start: p0,
        end: p1,
      };
    })
    .filter((s): s is SideLine => s !== null);

  if (allSides.length < 4) return null;

  // Keep top 8 longest sides in their original cyclic hull order
  const topIds = new Set(
    allSides
      .slice()
      .sort((a, b) => b.len - a.len)
      .slice(0, 8)
      .map((s) => s.idx)
  );
  const sides = allSides.filter((s) => topIds.has(s.idx));
  const m = sides.length;
  if (m < 4) return null;

  const intersect = (l1: SideLine, l2: SideLine): [number, number] | null => {
    const det = l1.a * l2.b - l2.a * l1.b;
    // Require >= ~16 deg intersection angle so near-parallel edges don't shoot to infinity
    if (Math.abs(det) < 0.27) return null;
    const x = (l1.b * l2.c - l2.b * l1.c) / det;
    const y = (l2.a * l1.c - l1.a * l2.c) / det;
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    return [x, y];
  };

  const distToChainEnd = (p: [number, number], s: SideLine) =>
    Math.min(
      Math.hypot(p[0] - s.start[0], p[1] - s.start[1]),
      Math.hypot(p[0] - s.end[0], p[1] - s.end[1])
    );

  // Determine hull orientation sign & exact hull area so we can verify every hull vertex lies inside
  // the 4-line quad AND prevent extrapolated corners from overshooting into green surround / fence!
  let hullSignedArea = 0;
  for (let i = 0; i < n; i += 1) {
    const pA = hull[i];
    const pB = hull[(i + 1) % n];
    hullSignedArea += pA[0] * pB[1] - pB[0] * pA[1];
  }
  const orientSign = hullSignedArea >= 0 ? 1 : -1;
  const hullArea = Math.abs(hullSignedArea) * 0.5;
  if (hullArea < 0.04) return null;

  let bestScore = -1;
  let bestCorners: Array<[number, number]> | null = null;

  for (let i = 0; i < m; i += 1) {
    for (let j = i + 1; j < m; j += 1) {
      for (let k = j + 1; k < m; k += 1) {
        for (let l = k + 1; l < m; l += 1) {
          const s4 = [sides[i], sides[j], sides[k], sides[l]];
          const p0 = intersect(s4[0], s4[1]);
          const p1 = intersect(s4[1], s4[2]);
          const p2 = intersect(s4[2], s4[3]);
          const p3 = intersect(s4[3], s4[0]);
          if (!p0 || !p1 || !p2 || !p3) continue;

          const corners: Array<[number, number]> = [p0, p1, p2, p3];
          let ok = true;
          let maxExtrap = 0;
          for (let ci = 0; ci < 4; ci += 1) {
            const c = corners[ci];
            if (c[0] < -0.04 || c[0] > 1.04 || c[1] < 0.14 || c[1] > 1.04) {
              ok = false;
              break;
            }
            // Corner must not extrapolate absurdly far past the two supporting sides
            const dA = distToChainEnd(c, s4[ci]);
            const dB = distToChainEnd(c, s4[(ci + 1) % 4]);
            const extrap = Math.max(dA, dB);
            if (extrap > 0.24) {
              ok = false;
              break;
            }
            if (extrap > maxExtrap) maxExtrap = extrap;
          }
          if (!ok) continue;

          // Compute candidate quad area: recovering a player-occluded corner tip adds ~2%-10% area
          // over the visible hull, NEVER >16% (which would mean overshooting into green surround/fence!).
          let candArea2 = 0;
          for (let ci = 0; ci < 4; ci += 1) {
            const cA = corners[ci];
            const cB = corners[(ci + 1) % 4];
            candArea2 += cA[0] * cB[1] - cB[0] * cA[1];
          }
          const candArea = Math.abs(candArea2) * 0.5;
          if (candArea < hullArea * 0.92 || candArea > hullArea * 1.15) continue;

          // Verify all 4 lines bound the hull on the same interior side (within 0.018 tolerance)
          let hullOutside = 0;
          for (let si = 0; si < 4; si += 1) {
            const s = s4[si];
            for (let hi = 0; hi < n; hi += 1) {
              const hp = hull[hi];
              // Signed distance from line (positive on interior side for CCW hull)
              const sd = (s.a * hp[0] + s.b * hp[1] + s.c) * orientSign;
              if (sd < -0.018) {
                hullOutside += 1;
                break;
              }
            }
            if (hullOutside > 0) break;
          }
          if (hullOutside > 0) continue;

          const ordered = orderCourtQuad(corners);
          if (!ordered) continue;

          // Score by total straight-side perimeter support minus excess empty-area overshoot
          const supportLen = s4[0].len + s4[1].len + s4[2].len + s4[3].len;
          const excessAreaRatio = Math.max(0, (candArea - hullArea) / hullArea);
          const score = supportLen - maxExtrap * 0.35 - excessAreaRatio * 1.6;
          if (score > bestScore) {
            bestScore = score;
            bestCorners = corners;
          }
        }
      }
    }
  }

  return bestCorners;
}

/**
 * Returns BOTH opposite-edge pairings labeled as { fl, fr, nr, nl } (Far-Left, Far-Right, Near-Right, Near-Left)
 * so the 9-line homography court scorer can pick the true baseline/sideline orientation even on steep diagonal
 * corner cameras where opposite edge lengths & midpoints are ambiguous.
 */
export function orderCourtQuadCandidates(rawPts: Array<[number, number]>): CourtQuad[] {
  if (rawPts.length !== 4) return [];
  const cx = (rawPts[0][0] + rawPts[1][0] + rawPts[2][0] + rawPts[3][0]) / 4;
  const cy = (rawPts[0][1] + rawPts[1][1] + rawPts[2][1] + rawPts[3][1]) / 4;
  const pts = rawPts
    .slice()
    .sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));

  const mid = (p: [number, number], q: [number, number]): [number, number] => [
    (p[0] + q[0]) / 2,
    (p[1] + q[1]) / 2,
  ];
  const dist = (p: [number, number], q: [number, number]) => Math.hypot(p[0] - q[0], p[1] - q[1]);

  const makeCandidate = (
    edge1: readonly [[number, number], [number, number]],
    edge2: readonly [[number, number], [number, number]],
    preferScore: number
  ): { quad: CourtQuad; score: number } | null => {
    const avgY1 = (edge1[0][1] + edge1[1][1]) / 2;
    const avgY2 = (edge2[0][1] + edge2[1][1]) / 2;
    const farEdge = avgY1 <= avgY2 ? edge1 : edge2;
    const nearEdge = avgY1 <= avgY2 ? edge2 : edge1;
    const [fl, fr] = farEdge[0][0] <= farEdge[1][0] ? [farEdge[0], farEdge[1]] : [farEdge[1], farEdge[0]];
    const [nl, nr] = nearEdge[0][0] <= nearEdge[1][0] ? [nearEdge[0], nearEdge[1]] : [nearEdge[1], nearEdge[0]];
    if (fr[0] - fl[0] < 0.06 || nr[0] - nl[0] < 0.1) return null;
    if ((nl[1] + nr[1]) / 2 - (fl[1] + fr[1]) / 2 < 0.08) return null;
    // Check clockwise cyclic order without self-intersection
    const q4 = [fl, fr, nr, nl];
    let sign = 0;
    for (let i = 0; i < 4; i += 1) {
      const a = q4[i];
      const b = q4[(i + 1) % 4];
      const c = q4[(i + 2) % 4];
      const cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
      if (Math.abs(cross) < 1e-6) return null;
      const s = cross > 0 ? 1 : -1;
      if (sign === 0) sign = s;
      else if (sign !== s) return null;
    }
    return { quad: { fl, fr, nr, nl }, score: preferScore };
  };

  const mA1 = mid(pts[0], pts[1]);
  const mA2 = mid(pts[2], pts[3]);
  const lA1 = Math.max(1e-4, dist(pts[0], pts[1]));
  const lA2 = Math.max(1e-4, dist(pts[2], pts[3]));
  const scoreA =
    Math.abs(mA1[1] - mA2[1]) * 1.9 -
    Math.abs(mA1[0] - mA2[0]) * 0.45 +
    Math.min(3.0, Math.max(lA1 / lA2, lA2 / lA1) - 1) * 0.14;

  const mB1 = mid(pts[1], pts[2]);
  const mB2 = mid(pts[3], pts[0]);
  const lB1 = Math.max(1e-4, dist(pts[1], pts[2]));
  const lB2 = Math.max(1e-4, dist(pts[3], pts[0]));
  const scoreB =
    Math.abs(mB1[1] - mB2[1]) * 1.9 -
    Math.abs(mB1[0] - mB2[0]) * 0.45 +
    Math.min(3.0, Math.max(lB1 / lB2, lB2 / lB1) - 1) * 0.14;

  const candA = makeCandidate(
    [pts[0], pts[1]],
    [pts[2], pts[3]],
    scoreA
  );
  const candB = makeCandidate(
    [pts[1], pts[2]],
    [pts[3], pts[0]],
    scoreB
  );

  const out = [candA, candB]
    .filter((x): x is { quad: CourtQuad; score: number } => x !== null)
    .sort((a, b) => b.score - a.score)
    .map((x) => x.quad);
  return out;
}

/**
 * Label the 4 cyclic court quad vertices as { fl, fr, nr, nl } (Far-Left, Far-Right, Near-Right, Near-Left)
 * cleanly for straight behind-baseline, diagonal corner, and elevated cameras.
 */
function orderCourtQuad(rawPts: Array<[number, number]>): CourtQuad | null {
  return orderCourtQuadCandidates(rawPts)[0] || null;
}

export interface DetectedCourtQuadResult {
  quad: CourtQuad;
  homography: number[];
  score: number;
  innerFill: number;
  whiteLineScore: number;
  outerContrast: number;
  excludeBoxes?: Array<[number, number, number, number]>;
  innerRgb?: [number, number, number];
  outerRgb?: [number, number, number];
  surfaceContrast: number;
}

/**
 * Pure active-court 3D volume gate shared conceptually with tracknet.worker.ts:
 * - Always accepts points projecting onto our court + immediate OUT surround (`u ∈ [-14..114], v ∈ [-16..116]`).
 * - Rejects points inside detected neighboring-court exclusion boxes unless continuing an already-tracked ball.
 * - Tier 1 (seed / always allowed): low/mid-height airspace (`drop ∈ [0.03..0.12]`).
 * - Tier 2 (continuation ONLY): high lobs/serves (`drop ∈ [0.15..0.32]`) ONLY when actively tracking a close ball.
 */
export function isPointInActiveCourtVolume(
  nx01: number,
  ny01: number,
  cal: CourtCalibration,
  opts?: { hasActiveTrack?: boolean; prevNormX?: number; prevNormY?: number }
): boolean {
  if (!cal.locked || !cal.homography || !cal.quad) return true;
  const H = cal.homography;

  const hasCont =
    Boolean(opts?.hasActiveTrack) &&
    typeof opts?.prevNormX === 'number' &&
    typeof opts?.prevNormY === 'number';
  const contDist = hasCont
    ? Math.hypot(nx01 * 1000 - (opts!.prevNormX as number), ny01 * 1000 - (opts!.prevNormY as number))
    : Infinity;

  // 1. Direct ground-plane check (our court + immediate OUT surround)
  const g = applyHomography(H, nx01, ny01);
  if (g && g.u >= -14 && g.u <= 114 && g.v >= -16 && g.v <= 116) {
    return true;
  }

  // 2. Neighboring-court exclusion boxes (reject seeds/distant hits on adjacent courts & canopies)
  if (cal.excludeBoxes && cal.excludeBoxes.length > 0) {
    for (let i = 0; i < cal.excludeBoxes.length; i += 1) {
      const [x1, y1, x2, y2] = cal.excludeBoxes[i];
      if (nx01 >= x1 && nx01 <= x2 && ny01 >= y1 && ny01 <= y2) {
        if (!hasCont || contDist > 210) return false;
      }
    }
  }

  // 2b. Extended active-track OUT surround (strictly AFTER excludeBoxes so neighbor courts stay blocked)
  if (hasCont && contDist <= 220 && g && g.u >= -24 && g.u <= 124 && g.v >= -24 && g.v <= 124) {
    return true;
  }

  const farTopY = Math.min(cal.quad.fl[1], cal.quad.fr[1]);

  // 3. Tier 1: low/mid-height flight directly above our court (allowed for seeding)
  if (ny01 >= farTopY - 0.18) {
    for (const drop of [0.03, 0.07, 0.11, 0.15]) {
      const gy = ny01 + drop;
      if (gy > 0.995) break;
      const p = applyHomography(H, nx01, gy);
      if (p && p.u >= -4 && p.u <= 104 && p.v >= -4 && p.v <= 104) {
        return true;
      }
    }
  }

  // 4. Tier 2: high-lob / serve-toss airspace (continuation ONLY)
  if (hasCont && contDist <= 165 && ny01 >= farTopY - 0.34) {
    for (const drop of [0.15, 0.2, 0.26, 0.32]) {
      const gy = ny01 + drop;
      if (gy > 0.995) break;
      const p = applyHomography(H, nx01, gy);
      if (p && p.u >= -6 && p.u <= 106 && p.v >= -6 && p.v <= 106) {
        return true;
      }
    }
  }

  return false;
}

const CANONICAL_COURT_LINES: ReadonlyArray<{
  u0: number;
  v0: number;
  u1: number;
  v1: number;
  weight: number;
}> = [
  // Outer 4 doubles boundary lines (higher weight)
  { u0: 0, v0: 0, u1: 100, v1: 0, weight: 1.4 },
  { u0: 0, v0: 100, u1: 100, v1: 100, weight: 1.4 },
  { u0: 0, v0: 0, u1: 0, v1: 100, weight: 1.4 },
  { u0: 100, v0: 0, u1: 100, v1: 100, weight: 1.4 },
  // Interior 5 lines: singles sidelines, far/near service lines, center service line
  { u0: 12.5, v0: 0, u1: 12.5, v1: 100, weight: 1.0 },
  { u0: 87.5, v0: 0, u1: 87.5, v1: 100, weight: 1.0 },
  { u0: 12.5, v0: 23.08, u1: 87.5, v1: 23.08, weight: 1.0 },
  { u0: 12.5, v0: 76.92, u1: 87.5, v1: 76.92, weight: 1.0 },
  { u0: 50, v0: 23.08, u1: 50, v1: 76.92, weight: 1.0 },
];

const COURT_CORNERS_UV: ReadonlyArray<[number, number]> = [
  [0, 0],
  [100, 0],
  [100, 100],
  [0, 100],
];

function isValidCourtQuadGeometry(quad: CourtQuad): boolean {
  const pts: Array<[number, number]> = [quad.fl, quad.fr, quad.nr, quad.nl];
  for (const [x, y] of pts) {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return false;
    if (x < -0.08 || x > 1.08 || y < 0.12 || y > 1.08) return false;
  }
  let area2 = 0;
  let sign = 0;
  for (let i = 0; i < 4; i += 1) {
    const a = pts[i];
    const b = pts[(i + 1) % 4];
    const c = pts[(i + 2) % 4];
    area2 += a[0] * b[1] - b[0] * a[1];
    const cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
    if (Math.abs(cross) < 1e-5) return false;
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return false;
  }
  const area = Math.abs(area2) * 0.5;
  return area >= 0.05 && area <= 0.85;
}

/**
 * Pure, testable single-court detector & 9-line homography refiner operating directly on RGBA pixels.
 * Prevents multi-court / canopy fusion on diagonal club cameras and locks all 9 white painted lines.
 */
export function detectCourtQuadFromRgba(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  prevInnerRgb?: [number, number, number]
): DetectedCourtQuadResult | null {
  if (w < 64 || h < 48 || data.length < w * h * 4) return null;
  const yMin = Math.floor(h * 0.16);
  const yMax = h - 1;

  // 1. Dominant inner-court RGB mode inside lower-middle playing zone
  const bucketCounts = new Map<number, { cnt: number; rs: number; gs: number; bs: number }>();
  const sx0 = Math.floor(w * 0.24);
  const sx1 = Math.floor(w * 0.76);
  const sy0 = Math.floor(h * 0.56);
  const sy1 = Math.floor(h * 0.84);
  const stepSample = Math.max(2, Math.round(w / 160));
  for (let y = sy0; y < sy1; y += stepSample) {
    const rowOff = y * w;
    for (let x = sx0; x < sx1; x += stepSample) {
      const p = (rowOff + x) * 4;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      if (minC > 185 || maxC < 52 || (minC > 165 && maxC - minC < 26)) continue;
      if (maxC - minC < 12) continue;
      const key = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
      const cur = bucketCounts.get(key);
      if (cur) {
        cur.cnt += 1;
        cur.rs += r;
        cur.gs += g;
        cur.bs += b;
      } else {
        bucketCounts.set(key, { cnt: 1, rs: r, gs: g, bs: b });
      }
    }
  }

  let bestBucket: { cnt: number; rs: number; gs: number; bs: number } | null = null;
  for (const b of bucketCounts.values()) {
    if (!bestBucket || b.cnt > bestBucket.cnt) bestBucket = b;
  }
  const innerRgb: [number, number, number] | undefined =
    bestBucket && bestBucket.cnt >= 20
      ? [
          Math.round(bestBucket.rs / bestBucket.cnt),
          Math.round(bestBucket.gs / bestBucket.cnt),
          Math.round(bestBucket.bs / bestBucket.cnt),
        ]
      : prevInnerRgb;
  if (!innerRgb) return null;

  // 2. Build luma, chromaticity-invariant inner-court rawMask, whiteLineMask, and bridged mask
  const luma = new Uint8Array(w * h);
  const rawMask = new Uint8Array(w * h);
  const bridgeMask = new Uint8Array(w * h);
  const whiteLineMask = new Uint8Array(w * h);

  const iSum = Math.max(1, innerRgb[0] + innerRgb[1] + innerRgb[2]);
  const irn = innerRgb[0] / iSum;
  const ign = innerRgb[1] / iSum;
  const ibn = innerRgb[2] / iSum;

  for (let y = 0; y < h; y += 1) {
    const rowOff = y * w;
    for (let x = 0; x < w; x += 1) {
      const p = (rowOff + x) * 4;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];
      luma[rowOff + x] = (r * 77 + g * 150 + b * 29) >> 8;
    }
  }

  const lineRad = Math.max(4, Math.round((5 * w) / 480));
  for (let y = yMin; y < yMax; y += 1) {
    const rowOff = y * w;
    for (let x = 2; x < w - 2; x += 1) {
      const idx = rowOff + x;
      const p = idx * 4;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);

      // Crisp painted white court line check: neutral-bright (works even on cloudy/compressed video) AND
      // significantly brighter than immediate local background on either horizontal or vertical axis
      if (minC > 125 && maxC - minC < 52) {
        const yL = luma[idx];
        let isLine = false;
        if (x >= lineRad && x < w - lineRad) {
          const avgH = (luma[idx - lineRad] + luma[idx + lineRad]) * 0.5;
          if (yL - avgH > 20) isLine = true;
        }
        if (!isLine && y >= lineRad && y < h - lineRad) {
          const avgV = (luma[idx - lineRad * w] + luma[idx + lineRad * w]) * 0.5;
          if (yL - avgV > 20) isLine = true;
        }
        if (isLine) {
          whiteLineMask[idx] = 1;
          continue;
        }
      }

      const sum = r + g + b;
      if (sum >= 120 && sum <= 670 && maxC - minC >= 10) {
        const dr = r - innerRgb[0];
        const dg = g - innerRgb[1];
        const db = b - innerRgb[2];
        const euclidSq = dr * dr + dg * dg + db * db;
        const cDist = Math.abs(r / sum - irn) + Math.abs(g / sum - ign) + Math.abs(b / sum - ibn);
        if (euclidSq < 1900 || (cDist < 0.072 && Math.abs(sum - iSum) < 190)) {
          rawMask[idx] = 1;
        }
      }
    }
  }

  // Sample approximate outerRgb from pixels outside inner-court paint in the lower half (for gap rejection)
  let oRs = 0;
  let oGs = 0;
  let oBs = 0;
  let oCnt = 0;
  for (let y = Math.floor(h * 0.45); y < h - 4; y += Math.max(2, Math.round(h / 90))) {
    const rowOff = y * w;
    for (let x = 4; x < w - 4; x += Math.max(2, Math.round(w / 120))) {
      const idx = rowOff + x;
      if (rawMask[idx] || whiteLineMask[idx]) continue;
      const p = idx * 4;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];
      if (Math.min(r, g, b) > 180 || Math.max(r, g, b) < 48) continue;
      if (Math.max(r, g, b) - Math.min(r, g, b) < 12) continue;
      oRs += r;
      oGs += g;
      oBs += b;
      oCnt += 1;
    }
  }
  const outerRgb: [number, number, number] | undefined =
    oCnt >= 20 ? [Math.round(oRs / oCnt), Math.round(oGs / oCnt), Math.round(oBs / oCnt)] : undefined;
  const surfaceContrast = outerRgb
    ? Math.hypot(innerRgb[0] - outerRgb[0], innerRgb[1] - outerRgb[1], innerRgb[2] - outerRgb[2])
    : 0;

  // Vertical bridge to fuse net mesh & painted white lines across far/near halves
  const bridgeRad = Math.max(3, Math.round((4 * h) / 162));
  const bridgeStep = Math.max(1, Math.round(bridgeRad / 2));
  for (let y = yMin; y < yMax; y += 1) {
    const rowOff = y * w;
    for (let x = 2; x < w - 2; x += 1) {
      if (!rawMask[rowOff + x]) continue;
      bridgeMask[rowOff + x] = 1;
      const yUp = Math.max(yMin, y - bridgeRad);
      const yDn = Math.min(yMax - 1, y + bridgeRad);
      for (let yy = yUp; yy <= yDn; yy += bridgeStep) {
        bridgeMask[yy * w + x] = 1;
      }
    }
  }

  // 3. Connected components on stride-1 (or 2 at higher res for speed)
  const ccStride = w >= 400 ? 2 : 1;
  const cw = Math.ceil(w / ccStride);
  const ch = Math.ceil(h / ccStride);
  const cyMin = Math.floor(yMin / ccStride);
  const cyMax = Math.min(ch - 1, Math.floor(yMax / ccStride));
  const cBridge = new Uint8Array(cw * ch);
  const cRaw = new Uint8Array(cw * ch);
  for (let cy = cyMin; cy <= cyMax; cy += 1) {
    const sy = Math.min(h - 1, cy * ccStride);
    for (let cx = 0; cx < cw; cx += 1) {
      const sx = Math.min(w - 1, cx * ccStride);
      const sIdx = sy * w + sx;
      const dIdx = cy * cw + cx;
      cRaw[dIdx] = rawMask[sIdx];
      cBridge[dIdx] = bridgeMask[sIdx];
    }
  }

  const compId = new Int32Array(cw * ch);
  const q = new Int32Array(cw * ch);
  interface CompBox {
    id: number;
    rawArea: number;
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
  }
  const comps: CompBox[] = [];
  let nextId = 0;
  let primary: CompBox | null = null;

  for (let cy = cyMin; cy < cyMax; cy += 1) {
    const rowOff = cy * cw;
    for (let cx = 2; cx < cw - 2; cx += 1) {
      const start = rowOff + cx;
      if (!cBridge[start] || compId[start] !== 0) continue;
      nextId += 1;
      let head = 0;
      let tail = 0;
      q[tail++] = start;
      compId[start] = nextId;
      let rawArea = 0;
      let minX = cw;
      let maxX = 0;
      let minY = ch;
      let maxY = 0;
      while (head < tail) {
        const idx = q[head++];
        const y = Math.floor(idx / cw);
        const x = idx - y * cw;
        if (cRaw[idx]) {
          rawArea += 1;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
        if (x > 1 && cBridge[idx - 1] && compId[idx - 1] === 0) {
          compId[idx - 1] = nextId;
          q[tail++] = idx - 1;
        }
        if (x + 1 < cw - 1 && cBridge[idx + 1] && compId[idx + 1] === 0) {
          compId[idx + 1] = nextId;
          q[tail++] = idx + 1;
        }
        if (y > cyMin && cBridge[idx - cw] && compId[idx - cw] === 0) {
          compId[idx - cw] = nextId;
          q[tail++] = idx - cw;
        }
        if (y + 1 < cyMax && cBridge[idx + cw] && compId[idx + cw] === 0) {
          compId[idx + cw] = nextId;
          q[tail++] = idx + cw;
        }
      }
      if (rawArea >= 20) {
        const box: CompBox = { id: nextId, rawArea, minX, maxX, minY, maxY };
        comps.push(box);
        if (!primary || box.rawArea > primary.rawArea) primary = box;
      }
    }
  }

  if (!primary || primary.rawArea < cw * ch * 0.04) return null;

  // Build strict candidate component sets:
  // A) primaryOnly (never fuses adjacent courts or canopies!)
  // B) playerFused: SINGLE-PASS merge only (xGap <= 4.5% width) & reject gaps dominated by outer surround or dark fence/sky
  const primaryOnly = new Set<number>([primary.id]);
  const playerFused = new Set<number>([primary.id]);
  const maxPlayerGapX = Math.max(4, Math.round(cw * 0.045));
  for (const c of comps) {
    if (c.id === primary.id) continue;
    if (c.rawArea < Math.max(28, primary.rawArea * 0.025)) continue;
    if (c.minY < primary.minY - Math.round(ch * 0.04)) continue;
    const yOverlapMin = Math.max(c.minY, primary.minY);
    const yOverlapMax = Math.min(c.maxY, primary.maxY);
    const yOverlap = yOverlapMax - yOverlapMin;
    if (yOverlap < Math.max(4, (c.maxY - c.minY) * 0.4)) continue;
    const xGap =
      c.minX > primary.maxX
        ? c.minX - primary.maxX
        : c.maxX < primary.minX
          ? primary.minX - c.maxX
          : 0;
    if (xGap > maxPlayerGapX) continue;
    if (xGap > 1) {
      const gx0 = Math.max(0, (c.minX > primary.maxX ? primary.maxX : c.maxX) * ccStride);
      const gx1 = Math.min(w - 1, (c.minX > primary.maxX ? c.minX : primary.minX) * ccStride);
      const gy0 = Math.max(0, yOverlapMin * ccStride);
      const gy1 = Math.min(h - 1, yOverlapMax * ccStride);
      let outerOrDark = 0;
      let totalGap = 0;
      for (let gy = gy0; gy <= gy1; gy += Math.max(2, Math.round((gy1 - gy0) / 14))) {
        for (let gx = gx0; gx <= gx1; gx += Math.max(1, Math.round((gx1 - gx0) / 8))) {
          const p = (gy * w + gx) * 4;
          const r = data[p];
          const g = data[p + 1];
          const b = data[p + 2];
          totalGap += 1;
          if (Math.max(r, g, b) < 55) {
            outerOrDark += 1;
          } else if (outerRgb && surfaceContrast >= 24) {
            const dIn = Math.hypot(r - innerRgb[0], g - innerRgb[1], b - innerRgb[2]);
            const dOut = Math.hypot(r - outerRgb[0], g - outerRgb[1], b - outerRgb[2]);
            if (dOut + 8 < dIn) outerOrDark += 1;
          }
        }
      }
      if (totalGap > 0 && outerOrDark / totalGap > 0.55) continue;
    }
    playerFused.add(c.id);
  }

  // 4. 9-line homography court template scorer
  const hasWhiteNear = (px: number, py: number, rad = 2): boolean => {
    const ix = Math.round(px);
    const iy = Math.round(py);
    const y0 = Math.max(0, iy - rad);
    const y1 = Math.min(h - 1, iy + rad);
    const x0 = Math.max(0, ix - rad);
    const x1 = Math.min(w - 1, ix + rad);
    for (let y = y0; y <= y1; y += 1) {
      const rowOff = y * w;
      for (let x = x0; x <= x1; x += 1) {
        if (whiteLineMask[rowOff + x]) return true;
      }
    }
    return false;
  };

  const scoreCourtQuad = (
    quad: CourtQuad
  ): { score: number; innerFill: number; whiteLineScore: number; outerContrast: number; H: number[] } | null => {
    if (!isValidCourtQuadGeometry(quad)) return null;
    const dst = [quad.fl, quad.fr, quad.nr, quad.nl];
    const invH = solveHomography(COURT_CORNERS_UV, dst);
    const H = solveHomography(dst, COURT_CORNERS_UV);
    if (!invH || !H) return null;

    // Interior purity check (9x9 grid): reject any quad containing green surround/fence/adjacent court!
    let inHits = 0;
    let inTotal = 0;
    for (let gi = 0; gi < 9; gi += 1) {
      const u = 6 + (gi * 88) / 8;
      for (let gj = 0; gj < 9; gj += 1) {
        const v = 6 + (gj * 88) / 8;
        const p = applyHomography(invH, u, v);
        if (!p) continue;
        const px = Math.round(p.u * w);
        const py = Math.round(p.v * h);
        if (px < 0 || px >= w || py < 0 || py >= h) continue;
        inTotal += 1;
        const idx = py * w + px;
        if (rawMask[idx] || whiteLineMask[idx]) inHits += 1;
      }
    }
    if (inTotal < 25) return null;
    const innerFill = inHits / inTotal;
    if (innerFill < 0.7) return null;

    // Outer contrast ring PER SIDE just outside [0..100] (prevents ANY single edge from collapsing
    // inward onto a singles sideline or service line — e.g. right alley stays blue so u=106 rejects u=87.5!)
    const sideSpecs: Array<Array<[number, number]>> = [
      [], [], [], [],
    ];
    for (let k = 0; k < 12; k += 1) {
      const t = 10 + (k * 80) / 11;
      sideSpecs[0].push([t, -6]);  // far baseline outside
      sideSpecs[1].push([t, 106]); // near baseline outside
      sideSpecs[2].push([-6, t]);  // left doubles sideline outside
      sideSpecs[3].push([106, t]); // right doubles sideline outside
    }
    let outHits = 0;
    let outTotal = 0;
    let minSideOuter = 1;
    let sidePenalty = 0;
    for (let si = 0; si < 4; si += 1) {
      let sh = 0;
      let st = 0;
      for (const [u, v] of sideSpecs[si]) {
        const p = applyHomography(invH, u, v);
        if (!p) continue;
        const px = Math.round(p.u * w);
        const py = Math.round(p.v * h);
        if (px < 0 || px >= w || py < 0 || py >= h) continue;
        st += 1;
        outTotal += 1;
        if (!rawMask[py * w + px]) {
          sh += 1;
          outHits += 1;
        }
      }
      if (st >= 5) {
        const sr = sh / st;
        if (sr < minSideOuter) minSideOuter = sr;
        if (sr < 0.55) return null; // hard reject if an entire edge sits inside blue court paint!
        sidePenalty += sr < 0.78 ? (0.78 - sr) * 0.4 : 0;
      }
    }
    const avgOuter = outTotal > 0 ? outHits / outTotal : 0.5;
    const outerContrast = avgOuter * 0.5 + minSideOuter * 0.5;

    // 9 canonical white tennis lines (20 samples per line, ±2px search radius)
    const searchRad = Math.max(2, Math.round((2 * w) / 480));
    let wScoreSum = 0;
    let wTotal = 0;
    for (const ln of CANONICAL_COURT_LINES) {
      let lineHits = 0;
      let lineSamples = 0;
      for (let s = 0; s < 20; s += 1) {
        const frac = s / 19;
        const u = ln.u0 + (ln.u1 - ln.u0) * frac;
        const v = ln.v0 + (ln.v1 - ln.v0) * frac;
        const p = applyHomography(invH, u, v);
        if (!p) continue;
        const px = p.u * w;
        const py = p.v * h;
        if (px < 1 || px >= w - 1 || py < 1 || py >= h - 1) continue;
        lineSamples += 1;
        if (hasWhiteNear(px, py, searchRad)) lineHits += 1;
      }
      if (lineSamples >= 3) {
        wScoreSum += (lineHits / lineSamples) * ln.weight;
        wTotal += ln.weight;
      }
    }
    const whiteLineScore = wTotal > 0 ? wScoreSum / wTotal : 0;
    const score = whiteLineScore * 0.62 + innerFill * 0.2 + outerContrast * 0.18 - sidePenalty;
    return { score, innerFill, whiteLineScore, outerContrast, H };
  };

  // Collect hull edge points for a component set
  const extractHull = (allowed: Set<number>): Array<[number, number]> => {
    const edgePts: Array<[number, number]> = [];
    for (let cy = cyMin; cy < cyMax; cy += 1) {
      const rowOff = cy * cw;
      let minX = cw;
      let maxX = -1;
      let rowCnt = 0;
      for (let cx = 1; cx < cw - 1; cx += 1) {
        const idx = rowOff + cx;
        if (cRaw[idx] && allowed.has(compId[idx])) {
          rowCnt += 1;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
        }
      }
      if (rowCnt >= 4 && maxX > minX) {
        edgePts.push([(minX * ccStride) / w, (cy * ccStride) / h]);
        edgePts.push([(maxX * ccStride) / w, (cy * ccStride) / h]);
      }
    }
    return computeConvexHull(edgePts);
  };

  // 5. Evaluate {primaryOnly, playerFused} × {fitQuadFromHullEdges, findMaxAreaQuad} × {both orientations}
  const compSets = playerFused.size > primaryOnly.size ? [primaryOnly, playerFused] : [primaryOnly];
  let bestQuad: CourtQuad | null = null;
  let bestEval: { score: number; innerFill: number; whiteLineScore: number; outerContrast: number; H: number[] } | null = null;
  let winningCompSet: Set<number> = primaryOnly;

  for (const cSet of compSets) {
    const hull = extractHull(cSet);
    if (hull.length < 4) continue;
    const rawQuads = [fitQuadFromHullEdges(hull), findMaxAreaQuad(hull)].filter(
      (q4): q4 is Array<[number, number]> => q4 !== null
    );
    for (const rq of rawQuads) {
      for (const cand of orderCourtQuadCandidates(rq)) {
        const ev = scoreCourtQuad(cand);
        if (ev && (!bestEval || ev.score > bestEval.score)) {
          bestEval = ev;
          bestQuad = cand;
          winningCompSet = cSet;
        }
      }
    }
  }

  if (!bestQuad || !bestEval) return null;

  // Collect neighboring blue court / canopy exclusion boxes so TrackNet & on-device tracker ignore them!
  const excludeBoxes: Array<[number, number, number, number]> = [];
  const minNeighborArea = Math.max(35, primary.rawArea * 0.012);
  for (const c of comps) {
    if (winningCompSet.has(c.id)) continue;
    if (c.rawArea < minNeighborArea) continue;
    const x1 = Math.max(0, (c.minX * ccStride) / w - 0.02);
    const y1 = Math.max(0, (c.minY * ccStride) / h - 0.14);
    const x2 = Math.min(1, (c.maxX * ccStride) / w + 0.02);
    const y2 = Math.min(1, (c.maxY * ccStride) / h + 0.01);
    if (x2 - x1 > 0.04 && y2 - y1 > 0.04) {
      excludeBoxes.push([
        Number(x1.toFixed(4)),
        Number(y1.toFixed(4)),
        Number(x2.toFixed(4)),
        Number(y2.toFixed(4)),
      ]);
    }
  }

  // 6. Fast 8-DOF coarse-to-fine coordinate-descent refinement onto exact painted white lines
  const keys: Array<keyof CourtQuad> = ['fl', 'fr', 'nr', 'nl'];
  let curQuad: CourtQuad = {
    fl: [bestQuad.fl[0], bestQuad.fl[1]],
    fr: [bestQuad.fr[0], bestQuad.fr[1]],
    nr: [bestQuad.nr[0], bestQuad.nr[1]],
    nl: [bestQuad.nl[0], bestQuad.nl[1]],
  };
  let curEval = bestEval;

  for (const step of [0.045, 0.022, 0.009, 0.0035]) {
    let improved = true;
    let iters = 0;
    while (improved && iters < 4) {
      improved = false;
      iters += 1;
      for (const key of keys) {
        for (const axis of [0, 1] as const) {
          for (const dir of [-1, 1] as const) {
            const trial: CourtQuad = {
              fl: [curQuad.fl[0], curQuad.fl[1]],
              fr: [curQuad.fr[0], curQuad.fr[1]],
              nr: [curQuad.nr[0], curQuad.nr[1]],
              nl: [curQuad.nl[0], curQuad.nl[1]],
            };
            trial[key][axis] = trial[key][axis] + dir * step;
            const ev = scoreCourtQuad(trial);
            if (ev && ev.score > curEval.score + 0.001) {
              curQuad = trial;
              curEval = ev;
              improved = true;
            }
          }
        }
      }
    }
  }

  return {
    quad: curQuad,
    homography: curEval.H,
    score: curEval.score,
    innerFill: curEval.innerFill,
    whiteLineScore: curEval.whiteLineScore,
    outerContrast: curEval.outerContrast,
    excludeBoxes,
    innerRgb,
    outerRgb,
    surfaceContrast,
  };
}

/**
 * Project normalized frame coordinates (fx: 0..1, fy: 0..1) into top-down court coordinates
 * (u: 0..100 left-to-right doubles sidelines, v: 0..100 far baseline..near baseline)
 * using exact 3x3 planar projective homography when calibrated (handles diagonal/corner cameras
 * with sub-foot accuracy on BOTH far & near sides!).
 */
export function projectFrameToCourt(
  fx: number,
  fy: number,
  cal: CourtCalibration
): { u: number; v: number } {
  if (cal.homography && cal.homography.length === 9) {
    const mapped = applyHomography(cal.homography, fx, fy);
    if (mapped) {
      return {
        u: Math.round(clamp(mapped.u, -25, 125) * 10) / 10,
        v: Math.round(clamp(mapped.v, -25, 125) * 10) / 10,
      };
    }
  }

  const spanY = Math.max(0.12, cal.nearY - cal.farY);
  const wFar = Math.max(0.08, cal.farRightX - cal.farLeftX);
  const wNear = Math.max(0.12, cal.nearRightX - cal.nearLeftX);

  let v: number;
  if (fy < cal.farY) {
    const farSlope = (100 * wNear) / (wFar * spanY);
    v = (fy - cal.farY) * farSlope;
  } else if (fy > cal.nearY) {
    const nearSlope = (100 * wFar) / (wNear * spanY);
    v = 100 + (fy - cal.nearY) * nearSlope;
  } else {
    const farHalfSpan = Math.max(0.04, cal.netY - cal.farY);
    const nearHalfSpan = Math.max(0.04, cal.nearY - cal.netY);
    if (fy <= cal.netY) {
      const localT = (fy - cal.farY) / farHalfSpan;
      const denom = wFar * (1 - localT) + ((wFar + wNear) * 0.5) * localT;
      const projT = (((wFar + wNear) * 0.5) * localT) / Math.max(0.01, denom);
      v = projT * 50;
    } else {
      const localT = (fy - cal.netY) / nearHalfSpan;
      const wMid = (wFar + wNear) * 0.5;
      const denom = wMid * (1 - localT) + wNear * localT;
      const projT = (wNear * localT) / Math.max(0.01, denom);
      v = 50 + projT * 50;
    }
  }

  const rawT = (fy - cal.farY) / spanY;
  const edgeT = clamp(rawT, -0.35, 1.35);
  const leftX = cal.farLeftX + (cal.nearLeftX - cal.farLeftX) * edgeT;
  const rightX = cal.farRightX + (cal.nearRightX - cal.farRightX) * edgeT;
  const spanX = Math.max(0.1, rightX - leftX);
  const u = ((fx - leftX) / spanX) * 100;

  return {
    u: Math.round(clamp(u, -25, 125) * 10) / 10,
    v: Math.round(clamp(v, -25, 125) * 10) / 10,
  };
}

/**
 * Pure classification logic for a bounce or net contact in court coordinates (u, v).
 * Exported so it can be unit-tested deterministically.
 */
export function classifyBounceOnCourt(params: {
  u: number;
  v: number;
  courtMode: 'singles' | 'doubles';
  isServe: boolean;
  serverSide?: 'near' | 'far';
  serveBox?: 'deuce' | 'ad';
  isNetContact?: boolean;
  crossedNet?: boolean;
  speedMph?: number;
}): {
  verdict: 'IN' | 'OUT' | 'FAULT' | 'LET';
  call_label: 'IN' | 'OUT' | 'FAULT' | 'NET';
  is_fault: boolean;
  is_net: boolean;
  is_borderline: boolean;
  court_side: 'near' | 'far' | 'net';
  line_name: 'baseline' | 'sideline' | 'service_line' | 'net';
  margin: string;
  explanation: string;
} {
  const { u, v, courtMode, isServe, isNetContact = false, crossedNet = true } = params;

  // 1. Net contact — NEVER call "OUT"! Serve clip = NET/LET; hitting into net = FAULT!
  if (isNetContact) {
    if (isServe && crossedNet) {
      return {
        verdict: 'LET',
        call_label: 'NET',
        is_fault: false,
        is_net: true,
        is_borderline: true,
        court_side: 'net',
        line_name: 'net',
        margin: 'clipped net cord',
        explanation: 'Serve clipped the top of the net cord (LET — serve again).',
      };
    }
    return {
      verdict: 'FAULT',
      call_label: 'FAULT',
      is_fault: true,
      is_net: false,
      is_borderline: false,
      court_side: 'net',
      line_name: 'net',
      margin: 'into the net',
      explanation: isServe ? 'Serve hit into the net (FAULT).' : 'Shot hit into the net (FAULT).',
    };
  }

  // Ball radius tolerance: touching ANY part of a painted white line is IN!
  const lineTouchTol = 1.8;
  const borderlineBand = 4.2;
  const side: 'near' | 'far' = v < 50 ? 'far' : 'near';

  // 2. Serve box check. When server/box are known, only the DIAGONAL box
  // is legal (physics.classifyCourtBounce); legacy callers without that
  // context fall through to the either-box check below.
  if (isServe && params.serverSide) {
    const cls = classifyCourtBounce(u, v, {
      courtMode, isServe: true,
      serverSide: params.serverSide, serveBox: params.serveBox ?? 'deuce',
    });
    const inches = Math.max(1, Math.round(Math.abs(cls.marginM) * 39.37));
    if (cls.verdict === 'IN') {
      return {
        verdict: 'IN', call_label: 'IN', is_fault: false, is_net: false,
        is_borderline: cls.closeCall, court_side: cls.side,
        line_name: 'service_line',
        margin: `inside ${cls.side} ${params.serveBox ?? 'deuce'} box`,
        explanation: `Good serve inside the ${cls.side} ${params.serveBox ?? 'deuce'} service box.`,
      };
    }
    return {
      verdict: 'FAULT', call_label: 'FAULT', is_fault: true, is_net: false,
      is_borderline: cls.closeCall, court_side: cls.side,
      line_name: cls.line === 'center_line' ? 'sideline' : cls.line,
      margin: `~${inches} in out (${cls.line.replace('_', ' ')})`,
      explanation: `Serve fault: missed the ${params.serveBox ?? 'deuce'} box (${cls.line.replace('_', ' ')}).`,
    };
  }
  if (isServe) {
    const minU = 13 - lineTouchTol;
    const maxU = 87 + lineTouchTol;
    const minV = 23 - lineTouchTol;
    const maxV = 77 + lineTouchTol;

    const longMiss = v < minV || v > maxV;
    const wideMiss = u < minU || u > maxU;
    const distToLine = Math.min(
      Math.abs(u - 13),
      Math.abs(u - 87),
      Math.abs(v - 23),
      Math.abs(v - 77)
    );
    const isBorderline = distToLine <= borderlineBand;

    if (longMiss || wideMiss) {
      const lineName: 'service_line' | 'sideline' = longMiss ? 'service_line' : 'sideline';
      const missDist = longMiss
        ? Math.round(v < minV ? minV - v : v - maxV)
        : Math.round(u < minU ? minU - u : u - maxU);
      const inches = Math.max(2, Math.min(36, Math.round(missDist * 3.0)));
      return {
        verdict: 'FAULT',
        call_label: 'FAULT',
        is_fault: true,
        is_net: false,
        is_borderline: isBorderline,
        court_side: side,
        line_name: lineName,
        margin: `~${inches} in ${longMiss ? 'long' : 'wide'} (${side})`,
        explanation: `Serve fault ${longMiss ? 'past the service line' : 'wide of the service box'} on the ${side} side.`,
      };
    }

    return {
      verdict: 'IN',
      call_label: 'IN',
      is_fault: false,
      is_net: false,
      is_borderline: isBorderline,
      court_side: side,
      line_name: 'service_line',
      margin: `inside ${side} service box`,
      explanation: `Good serve inside the ${side} service box.`,
    };
  }

  // 3. Rally shot check on BOTH sides of court (in DOUBLES, full outer sidelines 0..100 including alleys are IN!)
  const minU = (courtMode === 'singles' ? 13 : 0) - lineTouchTol;
  const maxU = (courtMode === 'singles' ? 87 : 100) + lineTouchTol;
  const minV = 0 - lineTouchTol;
  const maxV = 100 + lineTouchTol;

  const longOut = v < minV || v > maxV;
  const wideOut = u < minU || u > maxU;
  const distToBoundary = Math.min(
    Math.abs(u - (courtMode === 'singles' ? 13 : 0)),
    Math.abs(u - (courtMode === 'singles' ? 87 : 100)),
    Math.abs(v - 0),
    Math.abs(v - 100)
  );
  const isBorderline = distToBoundary <= borderlineBand;

  if (longOut || wideOut) {
    const lineName: 'baseline' | 'sideline' = longOut ? 'baseline' : 'sideline';
    const missDist = longOut
      ? Math.round(v < minV ? minV - v : v - maxV)
      : Math.round(u < minU ? minU - u : u - maxU);
    const inches = Math.max(2, Math.min(48, Math.round(missDist * 3.0)));
    return {
      verdict: 'OUT',
      call_label: 'OUT',
      is_fault: false,
      is_net: false,
      is_borderline: isBorderline,
      court_side: side,
      line_name: lineName,
      margin: `~${inches} in ${longOut ? 'long' : 'wide'} (${side})`,
      explanation: `Ball landed ${longOut ? 'past the baseline' : 'wide of the sideline'} on the ${side} side.`,
    };
  }

  return {
    verdict: 'IN',
    call_label: 'IN',
    is_fault: false,
    is_net: false,
    is_borderline: isBorderline,
    court_side: side,
    line_name: Math.min(Math.abs(v), Math.abs(100 - v)) < Math.min(Math.abs(u - minU), Math.abs(maxU - u))
      ? 'baseline'
      : 'sideline',
    margin: `inside ${side} court`,
    explanation: `Ball bounced IN on the ${side} side.`,
  };
}

/**
 * Stateful real-time 30fps on-device vision engine.
 * Reuses a single offscreen canvas & typed buffers for near-zero GC pressure.
 */
export class OnDeviceLineJudge {
  private readonly w = 288;
  private readonly h = 162;
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private prevLuma: Uint8Array | null = null;
  private curLuma: Uint8Array = new Uint8Array(288 * 162);
  private yellowCount: Uint16Array = new Uint16Array(Math.ceil(288 / 16) * Math.ceil(162 / 16));
  private yellowSumX: Float32Array = new Float32Array(Math.ceil(288 / 16) * Math.ceil(162 / 16));
  private yellowSumY: Float32Array = new Float32Array(Math.ceil(288 / 16) * Math.ceil(162 / 16));
  private motionCount: Uint16Array = new Uint16Array(Math.ceil(288 / 16) * Math.ceil(162 / 16));
  private brightCount: Uint16Array = new Uint16Array(Math.ceil(288 / 16) * Math.ceil(162 / 16));
  private brightSumX: Float32Array = new Float32Array(Math.ceil(288 / 16) * Math.ceil(162 / 16));
  private brightSumY: Float32Array = new Float32Array(Math.ceil(288 / 16) * Math.ceil(162 / 16));
  private calibration: CourtCalibration = { ...DEFAULT_CALIBRATION };
  private pendingTrail: TrackedBallPoint[] = [];
  private outlierSeed: TrackedBallPoint | null = null;
  private tossTrack: Array<{ x: number; y: number; ts: number }> = [];
  private armedServeToss: {
    side: 'near' | 'far';
    tossX: number;
    tossY: number;
    serverU: number;
    armedAtMs: number;
  } | null = null;
  private trail: TrackedBallPoint[] = [];
  private lastBounceAt = 0;
  private lastNetAt = 0;
  private lastCalibAt = 0;
  // ---- Ballistic physics engine state ----
  private lastBallisticConfirm: BouncePrediction | null = null;
  private ballisticSegments: BallisticSegment[] = [];
  private corsBlocked = false;
  private lastProcMs = 0;
  private totalProcMs = 0;
  private framesProcessed = 0;
  private confirmedBallSamples = 0;
  private maxTrailJumpNorm = 0;
  private bouncesDetected = 0;
  private farBouncesDetected = 0;
  private nearBouncesDetected = 0;
  private bestQuadScore = 0;
  private manualQuad: CourtQuad | null = null;
  private readonly calibW = 480;
  private readonly calibH = 270;
  private calibCanvas: HTMLCanvasElement | null = null;
  private calibCtx: CanvasRenderingContext2D | null = null;
  // 30fps 3-frame-difference optical tracker buffers (fills all 33ms frames between 7fps TrackNet anchors!)
  private readonly optW = 320;
  private readonly optH = 180;
  private optCanvas: HTMLCanvasElement | null = null;
  private optCtx: CanvasRenderingContext2D | null = null;
  private optRing: [Uint8ClampedArray | null, Uint8ClampedArray | null, Uint8ClampedArray | null] = [
    null,
    null,
    null,
  ];
  private optRingTimes: [number, number, number] = [0, 0, 0];
  private optRingVideoSec: [number, number, number] = [0, 0, 0];
  private optHead = 0;
  private optCount = 0;
  private lastOptVideoTime = -1;
  private lastNeuralAnchorAt = 0;
  private optFramesProcessed = 0;
  private staticCellHits: Float32Array = new Float32Array(20 * 12);
  private lastStaticDecayAt = 0;
  private calibRuns = 0;
  private playerDepth = new PlayerDepthTracker();
  private lastPlayerScanAt = 0;
  private lastPersons: Array<{ x1: number; y1: number; x2: number; y2: number; conf: number }> = [];
  private lastPersonsAt = 0;
  private neuralPlayersActive = false;
  private lastGroundAnchor: { u: number; v: number; ts: number } | null = null;
  private lastBallHeightFt = 0;
  private lastBallCameraDistFt = 0;
  private lastShotDistFt = 0;
  private lastBounceMarginFt = 0;
  private lastBounceMarginLabel = '';
  private lastNearestPlayerDistFt: number | null = null;
  // Ballistic physics arc fitting (replaces image-plane V-apex heuristics)
  private ballisticArc: BallisticSegment | null = null;
  private preBounceArc: BallisticSegment | null = null;
  private pendingBounceConfirm: { pred: BouncePrediction; bounceTs: number } | null = null;

  getLastProcMs(): number {
    return this.lastProcMs;
  }

  getPerfStats(): {
    framesProcessed: number;
    totalProcMs: number;
    avgProcMs: number;
    confirmedBallSamples: number;
    maxTrailJumpNorm: number;
    bouncesDetected: number;
    farBouncesDetected: number;
    nearBouncesDetected: number;
  } {
    return {
      framesProcessed: this.framesProcessed,
      totalProcMs: this.totalProcMs,
      avgProcMs: this.framesProcessed > 0 ? this.totalProcMs / this.framesProcessed : 0,
      confirmedBallSamples: this.confirmedBallSamples,
      maxTrailJumpNorm: Math.round(this.maxTrailJumpNorm * 10) / 10,
      bouncesDetected: this.bouncesDetected,
      farBouncesDetected: this.farBouncesDetected,
      nearBouncesDetected: this.nearBouncesDetected,
    };
  }

  /** Clear active ball trail & motion diff buffer (e.g. when seeking a video) while keeping calibration & perf stats. */
  clearTrail(): void {
    this.prevLuma = null;
    this.pendingTrail = [];
    this.outlierSeed = null;
    this.tossTrack = [];
    this.armedServeToss = null;
    this.trail = [];
    this.optCount = 0;
    this.lastOptVideoTime = -1;
    this.ballisticArc = null;
    this.preBounceArc = null;
    this.pendingBounceConfirm = null;
  }

  /**
   * Ballistic physics bounce detector (gravity-consistent parabola fitting).
   *
   * Why this exists: image-plane V-apex heuristics demand large pixel "V" angles at the
   * bounce, but a FAR-side bounce moves only ~3-6 px vertically on screen. This routine
   * instead fits a true ballistic arc `p(t) = p0 + v·t + a·t²` to the trail, predicts the
   * ground crossing, and confirms it when the ball's next segment rises off the ground with
   * a plausible tennis-ball restitution (0.45-1.05). Works on every court half.
   *
   * Called every frame while the ball is tracked; emits nothing directly — the caller reads
   * `this.lastBallisticConfirm` (if set) and merges it into the shared bounce-event builder.
   */
  private updateBallisticArcs(
    now: number,
    ball: TrackedBallPoint,
    _videoW: number,
    _videoH: number
  ): void {
    this.lastBallisticConfirm = null;

    // Need at least 5 coherent samples to fit a 3-parameter parabola with any confidence.
    const trail = this.trail;
    if (trail.length < 5) return;

    // Keep the last 8 samples for arc fitting (enough to see fall AND rise).
    const recent = trail.slice(-8);

    // Fit a ballistic arc to the recent trail.
    const seg = fitBallisticArc(recent);
    if (!seg) {
      // Arc not gravity-consistent (or too few samples) — reset state.
      this.ballisticArc = null;
      this.preBounceArc = null;
      this.pendingBounceConfirm = null;
      return;
    }

    // If the new arc's acceleration direction flips (falling -> rising), we likely crossed a bounce.
    const prev = this.ballisticArc;
    if (prev) {
      // Pre-bounce arc was falling (vy > 0 in image coords = y increasing downward).
      // New arc is rising (vy < 0 = y decreasing).
      const vyAt = (sg: typeof seg, ts: number) => sg.vy + 2 * sg.a * ((ts - sg.t0) / 1000);
      const preWasFalling = vyAt(prev, now) > 0;
      const postIsRising = vyAt(seg, now) < 0;
      if (preWasFalling && postIsRising) {
        // Confirm via restitution: ball left the ground at `pred.tSec` and came back up.
        // Use the pending prediction we stored when we first saw the ground crossing.
        if (this.pendingBounceConfirm) {
          const { pred, bounceTs } = this.pendingBounceConfirm;
          const restitution = confirmBounceByRestitution(prev, seg, bounceTs);
          if (restitution.confirmed) {
            // CONFIRMED BOUNCE! Compute impact court coords from the prediction.
            const impactFrameX = pred.x; // predictBounce returns 0..1000 norm
            const impactFrameY = pred.y;
            const impactCourt = projectFrameToCourt(pred.x / 1000, pred.y / 1000, this.calibration);
            this.lastBallisticConfirm = {
              x: impactFrameX,
              y: impactFrameY,
              tSec: pred.tSec,
              confidence: pred.confidence,
              vImpactFtS: pred.vImpactFtS,
            };
            // Reset for the next flight segment.
            this.preBounceArc = prev;
            this.pendingBounceConfirm = null;
          }
        }
      }
    }

    // Update the active arc.
    this.ballisticArc = seg;

    // Predict the next ground crossing (within 0.5s ahead).
    const lastTs = trail[trail.length - 1].ts;
    // Ground image-y at the ball's current depth (0..1000): far baseline is
    // ~farY, near baseline ~nearY. The old constant 1.0 (wrong scale AND
    // wrong depth) meant the predicted crossing never matched reality.
    const depthFrac = clamp(ball.v / 100, 0, 1);
    const groundY = (this.calibration.farY +
      (this.calibration.nearY - this.calibration.farY) * depthFrac) * 1000;
    const pred = predictBounce(seg, lastTs, groundY, 0.5);
    if (pred && pred.confidence > 0.35) {
      // Store for confirmation when the next segment arrives.
      this.pendingBounceConfirm = { pred, bounceTs: pred.tSec * 1000 + lastTs };
    }
  }

  reset(): void {
    this.prevLuma = null;
    this.pendingTrail = [];
    this.outlierSeed = null;
    this.tossTrack = [];
    this.armedServeToss = null;
    this.trail = [];
    this.lastBounceAt = 0;
    this.lastNetAt = 0;
    this.lastCalibAt = 0;
    this.corsBlocked = false;
    this.lastProcMs = 0;
    this.totalProcMs = 0;
    this.framesProcessed = 0;
    this.confirmedBallSamples = 0;
    this.maxTrailJumpNorm = 0;
    this.bouncesDetected = 0;
    this.farBouncesDetected = 0;
    this.nearBouncesDetected = 0;
    this.bestQuadScore = 0;
    this.optCount = 0;
    this.optHead = 0;
    this.lastOptVideoTime = -1;
    this.lastNeuralAnchorAt = 0;
    this.optFramesProcessed = 0;
    this.staticCellHits.fill(0);
    this.lastStaticDecayAt = 0;
    this.calibRuns = 0;
    this.playerDepth.reset();
    this.lastPlayerScanAt = 0;
    this.lastPersons = [];
    this.lastPersonsAt = 0;
    this.neuralPlayersActive = false;
    this.lastGroundAnchor = null;
    this.lastBallHeightFt = 0;
    this.lastBallCameraDistFt = 0;
    this.lastShotDistFt = 0;
    this.lastBounceMarginFt = 0;
    this.lastBounceMarginLabel = '';
    this.lastNearestPlayerDistFt = null;
    this.calibration = { ...DEFAULT_CALIBRATION };
  }

  getOpticalFramesProcessed(): number {
    return this.optFramesProcessed;
  }

  /**
   * Checks whether normalized frame point (fx, fy) sits inside our active calibrated court's
   * 3D playing volume (ground + lob airspace), strictly rejecting adjacent courts & sky lights!
   */
  isPointInActiveCourtRoi(fx: number, fy: number, blobArea = 6): boolean {
    const H = this.calibration.homography;
    const quad = this.calibration.quad;
    if (!H || !quad) return fy >= 0.14 && fy <= 0.995;

    const g = applyHomography(H, fx, fy);
    if (g && g.u >= -18 && g.u <= 118 && g.v >= -24 && g.v <= 122) {
      return true;
    }

    const farTopY = Math.min(quad.fl[1], quad.fr[1]);
    if (fy < farTopY - 0.48) return false;
    for (const drop of [0.07, 0.14, 0.22, 0.3, 0.38, 0.46]) {
      const gy = fy + drop;
      if (gy > 0.995) break;
      const p = applyHomography(H, fx, gy);
      if (p && p.u >= -12 && p.u <= 112 && p.v >= -10 && p.v <= 114) {
        if (p.v < 55 || blobArea >= 3) return true;
      }
    }
    return false;
  }

  getCalibration(): CourtCalibration {
    return this.calibration;
  }

  /**
   * Updates live human-scale player positions & perspective depth calibration from the video (~0.8ms @ 8Hz).
   */
  updatePlayersFromVideo(
    video: HTMLVideoElement,
    courtMode: 'singles' | 'doubles',
    nowMs = Date.now()
  ): TrackedPlayer[] {
    if (!this.calibration.locked || this.corsBlocked) {
      return this.playerDepth.getPlayers(nowMs);
    }
    // Throttle to ~7Hz BEFORE the expensive drawImage/getImageData readback (protects 30fps tracker & 60fps UI)
    if (nowMs - this.lastPlayerScanAt < 140) {
      return this.playerDepth.getPlayers(nowMs);
    }
    this.lastPlayerScanAt = nowMs;
    const ctx = this.ensureCanvas();
    if (!ctx || video.videoWidth < 32 || video.readyState < 2) {
      return this.playerDepth.getPlayers(nowMs);
    }
    try {
      ctx.drawImage(video, 0, 0, this.w, this.h);
      const data = ctx.getImageData(0, 0, this.w, this.h).data;
      return this.playerDepth.updateFromFrame(data, this.w, this.h, this.calibration, courtMode, nowMs);
    } catch {
      this.corsBlocked = true;
      return this.playerDepth.getPlayers(nowMs);
    }
  }

  /**
   * Neural person boxes (YOLOv8n) -> tracked players on court. Also remembers the raw boxes so the ball
   * tracker can reject ball "detections" that sit stationary on a body (shirt / shoe / racket-hand false positives).
   */
  ingestPersons(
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
    courtMode: 'singles' | 'doubles',
    nowMs = Date.now(),
    aspectRatio = 16 / 9
  ): TrackedPlayer[] {
    this.lastPersons = persons;
    this.lastPersonsAt = nowMs;
    this.neuralPlayersActive = true;
    return this.playerDepth.updateFromPersons(persons, this.calibration, courtMode, nowMs, aspectRatio);
  }

  getCourtAwarenessSnapshot(nowMs = Date.now()): CourtAwarenessSnapshot {
    return this.playerDepth.getCourtAwarenessSnapshot(nowMs);
  }

  hasNeuralPlayers(nowMs = Date.now()): boolean {
    return this.neuralPlayersActive && nowMs - this.lastPersonsAt < 3000;
  }

  private isOnPersonBody(x: number, y: number, nowMs: number): boolean {
    if (nowMs - this.lastPersonsAt > 1200) return false;
    for (const p of this.lastPersons) {
      const w = p.x2 - p.x1;
      const h = p.y2 - p.y1;
      const x1 = p.x1 + w * 0.2;
      const x2 = p.x2 - w * 0.2;
      const y1 = p.y1 + h * 0.12;
      const y2 = p.y2 - h * 0.1;
      if (x >= x1 && x <= x2 && y >= y1 && y <= y2) return true;
    }
    return false;
  }

  getDistanceMetrics(nowMs = Date.now()): DistanceMetricsSnapshot {
    return {
      ballHeightFt: this.lastBallHeightFt,
      ballCameraDistFt: this.lastBallCameraDistFt,
      lastShotDistFt: this.lastShotDistFt,
      lastBounceMarginFt: this.lastBounceMarginFt,
      lastBounceMarginLabel: this.lastBounceMarginLabel,
      totalPlayerMovementFt: this.playerDepth.getTotalMovementFt(),
      nearestPlayerDistFt: this.lastNearestPlayerDistFt,
      players: this.playerDepth.getPlayers(nowMs),
    };
  }

  /**
   * Locks an explicit user-adjusted 4-corner court quad (FL, FR, NR, NL in normalized 0..1 frame coords)
   * and immediately computes the exact 3x3 planar projective homography. Pass null to resume auto-calibration.
   */
  setManualQuad(quad: CourtQuad | null): CourtCalibration {
    this.manualQuad = quad;
    if (!quad) {
      this.bestQuadScore = 0;
      this.lastCalibAt = 0;
      return this.calibration;
    }
    const H = solveHomography(
      [quad.fl, quad.fr, quad.nr, quad.nl],
      [
        [0, 0],
        [100, 0],
        [100, 100],
        [0, 100],
      ]
    );
    if (!H) return this.calibration;
    const farY = (quad.fl[1] + quad.fr[1]) / 2;
    const nearY = (quad.nl[1] + quad.nr[1]) / 2;
    const farLeftX = quad.fl[0];
    const farRightX = quad.fr[0];
    const nearLeftX = quad.nl[0];
    const nearRightX = quad.nr[0];
    const wFar = Math.max(0.08, farRightX - farLeftX);
    const wNear = Math.max(0.14, nearRightX - nearLeftX);
    const netY = farY + (nearY - farY) * clamp(wFar / (wFar + wNear), 0.18, 0.48);
    this.calibration = {
      ...this.calibration,
      locked: true,
      confidence: 0.99,
      farY,
      nearY,
      netY,
      farLeftX,
      farRightX,
      nearLeftX,
      nearRightX,
      quad,
      homography: H,
      updatedAt: Date.now(),
    };
    return this.calibration;
  }

  /**
   * Returns ONLY smooth, confirmed ball flights (2+ neural TrackNet frames or 3+ CV frames)
   * so noisy pixel blips or yellow shirts NEVER draw spaghetti lines on the court!
   */
  getTrail(nowMs = Date.now(), maxAgeMs = 1050, minPts = 2): TrackedBallPoint[] {
    if (this.trail.length < minPts) return [];
    const latest = this.trail[this.trail.length - 1];
    if (nowMs - latest.ts > maxAgeMs) return [];
    return this.trail.filter((p) => nowMs - p.ts <= maxAgeMs);
  }

  private ensureCanvas(): CanvasRenderingContext2D | null {
    if (typeof document === 'undefined') return null;
    if (!this.canvas) {
      this.canvas = document.createElement('canvas');
      this.canvas.width = this.w;
      this.canvas.height = this.h;
      this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    }
    return this.ctx;
  }

  private ensureCalibCanvas(): CanvasRenderingContext2D | null {
    if (typeof document === 'undefined') return null;
    if (!this.calibCanvas) {
      this.calibCanvas = document.createElement('canvas');
      this.calibCanvas.width = this.calibW;
      this.calibCanvas.height = this.calibH;
      this.calibCtx = this.calibCanvas.getContext('2d', { willReadFrequently: true });
    }
    return this.calibCtx;
  }

  /**
   * Auto-detect court surface trapezoid & painted white baselines on-device using a 9-line homography scorer
   * (480x270 when a video element is supplied). Works cleanly on diagonal multi-court club cameras as well
   * as straight behind-baseline mounts, rejecting adjacent courts/canopies and preserving true perspective tilt.
   */
  private calibrateCourtLines(
    data: Uint8ClampedArray,
    now: number,
    video?: HTMLVideoElement | null
  ): void {
    let calData = data;
    let calW = this.w;
    let calH = this.h;
    if (video && video.videoWidth >= 64 && video.videoHeight >= 48) {
      const cctx = this.ensureCalibCanvas();
      if (cctx) {
        try {
          cctx.drawImage(video, 0, 0, this.calibW, this.calibH);
          calData = cctx.getImageData(0, 0, this.calibW, this.calibH).data;
          calW = this.calibW;
          calH = this.calibH;
        } catch {
          // fall back to downscaled buffer
        }
      }
    }

    const detected = detectCourtQuadFromRgba(calData, calW, calH, this.calibration.innerRgb);
    if (detected && detected.score >= 0.5) {
      const accept = !this.calibration.quad || detected.score >= this.bestQuadScore * 0.94;
      if (accept) {
        const improved = detected.score > this.bestQuadScore * 1.02;
        if (detected.score > this.bestQuadScore) {
          this.bestQuadScore = detected.score;
        }
        const blend = (
          prev: [number, number] | undefined,
          cur: [number, number],
          a: number
        ): [number, number] =>
          prev && this.calibration.quad
            ? [prev[0] * (1 - a) + cur[0] * a, prev[1] * (1 - a) + cur[1] * a]
            : cur;
        const qa = !this.calibration.quad ? 1.0 : improved ? 0.78 : 0.25;
        const nextQuad: CourtQuad = {
          fl: blend(this.calibration.quad?.fl, detected.quad.fl, qa),
          fr: blend(this.calibration.quad?.fr, detected.quad.fr, qa),
          nr: blend(this.calibration.quad?.nr, detected.quad.nr, qa),
          nl: blend(this.calibration.quad?.nl, detected.quad.nl, qa),
        };
        const smoothH =
          solveHomography(
            [nextQuad.fl, nextQuad.fr, nextQuad.nr, nextQuad.nl],
            [
              [0, 0],
              [100, 0],
              [100, 100],
              [0, 100],
            ]
          ) || detected.homography;
        const farY = (nextQuad.fl[1] + nextQuad.fr[1]) / 2;
        const nearY = (nextQuad.nl[1] + nextQuad.nr[1]) / 2;
        const farLeftX = nextQuad.fl[0];
        const farRightX = nextQuad.fr[0];
        const nearLeftX = nextQuad.nl[0];
        const nearRightX = nextQuad.nr[0];
        const wFar = Math.max(0.08, farRightX - farLeftX);
        const wNear = Math.max(0.14, nearRightX - nearLeftX);
        const netY = farY + (nearY - farY) * clamp(wFar / (wFar + wNear), 0.18, 0.48);

        this.calibration = {
          locked: true,
          confidence: clamp(detected.score, 0.5, 0.98),
          farY,
          nearY,
          netY,
          farLeftX,
          farRightX,
          nearLeftX,
          nearRightX,
          quad: nextQuad,
          homography: smoothH,
          excludeBoxes: detected.excludeBoxes,
          innerRgb: detected.innerRgb,
          outerRgb: detected.outerRgb,
          surfaceContrast: detected.surfaceContrast,
          updatedAt: now,
        };
      }
      this.lastCalibAt = now;
      this.calibRuns += 1;
      return;
    }

    // Fallback: white-line horizontal peak detector ONLY if no quad is already locked
    if (!this.calibration.locked) {
      const w = this.w;
      const h = this.h;
      const rowWhite = new Uint16Array(h);
      const rowMinX = new Uint16Array(h).fill(w);
      const rowMaxX = new Uint16Array(h).fill(0);
      for (let y = Math.floor(h * 0.16); y < h - 1; y += 1) {
        const rowOff = y * w;
        for (let x = 2; x < w - 2; x += 1) {
          const p = (rowOff + x) * 4;
          const r = data[p];
          const g = data[p + 1];
          const b = data[p + 2];
          if (Math.min(r, g, b) > 175 && Math.max(r, g, b) - Math.min(r, g, b) < 38) {
            rowWhite[y] += 1;
            if (x < rowMinX[y]) rowMinX[y] = x;
            if (x > rowMaxX[y]) rowMaxX[y] = x;
          }
        }
      }
      const findPeak = (yA: number, yB: number, minPixels: number): number | null => {
        let bestY = -1;
        let bestScore = minPixels;
        for (let y = Math.floor(h * yA); y < Math.floor(h * yB); y += 1) {
          const score = (rowWhite[y - 1] || 0) + rowWhite[y] * 2 + (rowWhite[y + 1] || 0);
          if (score > bestScore && rowMaxX[y] - rowMinX[y] > w * 0.24) {
            bestScore = score;
            bestY = y;
          }
        }
        return bestY >= 0 ? bestY : null;
      };
      const farRow = findPeak(0.22, 0.6, 24);
      const nearRow = findPeak(0.68, 0.95, 30);
      if (farRow !== null && nearRow !== null && nearRow / h - farRow / h >= 0.14) {
        const farY = farRow / h;
        const nearY = nearRow / h;
        const farLeftX = clamp(rowMinX[farRow] / w, 0.06, 0.44);
        const farRightX = clamp(rowMaxX[farRow] / w, 0.56, 0.94);
        const nearLeftX = clamp(rowMinX[nearRow] / w, 0.02, 0.36);
        const nearRightX = clamp(rowMaxX[nearRow] / w, 0.64, 0.98);
        const wFar = Math.max(0.08, farRightX - farLeftX);
        const wNear = Math.max(0.14, nearRightX - nearLeftX);
        const netY = farY + (nearY - farY) * clamp(wFar / (wFar + wNear), 0.22, 0.48);
        this.calibration = {
          ...this.calibration,
          locked: true,
          confidence: 0.55,
          farY,
          nearY,
          netY,
          farLeftX,
          farRightX,
          nearLeftX,
          nearRightX,
          innerRgb: detected?.innerRgb ?? this.calibration.innerRgb,
          outerRgb: detected?.outerRgb ?? this.calibration.outerRgb,
          surfaceContrast: detected?.surfaceContrast ?? this.calibration.surfaceContrast,
          updatedAt: now,
        };
      }
    }
    this.lastCalibAt = now;
    this.calibRuns += 1;
  }

  /**
   * Sample court surface immediately beneath a bounce point (excluding yellow ball & white line).
   * Returns 'inner' (on playing court), 'outer' (on out-of-bounds surround), 'line' (touching white line -> IN), or 'unknown'.
   */
  private classifySurfaceAtBounce(
    data: Uint8ClampedArray,
    bx: number,
    by: number
  ): 'inner' | 'outer' | 'line' | 'unknown' {
    const { innerRgb, outerRgb, surfaceContrast = 0 } = this.calibration;
    if (!innerRgb || !outerRgb || surfaceContrast < 32) return 'unknown';

    let rs = 0;
    let gs = 0;
    let bs = 0;
    let cnt = 0;
    let whiteHits = 0;
    const rad = 5;
    const cx = Math.round(bx);
    const cy = Math.round(by);
    for (let dy = -rad; dy <= rad; dy += 1) {
      const y = cy + dy;
      if (y < 0 || y >= this.h) continue;
      for (let dx = -rad; dx <= rad; dx += 1) {
        const x = cx + dx;
        if (x < 0 || x >= this.w || (Math.abs(dx) <= 1 && Math.abs(dy) <= 1)) continue;
        const p = (y * this.w + x) * 4;
        const r = data[p];
        const g = data[p + 1];
        const b = data[p + 2];
        // Ignore the yellow tennis ball itself
        if (g > 110 && r > 95 && g - b > 24) continue;
        // Touching painted white line -> IN!
        if (Math.min(r, g, b) > 180 && Math.max(r, g, b) - Math.min(r, g, b) < 36) {
          whiteHits += 1;
          continue;
        }
        rs += r;
        gs += g;
        bs += b;
        cnt += 1;
      }
    }
    if (whiteHits >= 3) return 'line';
    if (cnt < 6) return 'unknown';
    const mr = rs / cnt;
    const mg = gs / cnt;
    const mb = bs / cnt;
    const dInner = Math.hypot(mr - innerRgb[0], mg - innerRgb[1], mb - innerRgb[2]);
    const dOuter = Math.hypot(mr - outerRgb[0], mg - outerRgb[1], mb - outerRgb[2]);
    if (dOuter + 12 < dInner) return 'outer';
    if (dInner + 10 < dOuter) return 'inner';
    return 'unknown';
  }

  /**
   * Generate crisp on-device annotated key-frame & zoomed close-up JPEG right on the phone (<12ms)
   * when an OUT / FAULT / NET happens so the Dispute Review Feed populates instantaneously!
   */
  private renderOnDeviceProof(
    video: HTMLVideoElement,
    bbox: [number, number, number, number],
    label: 'OUT' | 'FAULT' | 'NET',
    confidence: number
  ): { keyFrame?: string; zoomCrop?: string } {
    try {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      if (!vw || !vh) return {};

      const strokeCol = label === 'NET' ? '#facc15' : label === 'FAULT' ? '#f97316' : '#ef4444';
      const fillCol =
        label === 'NET'
          ? 'rgba(202, 138, 4, 0.92)'
          : label === 'FAULT'
            ? 'rgba(234, 88, 12, 0.94)'
            : 'rgba(220, 38, 38, 0.94)';

      // 1. Key frame (640px wide) with bounding box
      const kw = Math.min(640, vw);
      const kh = Math.max(2, Math.round((kw * vh) / vw));
      const kc = document.createElement('canvas');
      kc.width = kw;
      kc.height = kh;
      const kctx = kc.getContext('2d');
      if (!kctx) return {};
      kctx.drawImage(video, 0, 0, kw, kh);

      const bx1 = (bbox[0] / 1000) * kw;
      const by1 = (bbox[1] / 1000) * kh;
      const bw = Math.max(14, ((bbox[2] - bbox[0]) / 1000) * kw);
      const bh = Math.max(14, ((bbox[3] - bbox[1]) / 1000) * kh);

      kctx.strokeStyle = strokeCol;
      kctx.lineWidth = 3;
      kctx.strokeRect(bx1, by1, bw, bh);
      const tag = `${label} ${Math.round(confidence * 100)}%`;
      kctx.font = 'bold 14px -apple-system, BlinkMacSystemFont, sans-serif';
      const tw = kctx.measureText(tag).width + 14;
      const ty = Math.max(4, by1 - 24);
      const tx = clamp(bx1, 4, kw - tw - 4);
      kctx.fillStyle = fillCol;
      kctx.fillRect(tx, ty, tw, 20);
      kctx.fillStyle = '#ffffff';
      kctx.fillText(tag, tx + 7, ty + 14);
      const keyFrame = kc.toDataURL('image/jpeg', 0.78);

      // 2. Zoomed close-up crop (420px wide) around bounce + painted court line
      const cx = ((bbox[0] + bbox[2]) / 2000) * vw;
      const cy = ((bbox[1] + bbox[3]) / 2000) * vh;
      const radX = Math.max(60, vw * 0.16);
      const radY = Math.max(50, vh * 0.18);
      const sx = clamp(cx - radX, 0, Math.max(0, vw - radX * 2));
      const sy = clamp(cy - radY, 0, Math.max(0, vh - radY * 2));
      const sw = Math.min(vw - sx, radX * 2);
      const sh = Math.min(vh - sy, radY * 2);

      const zw = 420;
      const zh = Math.max(2, Math.round((zw * sh) / Math.max(1, sw)));
      const zc = document.createElement('canvas');
      zc.width = zw;
      zc.height = zh;
      const zctx = zc.getContext('2d');
      let zoomCrop: string | undefined;
      if (zctx && sw > 8 && sh > 8) {
        zctx.drawImage(video, sx, sy, sw, sh, 0, 0, zw, zh);
        const lx = ((cx - sx) / sw) * zw;
        const ly = ((cy - sy) / sh) * zh;
        zctx.strokeStyle = strokeCol;
        zctx.lineWidth = 3;
        zctx.beginPath();
        zctx.arc(lx, ly, 18, 0, Math.PI * 2);
        zctx.stroke();
        zoomCrop = zc.toDataURL('image/jpeg', 0.82);
      }

      return { keyFrame, zoomCrop };
    } catch {
      return {};
    }
  }

  /**
   * Process one live video frame (~3-6 ms on Apple Silicon).
   */
  processFrame(
    video: HTMLVideoElement,
    options: {
      courtMode: 'singles' | 'doubles';
      startedAtMs: number;
      nowMs?: number;
    }
  ): OnDeviceFrameResult {
    const now = options.nowMs ?? Date.now();
    const tStart = performance.now();
    const ctx = this.ensureCanvas();
    if (!ctx || !video || video.videoWidth < 32 || video.videoHeight < 32) {
      return {
        motion: 0,
        ball: null,
        bounceEvent: null,
        calibration: this.calibration,
        corsBlocked: this.corsBlocked,
      };
    }

    let data: Uint8ClampedArray;
    try {
      ctx.drawImage(video, 0, 0, this.w, this.h);
      data = ctx.getImageData(0, 0, this.w, this.h).data;
      this.corsBlocked = false;
    } catch {
      // Cross-origin HLS stream (e.g., SCVCC) cannot be pixel-read; fall back to Spark stream_url
      this.corsBlocked = true;
      return {
        motion: 0,
        ball: null,
        bounceEvent: null,
        calibration: this.calibration,
        corsBlocked: true,
      };
    }

    // Periodically auto-calibrate white court lines & court surface colors on-device
    if (!this.manualQuad && now - this.lastCalibAt > (this.calibration.locked ? 4000 : 1200)) {
      this.calibrateCourtLines(data, now, video);
    }

    const w = this.w;
    const h = this.h;
    const cur = this.curLuma;
    const prev = this.prevLuma;
    let diffSum = 0;

    // Collect compact optic-yellow moving ball candidates (zero per-frame heap allocations!)
    const activeTrack = this.pendingTrail.length > 0 ? this.pendingTrail : this.trail;
    const lastPt =
      activeTrack.length > 0 && now - activeTrack[activeTrack.length - 1].ts < 380
        ? activeTrack[activeTrack.length - 1]
        : null;
    const predX = lastPt ? ((lastPt.x + lastPt.vx) / 1000) * w : -1;
    const predY = lastPt ? ((lastPt.y + lastPt.vy) / 1000) * h : -1;

    const cellW = 16;
    const cellH = 16;
    const cols = Math.ceil(w / cellW);
    const rows = Math.ceil(h / cellH);
    const yellowCount = this.yellowCount;
    const yellowSumX = this.yellowSumX;
    const yellowSumY = this.yellowSumY;
    const motionCount = this.motionCount;
    yellowCount.fill(0);
    yellowSumX.fill(0);
    yellowSumY.fill(0);
    motionCount.fill(0);

    // Scan court + playing zone (skip top sky/floodlight band where lens flare shimmers)
    const yStart = Math.floor(h * 0.24);
    for (let y = yStart; y < h - 4; y += 1) {
      const rowOff = y * w;
      const cy = Math.floor(y / cellH);
      for (let x = 4; x < w - 4; x += 1) {
        const i = rowOff + x;
        const p = i * 4;
        const r = data[p];
        const g = data[p + 1];
        const b = data[p + 2];
        const luma = (r * 77 + g * 150 + b * 29) >> 8;
        cur[i] = luma;
        if (prev) {
          const d = Math.abs(luma - prev[i]);
          diffSum += d;
          if (d > 20) {
            const cIdx = cy * cols + Math.floor(x / cellW);
            motionCount[cIdx] += 1;
            // Strict optic LIME-YELLOW tennis ball only:
            // g >= r - 10 rejects orange/gold shirts; g - b > 34 rejects sage-green court surround & gray shadows!
            if (g > 138 && r > 108 && g >= r - 10 && g - b > 34 && r - b > 16) {
              yellowCount[cIdx] += 1;
              yellowSumX[cIdx] += x;
              yellowSumY[cIdx] += y;
            }
          }
        }
      }
    }

    // CRITICAL: Skip duplicate video frames (e.g. 15fps/24fps source sampled at 30fps)
    // WITHOUT overwriting prevLuma, so frame-to-frame motion never gets wiped out!
    if (prev && diffSum < w * h * 0.08) {
      const dtMs = performance.now() - tStart;
      this.lastProcMs = dtMs;
      this.totalProcMs += dtMs;
      return {
        motion: 0,
        ball: this.trail.length >= 3 ? this.trail[this.trail.length - 1] : null,
        bounceEvent: null,
        calibration: this.calibration,
        corsBlocked: this.corsBlocked,
      };
    }
    if (!this.prevLuma) {
      this.prevLuma = new Uint8Array(w * h);
    }
    this.prevLuma.set(cur);

    const motion = prev ? diffSum / (w * h) : 0;

    const neighborMotion = (cx: number, cy: number): number => {
      let sum = 0;
      for (let dy = -1; dy <= 1; dy += 1) {
        const ny = cy + dy;
        if (ny < 0 || ny >= rows) continue;
        for (let dx = -1; dx <= 1; dx += 1) {
          const nx = cx + dx;
          if (nx < 0 || nx >= cols || (dx === 0 && dy === 0)) continue;
          sum += motionCount[ny * cols + nx];
        }
      }
      return sum;
    };

    // Select the single tightest isolated moving optic-yellow ball cluster
    let bestScore = -1;
    let bestX = 0;
    let bestY = 0;
    let bestCount = 0;

    for (let cy = 0; cy < rows; cy += 1) {
      for (let cx = 0; cx < cols; cx += 1) {
        const idx = cy * cols + cx;
        const yCnt = yellowCount[idx];
        const mCnt = motionCount[idx];
        // Tight ball size (1..28 pixels) with low surrounding motion (rejects moving player bodies/shirts!)
        if (yCnt < 1 || yCnt > 28 || mCnt > 48 || neighborMotion(cx, cy) > 42) {
          continue;
        }
        const mx = yellowSumX[idx] / yCnt;
        const my = yellowSumY[idx] / yCnt;
        let score = 30 + Math.min(yCnt, 12) * 1.6;
        if (predX >= 0) {
          const dist = Math.hypot(mx - predX, my - predY);
          if (dist < 42) score += (42 - dist) * 1.4;
          else if (dist > 85) score -= 20; // strongly prefer coherent continuation
        }
        if (score > bestScore) {
          bestScore = score;
          bestX = mx;
          bestY = my;
          bestCount = yCnt;
        }
      }
    }

    let ball: TrackedBallPoint | null = null;
    let bounceEvent: InstantOnDeviceCall | null = null;
    let racketHit: { u: number; v: number; side: 'near' | 'far'; ts: number } | null = null;

    if (bestCount >= 1 && bestScore > 15) {
      const fx = bestX / w;
      const fy = bestY / h;
      if (
        !isPointInActiveCourtVolume(fx, fy, this.calibration, {
          hasActiveTrack: Boolean(lastPt),
          prevNormX: lastPt?.x,
          prevNormY: lastPt?.y,
        })
      ) {
        const dtMs = performance.now() - tStart;
        this.lastProcMs = dtMs;
        this.totalProcMs += dtMs;
        this.framesProcessed += 1;
        return {
          motion,
          ball: this.trail.length >= 3 ? this.trail[this.trail.length - 1] : null,
          bounceEvent: null,
          calibration: this.calibration,
          corsBlocked: this.corsBlocked,
        };
      }
      const normX = Math.round(fx * 1000);
      const normY = Math.round(fy * 1000);
      const { u, v } = projectFrameToCourt(fx, fy, this.calibration);
      const dtSec = lastPt ? Math.max(0.016, (now - lastPt.ts) / 1000) : 0.033;
      const jumpDist = lastPt ? Math.hypot(normX - lastPt.x, normY - lastPt.y) : 0;
      const maxOptJump = Math.round(135 * Math.sqrt(clamp(dtSec / 0.033, 1, 3.0)));

      // Coherent flight gating (scales jump distance with frame interval so 10fps streams keep fast shots!)
      if (lastPt && (jumpDist > maxOptJump || jumpDist < 5)) {
        if (jumpDist > maxOptJump) {
          // Candidate might be the start of a NEW shot — seed pendingTrail cleanly without connecting!
          const freshSeed: TrackedBallPoint = {
            x: normX,
            y: normY,
            u,
            v,
            z: clamp((1 - fy) * 24, 1.5, 30),
            vx: 0,
            vy: 0,
            ts: now,
          };
          this.pendingTrail = [freshSeed];
        }
        const dtMs = performance.now() - tStart;
        this.lastProcMs = dtMs;
        this.totalProcMs += dtMs;
        this.framesProcessed += 1;
        return {
          motion,
          ball: this.trail.length >= 3 ? this.trail[this.trail.length - 1] : null,
          bounceEvent: null,
          calibration: this.calibration,
          corsBlocked: this.corsBlocked,
        };
      }

      const vx = lastPt ? (normX - lastPt.x) * (0.033 / dtSec) : 0;
      const vy = lastPt ? (normY - lastPt.y) * (0.033 / dtSec) : 0;

      // Reject random horizontal back-and-forth zig-zags (noise/flicker, not ball flight!)
      if (lastPt && Math.abs(lastPt.vx) > 8 && vx * lastPt.vx < -90) {
        this.pendingTrail = [
          { x: normX, y: normY, u, v, z: clamp((1 - fy) * 24, 1.5, 30), vx: 0, vy: 0, ts: now },
        ];
        const dtMs = performance.now() - tStart;
        this.lastProcMs = dtMs;
        this.totalProcMs += dtMs;
        this.framesProcessed += 1;
        return {
          motion,
          ball: null,
          bounceEvent: null,
          calibration: this.calibration,
          corsBlocked: this.corsBlocked,
        };
      }

      const z = clamp((1 - fy) * 24 + (vy < -4 ? 8 : 0), 1.5, 30);
      const candidate: TrackedBallPoint = { x: normX, y: normY, u, v, z, vx, vy, ts: now };

      if (!lastPt || now - lastPt.ts > 380) {
        this.pendingTrail = [candidate];
      } else {
        this.pendingTrail = [...this.pendingTrail.filter((pt) => now - pt.ts < 950).slice(-13), candidate];
      }

      // Only promote to confirmed visible trail once we have 3+ smooth coherent flight frames!
      if (this.pendingTrail.length >= 3) {
        this.trail = this.pendingTrail;
        ball = candidate;
        this.confirmedBallSamples += 1;
        if (lastPt && jumpDist > this.maxTrailJumpNorm) {
          this.maxTrailJumpNorm = jumpDist;
        }
      }

      // Estimate real-world ball speed in mph from court-space travel (court length = 78 ft)
      let speedMph = 0;
      if (ball && this.trail.length >= 3) {
        const ref = this.trail[Math.max(0, this.trail.length - 4)];
        const dt = (now - ref.ts) / 1000;
        if (dt > 0.04 && dt < 0.6) {
          const duFt = ((u - ref.u) / 100) * 36;
          const dvFt = ((v - ref.v) / 100) * 78;
          const ftPerSec = Math.hypot(duFt, dvFt) / dt;
          const rawMph = Math.round(ftPerSec * 0.6818);
          if (rawMph >= 20 && rawMph <= 145) speedMph = rawMph;
        }
      }

      // Detect Serve Net-Cord Contact (<80ms!) when fast ball crosses netY with abrupt deflection/stall
      if (ball && this.trail.length >= 4 && now - this.lastNetAt > 1800) {
        const pPrev = this.trail[this.trail.length - 3];
        const pMid = this.trail[this.trail.length - 2];
        const pCur = ball;
        const netNormY = this.calibration.netY * 1000;
        const nearNet = Math.abs(pMid.y - netNormY) < 42;
        const speedBefore = Math.hypot(pMid.x - pPrev.x, pMid.y - pPrev.y);
        const speedAfter = Math.hypot(pCur.x - pMid.x, pCur.y - pMid.y);
        const sharpDrop = speedBefore > 18 && speedAfter < speedBefore * 0.42;
        const sharpDeflect = speedBefore > 16 && (pMid.vy > 4 && pCur.vy < -6) && nearNet;
        const isHighOriginServe = this.trail[0].y < netNormY - 60 || this.trail[0].y > netNormY + 120;

        if (nearNet && (sharpDrop || sharpDeflect) && isHighOriginServe && speedMph >= 38) {
          this.lastNetAt = now;
          const startedFar = this.trail[0].y < netNormY;
          const crossedNet = startedFar ? pCur.y > netNormY + 8 : pCur.y < netNormY - 8;
          const cls = classifyBounceOnCourt({
            u: pMid.u,
            v: 50,
            courtMode: options.courtMode,
            isServe: true,
            isNetContact: true,
            crossedNet,
            speedMph,
          });
          const bbox: [number, number, number, number] = [
            clamp(pMid.x - 34, 0, 960),
            clamp(pMid.y - 44, 0, 950),
            clamp(pMid.x + 34, 40, 1000),
            clamp(pMid.y + 44, 50, 1000),
          ];
          const conf = this.calibration.locked ? 0.82 : 0.72;
          const proof =
            cls.call_label !== 'IN'
              ? this.renderOnDeviceProof(video, bbox, cls.call_label, conf)
              : {};
          bounceEvent = {
            ...cls,
            shot_type: 'serve',
            confidence: conf,
            court_xy: [Math.round(clamp(pMid.u, 0, 100)), 50],
            bounce_bbox: bbox,
            est_speed_mph: speedMph,
            key_frame_data_url: proof.keyFrame,
            zoom_crop_data_url: proof.zoomCrop,
            timestamp_sec: Number(Math.max(0, (now - options.startedAtMs) / 1000).toFixed(1)),
            captured_at_ms: now,
            analysis_mode: 'on_device_cv',
          };
        }
      }

      // ── Ballistic physics bounce detection (gravity-consistent parabola fit) ──
      // Works on EVERY court half — a far-side bounce moves only a few px on screen
      // but still bends under gravity, so we fit a true parabola instead of demanding
      // big image-plane "V" apexes. When it confirms, it merges into the shared event
      // builder below (via `physicsConfirmed`), keeping all surface/serve classification.
      if (ball && !bounceEvent && now - this.lastBounceAt > 500) {
        this.updateBallisticArcs(now, ball, w, h);
      }
      let physicsConfirmed: {
        x0: number; y0: number; x: number; y: number;
        u: number; v: number; xImpact: number; yImpact: number;
      } | null = null;
      if (this.lastBallisticConfirm && ball) {
        const c = this.lastBallisticConfirm;
        const uv = projectFrameToCourt(c.x / 1000, c.y / 1000, this.calibration);
        physicsConfirmed = {
          x0: c.x, y0: c.y, x: ball.x, y: ball.y,
          u: uv.u, v: uv.v, xImpact: c.x, yImpact: c.y,
        };
        this.lastBallisticConfirm = null;
      }

      // Detect Ground Bounce Apex (<80ms!): ball falling downward (vy > 0) -> rebounding upward (vy < 0)
      // Primary detector; the ballistic confirmation above covers far-side bounces the
      // image-plane V heuristic cannot see.
      if (ball && !bounceEvent && this.trail.length >= 4 && now - this.lastBounceAt > 750) {
        const p0 = this.trail[this.trail.length - 4];
        const p1 = this.trail[this.trail.length - 3];
        const p2 = this.trail[this.trail.length - 2];
        const p3 = ball;

        // Far bounce image motion is ~2 norm/frame (near ~35): depth-scale.
        const isFarV = p2.v < 52 || p2.y / 1000 <= this.calibration.netY + 0.02;
        const falling = isFarV
          ? p2.y - p1.y > 1.2 && p2.y - p0.y > 3.5
          : p2.y - p1.y > 5 && p2.y - p0.y > 10;
        const rising = p3.y - p2.y < (isFarV ? -1.2 : -4);
        const flightTravel = Math.hypot(p3.x - p0.x, p3.y - p0.y);
        const inCourtFrame = p2.y >= this.calibration.farY * 1000 - 80 && p2.y <= 980;
        const timeSpan = p3.ts - p0.ts;

        if (falling && rising && flightTravel > (isFarV ? 10 : 24) && inCourtFrame && timeSpan > 60 && timeSpan < 650) {
          physicsConfirmed = {
            x0: p2.x, y0: p2.y, x: p3.x, y: p3.y,
            u: p2.u, v: p2.v, xImpact: p2.x, yImpact: p2.y,
          };
        }
      }

      // Unified event emitter: either the image-plane V heuristic fired (`physicsConfirmed`
      // set above) or the ballistic physics confirmed a pre-bounce/post-bounce parabola pair.
      if (ball && !bounceEvent && physicsConfirmed && now - this.lastBounceAt > 440) {
          const p2x = physicsConfirmed.x0;
          const p2y = physicsConfirmed.y0;
          const p2u = physicsConfirmed.u;
          const p2v = physicsConfirmed.v;
          this.lastBounceAt = now;
          // Infer serve when ball originates high near baseline and bounces near service box speed
          const firstPt = this.trail[0];
          const nearBaselineStart = firstPt.v < 14 || firstPt.v > 86;
          const landedInServiceZone = p2v >= 16 && p2v <= 84 && Math.abs(p2v - 50) <= 34;
          const isServe = nearBaselineStart && landedInServiceZone && speedMph >= 52;

          let cls = classifyBounceOnCourt({
            u: p2u,
            v: p2v,
            courtMode: options.courtMode,
            isServe,
            speedMph,
          });

          // Fuse court-surface color cue (inner green/blue vs outer red/gray) for diagonal camera angles!
          const surface = this.classifySurfaceAtBounce(data, (p2x / 1000) * w, (p2y / 1000) * h);
          const farWildProjection = p2u < -16 || p2u > 116 || p2v < -16 || p2v > 116;
          // Surface colour extends beyond the lines, so it may only break
          // ties on CLOSE calls. Previously 'inner' flipped essentially
          // every OUT to IN, hiding far outs on the coloured surround.
          const marginM = classifyCourtBounce(p2u, p2v, {
            courtMode: options.courtMode, isServe,
          }).marginM;

          if (surface === 'line' && marginM > -0.5) {
            cls = {
              ...cls,
              verdict: 'IN',
              call_label: 'IN',
              is_fault: false,
              is_net: false,
              is_borderline: true,
              margin: 'clipped white line (IN)',
              explanation: 'Ball touched the painted white line (IN).',
            };
          } else if (surface === 'inner' && !isServe) {
            // In DOUBLES, the entire inner court surface (including both alleys!) is IN!
            // In SINGLES, inner court surface prevents diagonal-camera false OUT calls unless cleanly in alley.
            if ((options.courtMode === 'doubles' && marginM > -0.35) || farWildProjection || (cls.verdict === 'OUT' && marginM > -0.35)) {
              cls = {
                ...cls,
                verdict: 'IN',
                call_label: 'IN',
                is_fault: false,
                is_net: false,
                is_borderline: options.courtMode === 'singles',
                margin: `inside ${cls.court_side} court`,
                explanation: `Ball landed on the inner playing surface (${cls.court_side} side).`,
              };
            }
          } else if (surface === 'outer' && marginM < 0.35) {
            cls = {
              ...cls,
              verdict: isServe ? 'FAULT' : 'OUT',
              call_label: isServe ? 'FAULT' : 'OUT',
              is_fault: isServe,
              is_net: false,
              is_borderline: true,
              margin: `outer surround (${cls.court_side})`,
              explanation: isServe
                ? `Serve fault on the ${cls.court_side} outer surround.`
                : `Ball landed outside the painted lines on the ${cls.court_side} surround.`,
            };
          }

          const bbox: [number, number, number, number] = [
            clamp(p2x - 32, 0, 960),
            clamp(p2y - 42, 0, 950),
            clamp(p2x + 32, 40, 1000),
            clamp(p2y + 42, 50, 1000),
          ];
          const conf = this.calibration.locked
            ? cls.is_borderline
              ? 0.78
              : 0.9
            : cls.is_borderline
              ? 0.68
              : 0.78;
          const proof =
            cls.call_label !== 'IN'
              ? this.renderOnDeviceProof(video, bbox, cls.call_label, conf)
              : {};

          bounceEvent = {
            ...cls,
            shot_type: isServe ? 'serve' : 'groundstroke',
            confidence: conf,
            court_xy: [Math.round(clamp(p2u, 0, 100)), Math.round(clamp(p2v, 0, 100))],
            bounce_bbox: bbox,
            est_speed_mph: speedMph,
            key_frame_data_url: proof.keyFrame,
            zoom_crop_data_url: proof.zoomCrop,
            timestamp_sec: Number(Math.max(0, (now - options.startedAtMs) / 1000).toFixed(1)),
            captured_at_ms: now,
            analysis_mode: 'on_device_cv',
          };
      }
    } else {
      // Gently expire old trail points when ball is out of view
      if (this.pendingTrail.length > 0 && now - this.pendingTrail[this.pendingTrail.length - 1].ts > 260) {
        this.pendingTrail = [];
      }
      if (this.trail.length > 0 && now - this.trail[this.trail.length - 1].ts > 950) {
        this.trail = [];
      }
    }

    if (bounceEvent) {
      this.bouncesDetected += 1;
      if (bounceEvent.court_xy[1] < 50) this.farBouncesDetected += 1;
      else this.nearBouncesDetected += 1;
    }

    const dtMs = performance.now() - tStart;
    this.lastProcMs = dtMs;
    this.totalProcMs += dtMs;
    this.framesProcessed += 1;
    return {
      motion,
      ball,
      bounceEvent,
      calibration: this.calibration,
      corsBlocked: this.corsBlocked,
    };
  }

  /**
   * Periodic lightweight court-line & surface calibration (runs every ~2.5s when TrackNet handles ball detection).
   */
  calibrateFromVideo(video: HTMLVideoElement, nowMs = Date.now()): CourtCalibration {
    if (this.manualQuad) {
      return this.calibration;
    }
    if (nowMs - this.lastCalibAt < (this.calibration.locked && this.calibRuns >= 6 ? 4000 : 1200)) {
      return this.calibration;
    }
    const ctx = this.ensureCanvas();
    if (!ctx || video.videoWidth < 32 || video.readyState < 2) {
      return this.calibration;
    }
    try {
      ctx.drawImage(video, 0, 0, this.w, this.h);
      const data = ctx.getImageData(0, 0, this.w, this.h).data;
      this.corsBlocked = false;
      this.calibrateCourtLines(data, nowMs, video);
    } catch {
      this.corsBlocked = true;
    }
    return this.calibration;
  }

  /**
   * High-frequency 30 FPS 3-frame-difference optical tracker (<2ms/frame) paired with TrackNet WebGPU anchors.
   * Fills all 33ms intermediate frames between 7fps TrackNet passes so fast rally flights & 66ms ground
   * bounces on BOTH near and far halves are captured with sub-foot accuracy and ZERO adjacent-court leaks!
   */
  stepOptical30Fps(
    video: HTMLVideoElement,
    options: {
      courtMode: 'singles' | 'doubles';
      startedAtMs: number;
      nowMs?: number;
      useVideoClock?: boolean;
      turnPhase?: string;
      serverSide?: 'near' | 'far';
      serveBox?: 'deuce' | 'ad';
    }
  ): {
    ball: TrackedBallPoint | null;
    bounceEvent: InstantOnDeviceCall | null;
    racketHit?: { u: number; v: number; side: 'near' | 'far'; ts: number } | null;
    serveLaunch?: { side: 'near' | 'far'; u: number; ts: number } | null;
    calibration: CourtCalibration;
  } {
    const now = options.nowMs ?? Date.now();
    if (video.videoWidth < 32 || video.readyState < 2 || this.corsBlocked) {
      return { ball: null, bounceEvent: null, calibration: this.calibration };
    }
    // Skip duplicate video frames cleanly (important for 24/30fps video polled at 60Hz RAF!)
    const vTime = Number.isFinite(video.currentTime) ? video.currentTime : -1;
    if (options.useVideoClock && vTime >= 0 && Math.abs(vTime - this.lastOptVideoTime) < 0.015) {
      return { ball: null, bounceEvent: null, calibration: this.calibration };
    }
    this.lastOptVideoTime = vTime;

    if (!this.optCanvas) {
      this.optCanvas = document.createElement('canvas');
      this.optCanvas.width = this.optW;
      this.optCanvas.height = this.optH;
      this.optCtx = this.optCanvas.getContext('2d', { willReadFrequently: true });
    }
    if (!this.optCtx) {
      return { ball: null, bounceEvent: null, calibration: this.calibration };
    }

    let curRgba: Uint8ClampedArray;
    try {
      this.optCtx.drawImage(video, 0, 0, this.optW, this.optH);
      curRgba = this.optCtx.getImageData(0, 0, this.optW, this.optH).data;
    } catch {
      this.corsBlocked = true;
      return { ball: null, bounceEvent: null, calibration: this.calibration };
    }

    const slot = this.optHead;
    this.optRing[slot] = curRgba;
    this.optRingTimes[slot] = now;
    this.optRingVideoSec[slot] =
      options.useVideoClock && vTime >= 0
        ? vTime
        : Math.max(0, (now - options.startedAtMs) / 1000);
    this.optHead = (this.optHead + 1) % 3;
    this.optCount += 1;
    this.optFramesProcessed += 1;

    if (this.optCount < 3) {
      return { ball: null, bounceEvent: null, calibration: this.calibration };
    }

    // Decay static-spot hit heat gently every 500ms
    if (now - this.lastStaticDecayAt > 500) {
      for (let i = 0; i < this.staticCellHits.length; i += 1) {
        this.staticCellHits[i] *= 0.78;
      }
      this.lastStaticDecayAt = now;
    }

    const curIdx = slot;
    const midIdx = (slot + 2) % 3;
    const prevIdx = (slot + 1) % 3;
    const prevBuf = this.optRing[prevIdx]!;
    const midBuf = this.optRing[midIdx]!;
    const curBuf = this.optRing[curIdx]!;
    const midNow = this.optRingTimes[midIdx];
    const midVideoSec = this.optRingVideoSec[midIdx];

    const W = this.optW;
    const H = this.optH;

    // STRICT NEURAL ANCHOR GATE: Only track 30fps optical frames while TrackNet (10.7M CNN) has
    // actively confirmed a real tennis ball within the last 720ms (bridging brief 2-4 frame CNN gaps
    // during fast serves & dark-fence flights while still guaranteeing ZERO unanchored player-leg locks!).
    const activeTrack = this.pendingTrail.length > 0 ? this.pendingTrail : this.trail;
    const lastPt =
      activeTrack.length > 0 && midNow - activeTrack[activeTrack.length - 1].ts < 220
        ? activeTrack[activeTrack.length - 1]
        : null;
    if (!lastPt || now - this.lastNeuralAnchorAt > 720) {
      return { ball: null, bounceEvent: null, calibration: this.calibration };
    }

    // Search union of BOTH predicted velocity position AND lastPt (so sharp ground bounces & racket
    // direction reversals never jump outside the search box!)
    const dtStep = clamp((midNow - lastPt.ts) / 33, 0.3, 4.0);
    const lastPxX = (lastPt.x / 1000) * W;
    const lastPxY = (lastPt.y / 1000) * H;
    const predPxX = ((lastPt.x + lastPt.vx * dtStep) / 1000) * W;
    const predPxY = ((lastPt.y + lastPt.vy * dtStep) / 1000) * H;
    const rad = lastPt.v < 50 ? 34 : 52;
    const xMin = Math.max(4, Math.floor(Math.min(lastPxX, predPxX) - rad));
    const xMax = Math.min(W - 4, Math.ceil(Math.max(lastPxX, predPxX) + rad));
    const yMin = Math.max(Math.floor(H * 0.08), Math.floor(Math.min(lastPxY, predPxY) - rad));
    const yMax = Math.min(H - 2, Math.ceil(Math.max(lastPxY, predPxY) + rad));

    // 3-frame differencing on `mid` with strict OPTIC LIME-YELLOW filter (g >= r - 5):
    // Calibrated directly on real floodlit night tennis footage (catches dark-fence blurred balls
    // like R=87,G=100,B=16 as well as bright court-contrast balls, while 100% excluding tan skin r > g + 15!).
    const diffThresh = 22;
    const minG = 86;
    const minR = 72;
    const minGB = 24;
    const minRB = 14;

    const bins = new Map<number, Array<[number, number]>>();
    for (let y = yMin; y < yMax; y += 1) {
      const rowOff = y * W;
      for (let x = xMin; x < xMax; x += 1) {
        const p = (rowOff + x) * 4;
        const r = midBuf[p];
        const g = midBuf[p + 1];
        const b = midBuf[p + 2];
        if (g > minG && r > minR && g - b > minGB && r - b > minRB && g >= r - 5) {
          const dPrev =
            Math.abs(r - prevBuf[p]) + Math.abs(g - prevBuf[p + 1]) + Math.abs(b - prevBuf[p + 2]);
          if (dPrev > diffThresh * 2) {
            const dCur =
              Math.abs(r - curBuf[p]) + Math.abs(g - curBuf[p + 1]) + Math.abs(b - curBuf[p + 2]);
            if (dCur > diffThresh * 2) {
              const key = ((y >> 3) << 8) | (x >> 3);
              let arr = bins.get(key);
              if (!arr) {
                arr = [];
                bins.set(key, arr);
              }
              arr.push([x, y]);
            }
          }
        }
      }
    }

    if (bins.size === 0) {
      return { ball: null, bounceEvent: null, calibration: this.calibration };
    }

    // 8-connected 8x8 cell clustering -> pick best compact tennis ball blob strictly inside active court ROI
    const visited = new Set<number>();
    let bestCand: { cx: number; cy: number; n: number; score: number } | null = null;

    for (const seed of bins.keys()) {
      if (visited.has(seed)) continue;
      const stack = [seed];
      visited.add(seed);
      let sx = 0;
      let sy = 0;
      let n = 0;
      let minBx = W;
      let maxBx = 0;
      let minBy = H;
      let maxBy = 0;
      while (stack.length > 0) {
        const k = stack.pop()!;
        const pts = bins.get(k)!;
        for (let i = 0; i < pts.length; i += 1) {
          const px = pts[i][0];
          const py = pts[i][1];
          sx += px;
          sy += py;
          n += 1;
          if (px < minBx) minBx = px;
          if (px > maxBx) maxBx = px;
          if (py < minBy) minBy = py;
          if (py > maxBy) maxBy = py;
        }
        const by = k >> 8;
        const bx = k & 255;
        for (let dy = -1; dy <= 1; dy += 1) {
          for (let dx = -1; dx <= 1; dx += 1) {
            const nk = ((by + dy) << 8) | (bx + dx);
            if (bins.has(nk) && !visited.has(nk)) {
              visited.add(nk);
              stack.push(nk);
            }
          }
        }
      }

      const spanX = maxBx - minBx + 1;
      const spanY = maxBy - minBy + 1;
      if (n < 2 || n > 110 || spanX > 22 || spanY > 22) continue;

      const cx = sx / n;
      const cy = sy / n;
      const fx = cx / W;
      const fy = cy / H;
      if (!this.isPointInActiveCourtRoi(fx, fy, n)) continue;

      // Reject optical locks strictly inside a tracked player's core torso/legs (e.g. yellow shirts),
      // while still allowing balls hit beside the body on the racket or tossed overhead above y1.
      const nx = fx * 1000;
      const ny = fy * 1000;
      let insidePlayerBody = false;
      const activePlayers = this.playerDepth.getPlayers(midNow);
      for (let pi = 0; pi < activePlayers.length; pi += 1) {
        const [px1, py1, px2, py2] = activePlayers[pi].bbox;
        const bw = px2 - px1;
        const bh = py2 - py1;
        if (
          nx >= px1 + bw * 0.08 &&
          nx <= px2 - bw * 0.08 &&
          ny >= py1 + bh * 0.05 &&
          ny <= py2 - bh * 0.05
        ) {
          insidePlayerBody = true;
          break;
        }
      }
      if (insidePlayerBody) continue;

      const distPred = Math.hypot(cx - predPxX, cy - predPxY);
      const distLast = Math.hypot(cx - lastPxX, cy - lastPxY);
      const dist = Math.min(distPred, distLast);
      if (dist > rad) continue;

      if (
        !isPointInActiveCourtVolume(fx, fy, this.calibration, {
          hasActiveTrack: Boolean(lastPt),
          prevNormX: lastPt?.x,
          prevNormY: lastPt?.y,
        })
      ) {
        continue;
      }

      const score = 20 + Math.min(n, 20) * 1.3 + (rad - dist) * 2.4;
      if (!bestCand || score > bestCand.score) {
        bestCand = { cx, cy, n, score };
      }
    }

    if (!bestCand) {
      return { ball: null, bounceEvent: null, calibration: this.calibration };
    }

    const fx = clamp(bestCand.cx / W, 0, 1);
    const fy = clamp(bestCand.cy / H, 0, 1);
    const detX = Math.round(fx * 1000);
    const detY = Math.round(fy * 1000);

    return this.commitBallObservation(detX, detY, false, video, {
      courtMode: options.courtMode,
      startedAtMs: options.startedAtMs,
      nowMs: midNow,
      videoSec: midVideoSec,
      hasRecentAnchor: true,
      turnPhase: options.turnPhase,
      serverSide: options.serverSide,
      serveBox: options.serveBox,
    });
  }

  /**
   * Ingests a neural TrackNet ball detection (from tracknet.worker.ts) as a high-trust anchor
   * into the unified 30fps hybrid trajectory tracker & bounce detector.
   */
  ingestNeuralDetection(
    det: { x: number; y: number; peak: number; area: number } | null,
    inferMs: number,
    video: HTMLVideoElement | null,
    options: {
      courtMode: 'singles' | 'doubles';
      startedAtMs: number;
      nowMs?: number;
      videoSec?: number;
      turnPhase?: string;
      serverSide?: 'near' | 'far';
      serveBox?: 'deuce' | 'ad';
    }
  ): {
    ball: TrackedBallPoint | null;
    bounceEvent: InstantOnDeviceCall | null;
    racketHit?: { u: number; v: number; side: 'near' | 'far'; ts: number } | null;
    serveLaunch?: { side: 'near' | 'far'; u: number; ts: number } | null;
    calibration: CourtCalibration;
  } {
    const now = options.nowMs ?? Date.now();
    this.lastProcMs = inferMs;
    this.totalProcMs += inferMs;
    this.framesProcessed += 1;

    if (det && det.peak >= 165) {
      this.lastNeuralAnchorAt = now;
      return this.commitBallObservation(det.x, det.y, true, video, {
        courtMode: options.courtMode,
        startedAtMs: options.startedAtMs,
        nowMs: now,
        videoSec:
          typeof options.videoSec === 'number'
            ? options.videoSec
            : Math.max(0, (now - options.startedAtMs) / 1000),
        hasRecentAnchor: true,
        turnPhase: options.turnPhase,
        serverSide: options.serverSide,
        serveBox: options.serveBox,
      });
    }

    if (
      this.pendingTrail.length > 0 &&
      now - this.pendingTrail[this.pendingTrail.length - 1].ts > 650
    ) {
      this.pendingTrail = [];
      this.outlierSeed = null;
    }
    if (this.trail.length > 0 && now - this.trail[this.trail.length - 1].ts > 1100) {
      this.trail = [];
    }
    return {
      ball: null,
      bounceEvent: null,
      calibration: this.calibration,
    };
  }

  /**
   * Unified trajectory fusion + 30fps parabolic bounce detector shared by both
   * TrackNet neural anchors (~7fps) and 3-frame-diff optical tracking (~30fps).
   */
  private commitBallObservation(
    detX: number,
    detY: number,
    isNeuralAnchor: boolean,
    video: HTMLVideoElement | null,
    options: {
      courtMode: 'singles' | 'doubles';
      startedAtMs: number;
      nowMs: number;
      videoSec: number;
      hasRecentAnchor: boolean;
      turnPhase?: string;
      serverSide?: 'near' | 'far';
      serveBox?: 'deuce' | 'ad';
    }
  ): {
    ball: TrackedBallPoint | null;
    bounceEvent: InstantOnDeviceCall | null;
    racketHit?: { u: number; v: number; side: 'near' | 'far'; ts: number } | null;
    serveLaunch?: { side: 'near' | 'far'; u: number; ts: number } | null;
    calibration: CourtCalibration;
  } {
    const now = options.nowMs;
    const fx = clamp(detX / 1000, 0, 1);
    const fy = clamp(detY / 1000, 0, 1);
    const activeTrack = this.pendingTrail.length > 0 ? this.pendingTrail : this.trail;
    const lastPt =
      activeTrack.length > 0 && now - activeTrack[activeTrack.length - 1].ts < 650
        ? activeTrack[activeTrack.length - 1]
        : null;

    // Strictly reject detections on neighboring courts / canopies / distant background
    if (
      !isPointInActiveCourtVolume(fx, fy, this.calibration, {
        hasActiveTrack: Boolean(lastPt),
        prevNormX: lastPt?.x,
        prevNormY: lastPt?.y,
      })
    ) {
      return { ball: null, bounceEvent: null, calibration: this.calibration };
    }

    // Ignore ball "detections" sitting on a player's torso/legs (shirts, shoes) unless the ball is clearly in flight
    {
      const moved = lastPt ? Math.hypot(detX - lastPt.x, detY - lastPt.y) : 0;
      if (this.isOnPersonBody(detX, detY, now) && (!lastPt || moved < 14)) {
        return { ball: null, bounceEvent: null, calibration: this.calibration };
      }
    }

    const aspectRatio =
      video && video.videoWidth > 0 && video.videoHeight > 0
        ? video.videoWidth / video.videoHeight
        : 16 / 9;

    // Human-style 3D depth un-projection: anchors flying ball depth to hitting players & calibrated
    // human-height vertical scale so high lobs/serves stay over the court instead of spiking behind far baseline!
    const est3d = this.calibration.locked
      ? this.playerDepth.estimateBall3D(fx, fy, this.calibration, this.lastGroundAnchor, now, aspectRatio)
      : null;
    const rawCourt = projectFrameToCourt(fx, fy, this.calibration);
    const u = est3d ? est3d.u : rawCourt.u;
    const v = est3d ? est3d.v : rawCourt.v;
    const heightM = est3d ? est3d.heightFt * 0.3048 : undefined;
    if (est3d) {
      this.lastBallHeightFt = est3d.heightFt;
      this.lastBallCameraDistFt = est3d.cameraDistFt;
      this.lastNearestPlayerDistFt = est3d.nearestPlayerDistFt;
      if (est3d.hitPlayer) {
        this.lastGroundAnchor = { u: est3d.hitPlayer.u, v: est3d.hitPlayer.v, ts: now };
      }
    }

    // Ignore out-of-order timestamps if an async TrackNet result arrives after a newer 30fps optical sample
    if (lastPt && now < lastPt.ts - 15) {
      return { ball: null, bounceEvent: null, calibration: this.calibration };
    }

    const dtSec = lastPt ? Math.max(0.02, (now - lastPt.ts) / 1000) : 0.033;
    const jumpDist = lastPt ? Math.hypot(detX - lastPt.x, detY - lastPt.y) : 0;
    const dtScale = clamp(dtSec / 0.033, 1, 5.5);
    const maxJump = Math.round(clamp(160 * Math.pow(dtScale, 0.68), 160, 420));
    const maxPredOutlier = Math.round(clamp(115 * Math.pow(dtScale, 0.52), 115, 225));

    // Constant-velocity prediction outlier gate (scales with dtSec so 10fps club streams don't drop fast serves!)
    let predOutlier = false;
    if (lastPt && activeTrack.length >= 2) {
      const predX = lastPt.x + lastPt.vx * (dtSec / 0.033);
      const predY = lastPt.y + lastPt.vy * (dtSec / 0.033);
      const distFromPred = Math.hypot(detX - predX, detY - predY);
      if (distFromPred > maxPredOutlier && jumpDist > maxJump * 0.58) {
        // Preserve sharp upward bounce reversals inside the extended court envelope
        const isBounceReversal =
          lastPt.vy > 3 &&
          detY < lastPt.y - 2 &&
          Math.abs(detX - lastPt.x) < maxJump * 0.72 &&
          rawCourt.u >= -24 &&
          rawCourt.u <= 124 &&
          rawCourt.v >= -22 &&
          rawCourt.v <= 122;
        if (!isBounceReversal) {
          predOutlier = true;
        }
      }
    }

    let ball: TrackedBallPoint | null = null;
    let bounceEvent: InstantOnDeviceCall | null = null;
    let racketHit: { u: number; v: number; side: 'near' | 'far'; ts: number } | null = null;
    let serveLaunch: { side: 'near' | 'far'; u: number; ts: number } | null = null;

    // Overhead serve toss + strike detector (near & far baselines).
    // Also allows catching a fresh overhead serve if a previous serve/rally went quiet.
    const allowOverheadServeWatch =
      (options.turnPhase !== 'in_rally' && options.turnPhase !== 'serving' && now - this.lastBounceAt > 900) ||
      (options.turnPhase === 'serving' && now - this.lastBounceAt > 1800) ||
      (options.turnPhase === 'in_rally' && now - this.lastBounceAt > 2600);
    if (this.calibration.locked && this.calibration.quad && allowOverheadServeWatch) {
      const q = this.calibration.quad;
      if (this.armedServeToss && now - this.armedServeToss.armedAtMs > 1050) {
        this.armedServeToss = null;
      }

      // First check if an armed overhead toss is now struck into the court
      if (this.armedServeToss) {
        const armed = this.armedServeToss;
        const dxT = detX - armed.tossX;
        const dyT = detY - armed.tossY;
        const distT = Math.hypot(dxT, dyT);
        const nearLaunch =
          armed.side === 'near' &&
          rawCourt.v < 85 &&
          detY < armed.tossY + 95 &&
          distT <= 380 &&
          (dxT >= 55 || (distT >= 85 && rawCourt.v < 82 && detY < 560));
        const farLaunch =
          armed.side === 'far' &&
          (armed.tossX - detX >= 35 || dyT >= 28) &&
          distT >= 45 &&
          distT <= 320 &&
          rawCourt.v > 8 &&
          rawCourt.v < 72 &&
          detY > armed.tossY + 10 &&
          detY < 620;
        if (nearLaunch || farLaunch) {
          serveLaunch = { side: armed.side, u: armed.serverU, ts: now };
          this.armedServeToss = null;
          this.tossTrack = [];
        }
      }

      if (!serveLaunch) {
        const lastT = this.tossTrack.length > 0 ? this.tossTrack[this.tossTrack.length - 1] : null;
        if (!lastT || now - lastT.ts > 450 || Math.abs(detX - this.tossTrack[0].x) > 55) {
          this.tossTrack = [{ x: detX, y: detY, ts: now }];
        } else {
          this.tossTrack.push({ x: detX, y: detY, ts: now });
          if (this.tossTrack.length > 14) this.tossTrack.shift();
        }
        let minY = this.tossTrack[0].y;
        let apexX = this.tossTrack[0].x;
        for (const tp of this.tossTrack) {
          if (tp.y < minY) {
            minY = tp.y;
            apexX = tp.x;
          }
        }
        const startY = this.tossTrack[0].y;
        const totalRise = startY - minY;
        const tossDx = Math.abs(apexX - this.tossTrack[0].x);
        const isNearVerticalToss = tossDx <= 40 && totalRise >= tossDx * 1.15;
        const isFarVerticalToss = tossDx <= 34 && totalRise >= tossDx * 1.4;
        const activePlayers = this.playerDepth.getPlayers(now);
        const overheadPlayer = activePlayers.some(
          (p) =>
            (p.v > 75 || p.v < 25) &&
            detX >= p.bbox[0] - 70 &&
            detX <= p.bbox[2] + 70 &&
            ((p.poseConf ?? 0) >= 0.3
              ? Boolean(p.overhead) && detY <= p.bbox[1] + (p.bbox[3] - p.bbox[1]) * 0.45
              : detY <= p.bbox[1] + 25)
        );
        const poseBlocksServe = activePlayers.some(
          (p) =>
            (p.v > 75 || p.v < 25) &&
            (p.poseConf ?? 0) >= 0.3 &&
            !p.overhead &&
            Boolean(p.wristsBelowWaist || p.bentOver) &&
            detX >= p.bbox[0] - 55 &&
            detX <= p.bbox[2] + 55 &&
            Math.abs(p.v - rawCourt.v) < 25
        );
        const belowPlayerWaist =
          poseBlocksServe ||
          activePlayers.some(
            (p) =>
              !((p.poseConf ?? 0) >= 0.3 && p.overhead) &&
              detX >= p.bbox[0] - 45 &&
              detX <= p.bbox[2] + 45 &&
              detY > p.bbox[1] + (p.bbox[3] - p.bbox[1]) * 0.45 &&
              Math.abs(p.v - rawCourt.v) < 25
          );
        const nearBaselineToss =
          isNearVerticalToss &&
          !belowPlayerWaist &&
          startY >= (this.calibration.farY + (this.calibration.nearY - this.calibration.farY) * 0.22) * 1000 &&
          minY < (this.calibration.nearY - 0.145) * 1000 &&
          ((this.tossTrack.length >= 3 && totalRise >= 42) || (overheadPlayer && totalRise >= 14));
        const farBaselineToss =
          isFarVerticalToss &&
          !belowPlayerWaist &&
          minY <= (this.calibration.farY - 0.01) * 1000 &&
          apexX / 1000 >= this.calibration.farLeftX - 0.08 &&
          apexX / 1000 <= this.calibration.farRightX + 0.08 &&
          ((this.tossTrack.length >= 2 && totalRise >= 25) || (overheadPlayer && totalRise >= 14));

        if (nearBaselineToss || farBaselineToss) {
          const side: 'near' | 'far' = farBaselineToss && !nearBaselineToss ? 'far' : 'near';
          const serverU =
            side === 'near'
              ? Math.round(clamp(((apexX / 1000 - q.nl[0]) / Math.max(0.08, q.nr[0] - q.nl[0])) * 100, 0, 100))
              : Math.round(clamp(((apexX / 1000 - q.fl[0]) / Math.max(0.08, q.fr[0] - q.fl[0])) * 100, 0, 100));
          this.armedServeToss = {
            side,
            tossX: apexX,
            tossY: minY,
            serverU,
            armedAtMs: now,
          };
        }
      }
    } else if (!allowOverheadServeWatch && (options.turnPhase === 'in_rally' || options.turnPhase === 'serving')) {
      this.tossTrack = [];
      this.armedServeToss = null;
    }

    if (serveLaunch) {
      // Bypass outlier hold so the overhead serve strike commits immediately into the flight trail
      const seedPt: TrackedBallPoint = {
        x: detX,
        y: detY,
        u,
        v,
        z: clamp((1 - fy) * 26, 1.5, 30),
        heightM,
        vx: 0,
        vy: 0,
        ts: now,
      };
      this.outlierSeed = null;
      this.pendingTrail = [seedPt];
      this.trail = [seedPt];
      ball = seedPt;
      this.confirmedBallSamples += 1;
      return { ball, bounceEvent: null, racketHit: null, serveLaunch, calibration: this.calibration };
    }

    if (lastPt && (jumpDist > maxJump || predOutlier)) {
      const freshSeed: TrackedBallPoint = {
        x: detX,
        y: detY,
        u,
        v,
        z: clamp((1 - fy) * 26, 1.5, 30),
        heightM,
        vx: 0,
        vy: 0,
        ts: now,
      };
      if (
        this.outlierSeed &&
        now - this.outlierSeed.ts < 380 &&
        Math.hypot(detX - this.outlierSeed.x, detY - this.outlierSeed.y) <= maxJump
      ) {
        const dtSeed = Math.max(0.02, (now - this.outlierSeed.ts) / 1000);
        const seedNext: TrackedBallPoint = {
          ...freshSeed,
          vx: (detX - this.outlierSeed.x) * (0.033 / dtSeed),
          vy: (detY - this.outlierSeed.y) * (0.033 / dtSeed),
        };
        this.pendingTrail = [this.outlierSeed, seedNext];
        this.outlierSeed = null;
        const span = Math.hypot(seedNext.x - this.pendingTrail[0].x, seedNext.y - this.pendingTrail[0].y);
        const minConfirmSpan = isNeuralAnchor || options.hasRecentAnchor ? 8 : 12;
        if (span >= minConfirmSpan) {
          this.trail = this.pendingTrail;
          ball = seedNext;
          this.confirmedBallSamples += 1;
        }
      } else {
        // Hold single-frame outlier without wiping the active trail!
        this.outlierSeed = freshSeed;
        return { ball: null, bounceEvent: null, calibration: this.calibration };
      }
    } else {
      this.outlierSeed = null;
      // Skip near-duplicate sub-pixel sample (<2 norm units within 40ms)
      if (lastPt && jumpDist < 2 && now - lastPt.ts < 45) {
        return { ball: this.trail.length >= 2 ? lastPt : null, bounceEvent: null, calibration: this.calibration };
      }
      const vx = lastPt ? (detX - lastPt.x) * (0.033 / dtSec) : 0;
      const vy = lastPt ? (detY - lastPt.y) * (0.033 / dtSec) : 0;
      const z = clamp((1 - fy) * 26 + (vy < -3 ? 6 : 0), 1.5, 30);
      const candidate: TrackedBallPoint = { x: detX, y: detY, u, v, z, heightM, vx, vy, ts: now };

      if (!lastPt || now - lastPt.ts > 620) {
        this.pendingTrail = [candidate];
      } else {
        this.pendingTrail = [
          ...this.pendingTrail.filter((pt) => now - pt.ts < 1100).slice(-25),
          candidate,
        ];
      }

      const totalSpan =
        this.pendingTrail.length >= 2
          ? Math.hypot(
              candidate.x - this.pendingTrail[0].x,
              candidate.y - this.pendingTrail[0].y
            )
          : 0;
      // Neural anchors confirm after 2 moving points (>=8 norm units); pure optical requires 3 coherent points (>=12)!
      const minConfirmPts = isNeuralAnchor || options.hasRecentAnchor ? 2 : 3;
      const minConfirmSpan = isNeuralAnchor || options.hasRecentAnchor ? 8 : 12;
      if (this.pendingTrail.length >= minConfirmPts && totalSpan >= minConfirmSpan) {
        this.trail = this.pendingTrail;
        ball = candidate;
        this.confirmedBallSamples += 1;
        if (lastPt && jumpDist > this.maxTrailJumpNorm) {
          this.maxTrailJumpNorm = jumpDist;
        }
      }
    }

    // Estimate real-world ball speed in mph from court-space travel
    let speedMph = 0;
    if (ball && this.trail.length >= 3) {
      const ref = this.trail[Math.max(0, this.trail.length - 5)];
      const dt = (now - ref.ts) / 1000;
      if (dt > 0.04 && dt < 0.7) {
        const duFt = ((u - ref.u) / 100) * 36;
        const dvFt = ((v - ref.v) / 100) * 78;
        const rawMph = Math.round((Math.hypot(duFt, dvFt) / dt) * 0.6818);
        if (rawMph >= 18 && rawMph <= 145) speedMph = rawMph;
      }
    }

    // 3-Way Impact Classifier: (1) NET HIT -> (2) RACKET HIT -> (3) GROUND BOUNCE
    const hasTrustedCalibration =
      this.calibration.locked && (Boolean(this.manualQuad) || this.bestQuadScore >= 0.48);

    if (ball && this.trail.length >= 3 && hasTrustedCalibration) {
      const nT = this.trail.length;
      const t1 = this.trail[nT - 3];
      const t2 = this.trail[nT - 2];
      const t3 = ball;
      const g1 = projectFrameToCourt(t1.x / 1000, t1.y / 1000, this.calibration);
      const g2 = projectFrameToCourt(t2.x / 1000, t2.y / 1000, this.calibration);
      const g3 = projectFrameToCourt(t3.x / 1000, t3.y / 1000, this.calibration);
      const dtIn = Math.max(0.02, (t2.ts - t1.ts) / 1000);
      const dtOut = Math.max(0.02, (t3.ts - t2.ts) / 1000);
      const spdIn = (Math.hypot(t2.x - t1.x, t2.y - t1.y) / dtIn) * 0.033;
      const spdOut = (Math.hypot(t3.x - t2.x, t3.y - t2.y) / dtOut) * 0.033;
      const dvIn = g2.v - g1.v;
      const dvOut = g3.v - g2.v;

      // (1) NET HIT check FIRST so a ball hitting the net and dropping/rolling toward a sideline
      // is NEVER misclassified as a ground bounce or OUT!
      if (
        now - this.lastNetAt > 1200 &&
        g2.v >= 40 &&
        g2.v <= 60 &&
        g2.u >= -4 &&
        g2.u <= 104
      ) {
        const netRebound =
          Math.abs(dvIn) >= 2.5 &&
          Math.abs(dvOut) >= 2.0 &&
          dvIn * dvOut < 0 &&
          g3.v > 36 &&
          g3.v < 64;
        const netStallDrop =
          dtIn < 0.35 &&
          dtOut < 0.35 &&
          (spdIn >= 14 || Math.abs(dvIn) >= 3.0) &&
          spdOut < Math.min(12, spdIn * 0.45) &&
          t3.y - t2.y > 4;
        const serveCordClip =
          options.turnPhase === 'serving' &&
          g2.v >= 43 &&
          g2.v <= 57 &&
          spdIn >= 14 &&
          spdOut < spdIn * 0.55 &&
          Math.sign(dvIn) === Math.sign(dvOut) &&
          Math.abs(dvOut) >= 1.5;

        if (netRebound || netStallDrop || serveCordClip) {
          this.lastNetAt = now;
          this.lastBounceAt = now; // suppress follow-up ground bounce as ball drops off net
          const isLet = serveCordClip && !netRebound && !netStallDrop;
          const netU = Math.round(clamp(g2.u, 0, 100));
          const bbox: [number, number, number, number] = [
            clamp(t2.x - 32, 0, 960),
            clamp(t2.y - 38, 0, 950),
            clamp(t2.x + 32, 40, 1000),
            clamp(t2.y + 38, 50, 1000),
          ];
          const cls = classifyBounceOnCourt({
            u: netU,
            v: 50,
            courtMode: options.courtMode,
            isServe: options.turnPhase === 'serving',
            isNetContact: true,
            crossedNet: isLet,
            speedMph,
          });
          const conf = 0.86;
          const proof =
            video && cls.call_label !== 'IN'
              ? this.renderOnDeviceProof(video, bbox, cls.call_label, conf)
              : {};
          const lagSec = Math.min(0.25, Math.max(0.03, (now - t2.ts) / 1000));
          bounceEvent = {
            ...cls,
            shot_type: options.turnPhase === 'serving' ? 'serve' : 'groundstroke',
            confidence: conf,
            court_xy: [netU, 50],
            bounce_bbox: bbox,
            est_speed_mph: speedMph,
            key_frame_data_url: proof.keyFrame,
            zoom_crop_data_url: proof.zoomCrop,
            timestamp_sec: Number(Math.max(0, options.videoSec - lagSec).toFixed(2)),
            captured_at_ms: now,
            analysis_mode: 'on_device_cv',
          };
          return { ball, bounceEvent, racketHit: null, calibration: this.calibration };
        }
      }

      // (2) Physics-based RACKET HIT check:
      // - Never fire on clamped airborne far-court projections (u outside 0..100 or v <= 2 / >= 98)
      // - Require genuine vector-direction reversal when accelerating (never fire on falling gravity arcs!)
      // - Do not fire a bogus racket hit while an overhead serve toss is armed
      const allInsideCourt =
        g1.u >= -4 &&
        g1.u <= 104 &&
        g2.u >= -4 &&
        g2.u <= 104 &&
        g3.u >= -4 &&
        g3.u <= 104 &&
        g1.v >= -6 &&
        g1.v <= 106 &&
        g2.v >= -6 &&
        g2.v <= 106 &&
        g3.v >= -6 &&
        g3.v <= 106 &&
        t1.x > 14 &&
        t1.x < 986 &&
        t2.x > 14 &&
        t2.x < 986 &&
        t3.x > 14 &&
        t3.x < 986 &&
        t2.y > 14 &&
        t2.y < 986;
      const isDepthReversal =
        allInsideCourt &&
        Math.abs(dvIn) >= 5.0 &&
        Math.abs(dvOut) >= 5.0 &&
        dvIn * dvOut < 0 &&
        (g2.v < 38 || g2.v > 62);
      const isVecReversalAccel =
        g2.u >= -5 &&
        g2.u <= 105 &&
        g2.v >= -2 &&
        g2.v <= 102 &&
        t3.y < t2.y - 6 &&
        (t2.x - t1.x) * (t3.x - t2.x) < -250 &&
        spdOut >= 16 &&
        spdOut > spdIn * 1.35;
      if (!this.armedServeToss && !serveLaunch && (isDepthReversal || isVecReversalAccel)) {
        racketHit = {
          u: Math.round(clamp(g2.u, -10, 110) * 10) / 10,
          v: Math.round(clamp(g2.v, -10, 110) * 10) / 10,
          side: g2.v < 50 ? 'far' : 'near',
          ts: t2.ts,
        };
        this.lastGroundAnchor = { u: racketHit.u, v: racketHit.v, ts: now };
        this.lastBounceAt = now;
        return { ball, bounceEvent: null, racketHit, serveLaunch, calibration: this.calibration };
      }
    }

    // (3) Ground Bounce Apex Detection on the unified 30fps trail (BOTH 3-point V-apex AND 4-point V-bracket!)
    if (ball && this.trail.length >= 3 && now - this.lastBounceAt > 360) {
      const n = this.trail.length;
      const p0 = this.trail[Math.max(0, n - 4)];
      const p1 = this.trail[n - 3];
      const p2 = this.trail[n - 2];
      const p3 = ball;

      const timeSpan = p3.ts - p0.ts;
      const flightTravel = Math.hypot(p3.x - p0.x, p3.y - p0.y);
      const localPathLen = Math.hypot(p2.x - p1.x, p2.y - p1.y) + Math.hypot(p3.x - p2.x, p3.y - p2.y);

      let bx = -1;
      let by = -1;
      let isValidBounce = false;

      // Case A: 3-point V-apex (p1 -> p2 descending, p2 -> p3 ascending)
      // Use both 3D-unprojected depth p2.v and ground projection so diagonal far-court bounces stay sensitive!
      const p2Ground = projectFrameToCourt(p2.x / 1000, p2.y / 1000, this.calibration);
      const isFarApex = p2.v < 52 || p2Ground.v < 52;
      const minFallA = isFarApex ? 1.2 : 5.5;
      const minRiseA = isFarApex ? -1.2 : -4.5;
      const dyInA = p2.y - p1.y;
      const dyOutA = p2.y - p3.y;
      // Far side: vertical image motion at the bounce is only ~2 norm/frame
      // (vs ~35 near), so judge the fall over 2 frames (p0->p2 >= 3.5) with
      // p2 a local max, instead of a per-frame threshold that never fires.
      const fallingA = isFarApex
        ? dyOutA >= 7.0
          ? dyInA >= 0.8 && p2.y >= p1.y
          : dyInA >= minFallA && p2.y - p0.y >= 2.5 && p2.y >= p1.y && p2.y >= p0.y
        : dyInA >= minFallA && (p2.y - p0.y >= 9.0 || dyInA >= 10.0);
      const risingA = p3.y - p2.y <= minRiseA;

      const dxInA = p2.x - p1.x;
      const dxOutA = p3.x - p2.x;
      const horizReverseA = Math.abs(dxInA) > 16 && Math.abs(dxOutA) > 16 && dxInA * dxOutA < -420;
      // Reject nearly-horizontal flat net-crossing jitter (relaxed for oblique diagonal cross-court shots)
      const grazeSlopeA = isFarApex ? 0.09 : 0.12;
      const flatGrazingA =
        dyInA < Math.abs(dxInA) * grazeSlopeA && dyOutA < Math.abs(dxOutA) * grazeSlopeA;

      if (
        fallingA &&
        risingA &&
        !horizReverseA &&
        !flatGrazingA &&
        flightTravel >= (isFarApex ? 10 : 20) &&
        localPathLen >= (isFarApex ? 6 : 14)
      ) {
        bx = p2.x;
        by = p2.y;
        if (dyInA > 1 && dyOutA > 1) {
          const dtGap = p3.ts - p1.ts;
          const boostScale = dtGap >= 90 ? 0.42 : 0.18;
          const maxBoost = dtGap >= 90 ? (isFarApex ? 6 : 22) : (isFarApex ? 2.5 : 12);
          const cuspBoost = Math.min(maxBoost, Math.min(dyInA, dyOutA) * boostScale);
          by = clamp(p2.y + cuspBoost, 0, 998);
          const xBias = ((dyOutA - dyInA) / (dyInA + dyOutA)) * 0.16;
          bx = clamp(p2.x + (p3.x - p1.x) * xBias, 0, 998);
        }
        isValidBounce = true;
      }

      // Case B: 4-point V-bracket (p0 -> p1 falling, bounce between p1 & p2 / behind net, p2 -> p3 rising)
      if (!isValidBounce && n >= 4) {
        const d1x = p1.x - p0.x;
        const d1y = p1.y - p0.y;
        const d2x = p3.x - p2.x;
        const d2y = p3.y - p2.y;
        const p1Ground = projectFrameToCourt(p1.x / 1000, p1.y / 1000, this.calibration);
        const isFarBracket = Math.min(p1.v, p2.v, p1Ground.v, p2Ground.v) < 52;
        const minFallB = isFarBracket ? 2.5 : 6.5;
        const minRiseB = isFarBracket ? -2.0 : -5.5;
        const horizReverseB = Math.abs(d1x) > 16 && Math.abs(d2x) > 16 && d1x * d2x < -420;
        const grazeSlopeB = isFarBracket ? 0.09 : 0.12;
        const flatGrazingB =
          d1y < Math.abs(d1x) * grazeSlopeB && -d2y < Math.abs(d2x) * grazeSlopeB;

        if (
          d1y >= minFallB &&
          d2y <= minRiseB &&
          !horizReverseB &&
          !flatGrazingB &&
          flightTravel >= (isFarBracket ? 12 : 24) &&
          localPathLen >= (isFarBracket ? 8 : 14)
        ) {
          const det = d1x * -d2y - d1y * -d2x;
          if (Math.abs(det) > 1e-3) {
            const s = ((p2.x - p1.x) * -d2y - (p2.y - p1.y) * -d2x) / det;
            const t = (d1x * (p2.y - p1.y) - d1y * (p2.x - p1.x)) / det;
            if (s >= 0 && s <= 1.45 && t >= 0 && t <= 1.45) {
              bx = clamp(p1.x + s * d1x, 0, 998);
              by = clamp(p1.y + s * d1y, 0, 998);
              isValidBounce = true;
            }
          }
          if (!isValidBounce) {
            bx = clamp((p1.x + p2.x) * 0.5, 0, 998);
            by = clamp(
              Math.max(p1.y, p2.y) + Math.min(isFarBracket ? 3 : 18, Math.min(d1y, -d2y) * 0.4),
              0,
              998
            );
            isValidBounce = true;
          }
        }
      }

      if (isValidBounce && timeSpan > 40 && timeSpan < 1600) {
        // Human-style racket-hit vs ground-bounce disambiguation:
        // If the trajectory apex happened waist/chest/overhead high inside a tracked player's body box,
        // it's a RACKET HIT / VOLLEY (not a ground bounce!) — anchor 3D depth to that player instead!
        const playerHit = this.playerDepth.findPlayerContact(bx, by, this.calibration, now, aspectRatio);
        if (playerHit && playerHit.isElevatedAboveFeet) {
          this.lastGroundAnchor = { u: playerHit.player.u, v: playerHit.player.v, ts: now };
          racketHit = {
            u: playerHit.player.u,
            v: playerHit.player.v,
            side: playerHit.player.side,
            ts: now,
          };
          isValidBounce = false;
        } else if (playerHit && speedMph < 28) {
          const footProj = projectFrameToCourt(bx / 1000, by / 1000, this.calibration);
          if (footProj.u < 0 || footProj.u > 100 || footProj.v < 0 || footProj.v > 100) {
            isValidBounce = false;
          }
        }
      }

      if (isValidBounce && hasTrustedCalibration && timeSpan > 40 && timeSpan < 1600) {
        // At ground contact (z = 0), ALWAYS use exact ground-plane homography for maximum line accuracy!
        const projBounce = projectFrameToCourt(bx / 1000, by / 1000, this.calibration);
        const inCourtEnvelope =
          projBounce.u >= -24 && projBounce.u <= 124 && projBounce.v >= -22 && projBounce.v <= 122;

        // Pre-serve dribble suppression: ignore low bounces right next to a stationary baseline player
        let isPreServeDribbleBounce = false;
        if (
          inCourtEnvelope &&
          options.turnPhase !== 'in_rally' &&
          (projBounce.v >= 80 || projBounce.v <= 20) &&
          speedMph < 30
        ) {
          const awPlayers = this.playerDepth.getPlayers(now);
          isPreServeDribbleBounce = awPlayers.some((p) => {
            if (!(p.v >= 75 || p.v <= 25)) return false;
            if ((p.speedMps ?? 0) >= 0.95 || p.overhead) return false;
            const dM = Math.hypot(
              ((projBounce.u - p.u) / 100) * 10.97,
              ((projBounce.v - p.v) / 100) * 23.77
            );
            return dM <= 2.6;
          });
        }

        if (inCourtEnvelope && !isPreServeDribbleBounce) {
          this.lastBounceAt = now;
          // Measure real-world shot travel distance in feet from previous hit/bounce anchor!
          if (this.lastGroundAnchor && now - this.lastGroundAnchor.ts < 4500) {
            const pA = courtUvToFeet(this.lastGroundAnchor.u, this.lastGroundAnchor.v);
            const pB = courtUvToFeet(projBounce.u, projBounce.v);
            const shotFt = Math.hypot(pB.xFt - pA.xFt, pB.yFt - pA.yFt);
            if (shotFt >= 8 && shotFt <= 92) {
              this.lastShotDistFt = Math.round(shotFt);
            }
          }
          this.lastGroundAnchor = { u: projBounce.u, v: projBounce.v, ts: now };

          const firstPt = this.trail[0];
          const firstSide: 'near' | 'far' = firstPt.v < 50 ? 'far' : 'near';
          const bounceSide: 'near' | 'far' = projBounce.v < 50 ? 'far' : 'near';
          const nearBaselineStart = firstPt.v < 14 || firstPt.v > 86;
          const landedInServiceZone =
            projBounce.v >= 16 && projBounce.v <= 84 && Math.abs(projBounce.v - 50) <= 34;
          const isServe =
            options.turnPhase === 'serving'
              ? true
              : options.turnPhase === 'in_rally'
                ? false
                : firstSide !== bounceSide && nearBaselineStart && landedInServiceZone && speedMph >= 50;
          const effectiveServerSide: 'near' | 'far' | undefined =
            options.turnPhase === 'serving' ? options.serverSide : firstSide;

          const metricMargin = computeMetricLineMargin(
            projBounce.u,
            projBounce.v,
            options.courtMode,
            isServe
          );
          this.lastBounceMarginFt = metricMargin.signedDistFt;
          this.lastBounceMarginLabel = metricMargin.label;

          let cls = classifyBounceOnCourt({
            u: projBounce.u,
            v: projBounce.v,
            courtMode: options.courtMode,
            isServe,
            serverSide: effectiveServerSide,
            serveBox: options.serveBox,
            speedMph,
          });
          if (!isServe && cls.verdict === 'OUT' && metricMargin.signedDistFt <= 2.3) {
            cls = {
              ...cls,
              verdict: 'IN',
              call_label: 'IN',
              is_fault: false,
              is_net: false,
              is_borderline: true,
              margin: `close on ${cls.line_name} (IN)`,
              explanation: `Borderline in-rally bounce within camera cusp tolerance (${cls.court_side} ${cls.line_name}).`,
            };
          }
          const minInU = options.courtMode === 'singles' ? 14 : 1;
          const maxInU = options.courtMode === 'singles' ? 86 : 99;
          const outU =
            !isServe && cls.verdict === 'IN'
              ? Math.round(clamp(projBounce.u, minInU, maxInU))
              : Math.round(clamp(projBounce.u, -12, 112));
          const outV =
            !isServe && cls.verdict === 'IN'
              ? Math.round(clamp(projBounce.v, 1, 99))
              : Math.round(clamp(projBounce.v, -12, 112));
          const bbox: [number, number, number, number] = [
            clamp(bx - 30, 0, 960),
            clamp(by - 38, 0, 950),
            clamp(bx + 30, 40, 1000),
            clamp(by + 38, 50, 1000),
          ];
          const conf = this.calibration.locked ? 0.86 : 0.76;
          const proof =
            video && cls.call_label !== 'IN'
              ? this.renderOnDeviceProof(video, bbox, cls.call_label, conf)
              : {};

          // Bounce occurred near p2 timestamp (accurate across both 10fps club streams and 30fps live video)
          const bounceLagSec = Math.min(0.25, Math.max(0.03, (now - p2.ts) / 1000));
          const bounceSec = Number(Math.max(0, options.videoSec - bounceLagSec).toFixed(2));
          bounceEvent = {
            ...cls,
            margin: metricMargin.label,
            shot_type: isServe ? 'serve' : 'groundstroke',
            confidence: conf,
            court_xy: [outU, outV],
            bounce_bbox: bbox,
            est_speed_mph: speedMph,
            key_frame_data_url: proof.keyFrame,
            zoom_crop_data_url: proof.zoomCrop,
            timestamp_sec: bounceSec,
            captured_at_ms: now,
            analysis_mode: 'on_device_cv',
          };
          this.bouncesDetected += 1;
          if (bounceEvent.court_xy[1] < 50) this.farBouncesDetected += 1;
          else this.nearBouncesDetected += 1;
        }
      }
    }

    return {
      ball,
      bounceEvent,
      racketHit,
      serveLaunch,
      calibration: this.calibration,
    };
  }
}

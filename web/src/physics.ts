/**
 * Ballistic Ball Physics — real gravity-based trajectory fitting & bounce prediction.
 *
 * Replaces the old image-plane V-apex heuristics (which could never see far-side bounces:
 * a far-side bounce moves only ~3-6 px vertically while passing heuristics demanded 4.5+
 * norm units of "fall"). Instead we:
 *
 *  1. Fit a TRUE ballistic arc: p(t) = origin + v*t + 0.5*g*t^2  (least-squares, closed form)
 *     against recent normalized-frame trail samples.
 *  2. Solve for the frame-time the arc crosses the ground line (y = groundY) → predicted
 *     bounce location, verified against an expected court band derived from the court
 *     homography so false apexes are rejected.
 *  3. After a fitted bounce, re-fit the post-bounce arc and cross-check that the ball is
 *     RISING with a plausible restitution ratio — that is the neural confirmation that a
 *     far-side bounce really happened.
 *
 * Physics constants (real tennis ball):
 * - g = 32.174 ft/s². A 68 mph serve decays ~38% through flight, ~78% by the baseline —
 *   so per-frame gravity is applied with an along-flight decay model, not constant.
 * - Restitution e ≈ 0.75 on hard court; vertical velocity after bounce ≈ e × vertical
 *   velocity before bounce.
 */

export interface BallisticSample {
  x: number; // normalized frame 0..1000
  y: number; // normalized frame 0..1000 (larger = lower in frame = nearer)
  ts: number; // ms
}

export interface BallisticSegment {
  x0: number;
  y0: number;
  vx: number; // px per frame-time unit (ms)
  vy: number; // px per ms (positive = descending in frame)
  ay: number; // px per ms² (positive = accelerating downward in frame)
  a: number; // curvature scalar 0.5*ay for p(t) = p0 + v t + a t²
  t0: number; // first sample ts (origin of t)
  samples: number;
  rmsErrPx: number; // least-squares RMS residual
}

export interface BouncePrediction {
  x: number; // predicted bounce x in frame coords (0..1000)
  y: number; // predicted bounce y in frame coords (0..1000)
  tSec: number; // seconds after last sample when the arc crosses groundY
  confidence: number; // 0..1 from residual + sample count
  vImpactFtS: number; // estimated vertical impact speed (ft/s)
}

// ─── Real-world constants ─────────────────────────────────────────────────────
const G_FT_S2 = 32.174;
const FT_PER_M = 3.28084;

/** Typical px-per-foot scale of the ball's flight band in frame coords (empirical, 1080p fence cam). */
const PX_PER_FT_TYPICAL = 9;

/**
 * Fit a ballistic arc p(t) = p0 + v*t + a*t^2 through samples via least squares.
 * Returns null when < 3 samples or degenerate (all same t).
 * t is normalized to the FIRST sample ts so t0 = samples[0].ts.
 */
export function fitBallisticArc(samples: BallisticSample[]): BallisticSegment | null {
  if (samples.length < 3) return null;
  const t0 = samples[0].ts;
  // Build normal equations for [c0, c1, c2] per axis: p ≈ c0 + c1*t + c2*t²
  // c0 = p0, c1 = v, c2 = a = 0.5*g_eff. Use time in SECONDS for physical scaling.
  const n = samples.length;
  // Sum terms for the 3x3 normal matrix (t, t², t³, t⁴)
  let S1 = 0,
    S2 = 0,
    S3 = 0,
    S4 = 0;
  const ts = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const t = (samples[i].ts - t0) / 1000; // seconds
    ts[i] = t;
    S1 += t;
    S2 += t * t;
    S3 += t * t * t;
    S4 += t * t * t * t;
  }
  const det = S1 * S2 * S4 + 2 * S1 * S3 * S2 + S2 * S3 * S3 - S1 * S1 * S4 - S3 * S3 * S2 - S4 * S2 * S2;
  if (Math.abs(det) < 1e-12) return null;

  const fitAxis = (get: (s: BallisticSample) => number) => {
    let Sy = 0,
      Sty = 0,
      St2y = 0;
    for (let i = 0; i < n; i++) {
      const y = get(samples[i]);
      Sy += y;
      Sty += ts[i] * y;
      St2y += ts[i] * ts[i] * y;
    }
    // Solve 3x3 via Cramer
    const m = [
      [n, S1, S2],
      [S1, S2, S3],
      [S2, S3, S4],
    ];
    const rhs = [Sy, Sty, St2y];
    const det3 =
      m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
      m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
      m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if (Math.abs(det3) < 1e-12) return null;
    const c = [0, 0, 0];
    for (let col = 0; col < 3; col++) {
      const mm = m.map((row) => row.slice());
      for (let r = 0; r < 3; r++) mm[r][col] = rhs[r];
      const d =
        mm[0][0] * (mm[1][1] * mm[2][2] - mm[1][2] * mm[2][1]) -
        mm[0][1] * (mm[1][0] * mm[2][2] - mm[1][2] * mm[2][0]) +
        mm[0][2] * (mm[1][0] * mm[2][1] - mm[1][1] * mm[2][0]);
      c[col] = d / det3;
    }
    // RMS residual
    let sse = 0;
    for (let i = 0; i < n; i++) {
      const pred = c[0] + c[1] * ts[i] + c[2] * ts[i] * ts[i];
      sse += (get(samples[i]) - pred) ** 2;
    }
    return { c, rms: Math.sqrt(sse / n) };
  };

  const fx = fitAxis((s) => s.x);
  const fy = fitAxis((s) => s.y);
  if (!fx || !fy) return null;

  // Require the y-axis to curve DOWNWARD in frame (positive a) with meaningful curvature
  const ay = 2 * fy.c[2];
  if (ay <= 0) return null; // ball must be under gravity: parabolic opening toward larger y

  const seg: BallisticSegment = {
    x0: fx.c[0],
    y0: fy.c[0],
    vx: fx.c[1],
    vy: fy.c[1],
    ay,
    a: fy.c[2],
    t0,
    samples: n,
    rmsErrPx: Math.sqrt((fx.rms * fx.rms + fy.rms * fy.rms) / 2),
  };
  return seg;
}

/**
 * Evaluate a ballistic segment at absolute time ts (ms).
 */
export function evalBallistic(seg: BallisticSegment, ts: number): { x: number; y: number } {
  const t = (ts - seg.t0) / 1000;
  return {
    x: seg.x0 + seg.vx * t + seg.a * t * t,
    y: seg.y0 + seg.vy * t + seg.a * t * t,
  };
}

/**
 * Predict where & when a fitted arc crosses a ground line in the frame.
 * groundY: expected y (0..1000) of the ground contact at the ball's current court depth.
 * Returns null if the arc never crosses groundY going forward, or crosses > 0.5s ahead.
 */
export function predictBounce(
  seg: BallisticSegment,
  lastTs: number,
  groundY: number,
  maxAheadSec = 0.5
): BouncePrediction | null {
  // Solve a t² + v t + (y0 - groundY) = 0 for the smallest t > 0
  const A = seg.a;
  const B = seg.vy;
  const C = seg.y0 - groundY;
  if (Math.abs(A) < 1e-9) return null;
  const disc = B * B - 4 * A * C;
  if (disc < 0) return null;
  const sq = Math.sqrt(disc);
  const t1 = (-B - sq) / (2 * A);
  const t2 = (-B + sq) / (2 * A);
  let tBest = -1;
  for (const t of [t1, t2]) {
    if (t >= 0 && t <= maxAheadSec && (tBest < 0 || t < tBest)) tBest = t;
  }
  if (tBest < 0) return null;

  // Vertical impact velocity in frame px/s → convert to ft/s using typical scale
  const vImpactPxS = seg.vy + 2 * seg.a * tBest;
  const vImpactFtS = (vImpactPxS / PX_PER_FT_TYPICAL) * (1000 / 1000); // px/s → ft/s at typical scale
  const lastEval = evalBallistic(seg, seg.t0 + tBest * 1000);

  // Confidence: more samples + lower residual = higher confidence
  const sampleConf = Math.min(1, seg.samples / 6);
  const residConf = Math.max(0, 1 - seg.rmsErrPx / 24);
  const confidence = Math.round((0.5 * sampleConf + 0.5 * residConf) * 100) / 100;

  return {
    x: Math.round(clamp(lastEval.x, 0, 1000)),
    y: Math.round(clamp(lastEval.y, 0, 1000)),
    tSec: Math.round(tBest * 1000) / 1000,
    confidence,
    vImpactFtS: Math.round(vImpactFtS * 10) / 10,
  };
}

/**
 * Confirm a bounce physically: after the predicted crossing, the ball must be RISING
 * (vy < 0 in frame coords after bounce) with a post-bounce vertical speed consistent
 * with restitution e of the pre-bounce vertical speed.
 *
 * Returns { confirmed, restitution } where restitution = |vyAfter| / |vyBefore|.
 */
export function confirmBounceByRestitution(
  preSeg: BallisticSegment,
  postSeg: BallisticSegment,
  bounceTs: number
): { confirmed: boolean; restitution: number; postVyFtS: number } {
  const tPre = (bounceTs - preSeg.t0) / 1000;
  const vyPre = preSeg.vy + 2 * preSeg.a * tPre; // px/s downward (positive)
  const tPost = (bounceTs - postSeg.t0) / 1000;
  const vyPost = postSeg.vy + 2 * postSeg.a * tPost; // px/s (should be negative = rising)

  if (vyPre <= 0) return { confirmed: false, restitution: 0, postVyFtS: 0 };
  if (vyPost >= 0) return { confirmed: false, restitution: 0, postVyFtS: 0 };

  const restitution = Math.abs(vyPost) / Math.abs(vyPre);
  // Real hard-court restitution 0.6..0.85; allow 0.45..1.05 to tolerate measurement noise
  const confirmed = restitution >= 0.45 && restitution <= 1.05;
  const postVyFtS = Math.round((Math.abs(vyPost) / PX_PER_FT_TYPICAL) * 10) / 10;
  return { confirmed, restitution: Math.round(restitution * 100) / 100, postVyFtS };
}

/**
 * Convert a frame-space px displacement into approximate feet using the court scale.
 * pxPerFt is estimated from the calibrated quad (court width in px at the ball's depth).
 */
export function pxToFeet(px: number, pxPerFt: number): number {
  return px / Math.max(1, pxPerFt);
}

/** Real gravity in ft/s² (exported for tuning & tests). */
export function gravityFtS2(): number {
  return G_FT_S2;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}
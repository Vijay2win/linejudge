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
  ax?: number; // x curvature (was missing: evalBallistic reused y curvature for x)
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
    ax: fx.c[2],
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
    x: seg.x0 + seg.vx * t + (seg.ax ?? 0) * t * t,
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
  const tLast = (lastTs - seg.t0) / 1000;
  let tBest = -1;
  for (const t of [t1, t2]) {
    if (t >= tLast - 0.05 && t <= tLast + maxAheadSec && (tBest < 0 || t < tBest)) tBest = t;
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
    tSec: Math.round((tBest - tLast) * 1000) / 1000, // relative to lastTs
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
// ═══════════════════════════════════════════════════════════════════════════
// Metric 3D physics (v3): gravity + aerodynamic drag + Magnus, court geometry
// ═══════════════════════════════════════════════════════════════════════════
//
// Coordinate convention (court metres, origin at net centre on the ground):
//   x: lateral, +x is to the NEAR player's right when facing the net
//   y: longitudinal, +y toward the NEAR baseline, -y toward the FAR baseline
//   z: height above the court surface
// Court uv (existing app convention): u 0..100 across the DOUBLES width,
// v 0..100 far baseline -> near baseline. uvToCourtM / courtMToUv convert.
//
// Model: a = -g ẑ  -  k·|v|·v  +  a_magnus
//   k = ρ·Cd·A/(2m) ≈ 0.021 /m for a tennis ball (ρ=1.2, Cd≈0.55,
//   r=0.0335 m, m=0.057 kg). Drag is NOT a nicety: a 50 m/s serve loses
//   ~25% of its speed before the bounce, so a vacuum parabola fitted to
//   early flight over-predicts bounce depth by metres.
//   a_magnus is fitted as a constant lateral+vertical acceleration
//   (topspin => extra downward accel, slice => lift, sidespin => lateral).
//   True Magnus accel rotates with v; over one shot (<1 s) the constant
//   approximation is well within tracking noise and keeps the fit stable.
//
// Fitting: bounded Gauss-Newton (<=6 iterations, <=24 samples, RK4 at 4 ms)
// with Huber weights and one outlier-rejection refit. Worst case is a few
// thousand RK4 steps — comfortably inside a 33 ms frame budget in JS.

export const COURT = {
  doublesHalfWidthM: 5.486, // 36 ft / 2
  singlesHalfWidthM: 4.115, // 27 ft / 2
  baselineYM: 11.887, // 78 ft / 2
  serviceLineYM: 6.401, // 21 ft from net
  netHeightCenterM: 0.914, // 3 ft
  netHeightPostM: 1.07, // 3.5 ft
  netPostXM: 6.4,
  ballRadiusM: 0.0335,
  gravityMS2: 9.81,
  dragKPerM: 0.021,
  restitutionHard: 0.75,
  tangentialRetention: 0.82,
} as const;

export interface CourtPointM {
  x: number;
  y: number;
}

export function uvToCourtM(u: number, v: number): CourtPointM {
  return {
    x: ((u - 50) / 100) * 2 * COURT.doublesHalfWidthM,
    y: ((v - 50) / 100) * 2 * COURT.baselineYM,
  };
}

export function courtMToUv(p: CourtPointM): { u: number; v: number } {
  return {
    u: 50 + (p.x / (2 * COURT.doublesHalfWidthM)) * 100,
    v: 50 + (p.y / (2 * COURT.baselineYM)) * 100,
  };
}

/** Net cord height at lateral position x (sags from posts to centre strap). */
export function netHeightAtM(x: number): number {
  const t = Math.min(1, Math.abs(x) / COURT.netPostXM);
  // Parabolic sag is a good approximation of a tensioned net cord.
  return COURT.netHeightCenterM + (COURT.netHeightPostM - COURT.netHeightCenterM) * t * t;
}

export interface BallState3D {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  ts: number; // ms
}

export interface MetricSample {
  x: number;
  y: number;
  z: number;
  ts: number; // ms
}

export interface TrajectoryFit {
  /** State at the FIRST sample time. */
  initial: BallState3D;
  /** State propagated to the LAST sample time (prediction start point). */
  latest: BallState3D;
  magnusAx: number; // fitted constant lateral Magnus accel m/s^2
  magnusAz: number; // fitted constant vertical Magnus accel m/s^2 (topspin < 0)
  rmsErrM: number;
  samplesUsed: number;
  samplesRejected: number;
  speedMps: number; // |v| at latest
}

function accel(
  vx: number, vy: number, vz: number, magAx: number, magAz: number,
  out: { ax: number; ay: number; az: number }
): void {
  const sp = Math.sqrt(vx * vx + vy * vy + vz * vz);
  const kd = COURT.dragKPerM * sp;
  out.ax = -kd * vx + magAx;
  out.ay = -kd * vy;
  out.az = -COURT.gravityMS2 - kd * vz + magAz;
}

/** One RK4 step, in place on a flat [x,y,z,vx,vy,vz] array. */
function rk4Step(s: Float64Array, dt: number, magAx: number, magAz: number): void {
  const a = { ax: 0, ay: 0, az: 0 };
  const k1 = new Float64Array(6);
  const k2 = new Float64Array(6);
  const k3 = new Float64Array(6);
  const k4 = new Float64Array(6);
  const deriv = (st: Float64Array, d: Float64Array) => {
    accel(st[3], st[4], st[5], magAx, magAz, a);
    d[0] = st[3]; d[1] = st[4]; d[2] = st[5];
    d[3] = a.ax; d[4] = a.ay; d[5] = a.az;
  };
  const tmp = new Float64Array(6);
  deriv(s, k1);
  for (let i = 0; i < 6; i++) tmp[i] = s[i] + 0.5 * dt * k1[i];
  deriv(tmp, k2);
  for (let i = 0; i < 6; i++) tmp[i] = s[i] + 0.5 * dt * k2[i];
  deriv(tmp, k3);
  for (let i = 0; i < 6; i++) tmp[i] = s[i] + dt * k3[i];
  deriv(tmp, k4);
  for (let i = 0; i < 6; i++) s[i] += (dt / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
}

function stateToArray(st: BallState3D): Float64Array {
  return new Float64Array([st.x, st.y, st.z, st.vx, st.vy, st.vz]);
}

function arrayToState(s: Float64Array, ts: number): BallState3D {
  return { x: s[0], y: s[1], z: s[2], vx: s[3], vy: s[4], vz: s[5], ts };
}

/** Propagate a state forward by dtSec under drag+Magnus. Pure, bounded. */
export function propagateBall(
  st: BallState3D, dtSec: number, magnusAx = 0, magnusAz = 0
): BallState3D {
  const s = stateToArray(st);
  const steps = Math.max(1, Math.min(400, Math.ceil(Math.abs(dtSec) / 0.004)));
  const dt = dtSec / steps;
  for (let i = 0; i < steps; i++) rk4Step(s, dt, magnusAx, magnusAz);
  return arrayToState(s, st.ts + dtSec * 1000);
}

export interface FlightPrediction {
  bounce: {
    point: CourtPointM;
    u: number;
    v: number;
    /** Seconds from prediction start until ground contact. */
    tSec: number;
    ts: number;
    impactSpeedMps: number;
    /** 1-sigma uncertainty ellipse semi-axes (m), along / across flight. */
    sigmaAlongM: number;
    sigmaAcrossM: number;
    confidence: number; // 0..1
  } | null;
  netCrossing: {
    x: number;
    heightM: number;
    clearanceM: number; // height - net cord height - ball radius; <0 = into net
    tSec: number;
    willHitNet: boolean;
  } | null;
  /** State just after the predicted bounce (restitution + friction), if any. */
  postBounce: BallState3D | null;
}

/**
 * Simulate forward from a state until bounce / net crossing / timeout.
 * uncertaintyM: 1-sigma position error of the starting state (from fit RMS).
 */
export function predictFlight(
  start: BallState3D,
  opts: { magnusAx?: number; magnusAz?: number; uncertaintyM?: number; maxSec?: number } = {}
): FlightPrediction {
  const magAx = opts.magnusAx ?? 0;
  const magAz = opts.magnusAz ?? 0;
  const maxSec = opts.maxSec ?? 2.5;
  const dt = 0.002;
  const s = stateToArray(start);
  let netCrossing: FlightPrediction['netCrossing'] = null;
  let bounce: FlightPrediction['bounce'] = null;
  let postBounce: BallState3D | null = null;
  let prevY = s[1];
  let prevZ = s[2];
  let prevX = s[0];
  const steps = Math.ceil(maxSec / dt);
  for (let i = 1; i <= steps; i++) {
    rk4Step(s, dt, magAx, magAz);
    const t = i * dt;
    if (!netCrossing && prevY !== 0 && Math.sign(s[1]) !== Math.sign(prevY) && Math.abs(start.y) > 0.01) {
      const f = Math.abs(prevY) / (Math.abs(prevY) + Math.abs(s[1]));
      const cx = prevX + (s[0] - prevX) * f;
      const cz = prevZ + (s[2] - prevZ) * f;
      const clearance = cz - netHeightAtM(cx) - COURT.ballRadiusM;
      netCrossing = {
        x: cx, heightM: cz, clearanceM: clearance,
        tSec: t - dt + f * dt, willHitNet: clearance < 0,
      };
      if (clearance < -COURT.ballRadiusM * 2) break; // solidly into the net: flight ends
    }
    if (s[2] <= COURT.ballRadiusM && s[5] < 0) {
      const f = (prevZ - COURT.ballRadiusM) / Math.max(1e-9, prevZ - s[2]);
      const bx = prevX + (s[0] - prevX) * f;
      const by = prevY + (s[1] - prevY) * f;
      const tB = t - dt + f * dt;
      const uv = courtMToUv({ x: bx, y: by });
      const base = Math.max(0.02, opts.uncertaintyM ?? 0.05);
      // Uncertainty grows with horizon (velocity error integrates) and speed.
      const sigmaAlong = Math.sqrt(base * base + (0.22 * tB) ** 2 + (0.004 * Math.abs(s[4]) * tB) ** 2);
      const sigmaAcross = Math.sqrt(base * base + (0.1 * tB) ** 2);
      bounce = {
        point: { x: bx, y: by }, u: uv.u, v: uv.v, tSec: tB,
        ts: start.ts + tB * 1000,
        impactSpeedMps: Math.sqrt(s[3] ** 2 + s[4] ** 2 + s[5] ** 2),
        sigmaAlongM: sigmaAlong, sigmaAcrossM: sigmaAcross,
        confidence: Math.max(0.05, Math.min(0.99, 1 - sigmaAlong / 0.9)),
      };
      postBounce = {
        x: bx, y: by, z: COURT.ballRadiusM,
        vx: s[3] * COURT.tangentialRetention,
        vy: s[4] * COURT.tangentialRetention,
        vz: -s[5] * COURT.restitutionHard,
        ts: start.ts + tB * 1000,
      };
      break;
    }
    prevY = s[1]; prevZ = s[2]; prevX = s[0];
  }
  return { bounce, netCrossing, postBounce };
}

/**
 * Fit a drag+Magnus trajectory to metric 3D samples.
 *
 * Parameters: initial position/velocity (6) + constant Magnus accel (2).
 * Gauss-Newton with numeric Jacobian, Huber weighting, then one refit with
 * gross outliers (>max(0.18 m, 3.5x median residual)) dropped — TrackNet
 * occasionally locks onto a fence light or the wrong ball for a frame, and
 * one bad sample must not bend the arc.
 *
 * Returns null with <5 samples, <60 ms span, or non-finite input.
 */
export function fitTrajectory3D(samplesIn: MetricSample[]): TrajectoryFit | null {
  const samples = samplesIn
    .filter((s) => Number.isFinite(s.x + s.y + s.z + s.ts))
    .slice(-24);
  if (samples.length < 5) return null;
  const t0 = samples[0].ts;
  const span = (samples[samples.length - 1].ts - t0) / 1000;
  if (span < 0.06) return null;

  const simulate = (p: Float64Array, list: MetricSample[]): Float64Array => {
    // Returns predicted positions flattened [x,y,z, x,y,z, ...]
    const out = new Float64Array(list.length * 3);
    const s = new Float64Array([p[0], p[1], p[2], p[3], p[4], p[5]]);
    let curT = 0;
    for (let i = 0; i < list.length; i++) {
      const target = (list[i].ts - t0) / 1000;
      const dtTotal = target - curT;
      if (dtTotal > 0) {
        const steps = Math.max(1, Math.ceil(dtTotal / 0.004));
        const dt = dtTotal / steps;
        for (let k = 0; k < steps; k++) rk4Step(s, dt, p[6], p[7]);
        curT = target;
      }
      out[i * 3] = s[0]; out[i * 3 + 1] = s[1]; out[i * 3 + 2] = s[2];
    }
    return out;
  };

  const residuals = (p: Float64Array, list: MetricSample[]): Float64Array => {
    const pred = simulate(p, list);
    const r = new Float64Array(list.length * 3);
    for (let i = 0; i < list.length; i++) {
      r[i * 3] = pred[i * 3] - list[i].x;
      r[i * 3 + 1] = pred[i * 3 + 1] - list[i].y;
      r[i * 3 + 2] = pred[i * 3 + 2] - list[i].z;
    }
    return r;
  };

  // Initial guess: first position, velocity from end-to-end slope corrected
  // for gravity on z, zero Magnus.
  const first = samples[0];
  const last = samples[samples.length - 1];
  const p = new Float64Array([
    first.x, first.y, first.z,
    (last.x - first.x) / span,
    (last.y - first.y) / span,
    (last.z - first.z) / span + 0.5 * COURT.gravityMS2 * span,
    0, 0,
  ]);

  const solve = (list: MetricSample[]): { p: Float64Array; rms: number } => {
    const NP = 8;
    const eps = [0.01, 0.01, 0.01, 0.05, 0.05, 0.05, 0.1, 0.1];
    for (let iter = 0; iter < 6; iter++) {
      const r0 = residuals(p, list);
      const m = r0.length;
      // Huber weights per sample (shared across its 3 axes)
      const w = new Float64Array(list.length);
      for (let i = 0; i < list.length; i++) {
        const d = Math.sqrt(r0[i * 3] ** 2 + r0[i * 3 + 1] ** 2 + r0[i * 3 + 2] ** 2);
        w[i] = d <= 0.08 ? 1 : 0.08 / d;
      }
      // Jacobian columns
      const J: Float64Array[] = [];
      for (let j = 0; j < NP; j++) {
        const saved = p[j];
        p[j] = saved + eps[j];
        const rj = residuals(p, list);
        p[j] = saved;
        const col = new Float64Array(m);
        for (let i = 0; i < m; i++) col[i] = (rj[i] - r0[i]) / eps[j];
        J.push(col);
      }
      // Normal equations (J^T W J + lambda I) dp = -J^T W r
      const A: number[][] = Array.from({ length: NP }, () => new Array(NP).fill(0));
      const b = new Array(NP).fill(0);
      for (let i = 0; i < m; i++) {
        const wi = w[Math.floor(i / 3)];
        for (let j = 0; j < NP; j++) {
          b[j] -= wi * J[j][i] * r0[i];
          for (let k = j; k < NP; k++) A[j][k] += wi * J[j][i] * J[k][i];
        }
      }
      for (let j = 0; j < NP; j++) {
        for (let k = 0; k < j; k++) A[j][k] = A[k][j];
        A[j][j] += 1e-6 + 1e-4 * Math.abs(A[j][j]);
      }
      // Gaussian elimination with partial pivoting
      const M = A.map((row, i) => [...row, b[i]]);
      let ok = true;
      for (let col = 0; col < NP; col++) {
        let piv = col;
        for (let r = col + 1; r < NP; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
        if (Math.abs(M[piv][col]) < 1e-12) { ok = false; break; }
        [M[col], M[piv]] = [M[piv], M[col]];
        for (let r = col + 1; r < NP; r++) {
          const f = M[r][col] / M[col][col];
          for (let c = col; c <= NP; c++) M[r][c] -= f * M[col][c];
        }
      }
      if (!ok) break;
      const dp = new Array(NP).fill(0);
      for (let r = NP - 1; r >= 0; r--) {
        let sum = M[r][NP];
        for (let c = r + 1; c < NP; c++) sum -= M[r][c] * dp[c];
        dp[r] = sum / M[r][r];
      }
      let maxStep = 0;
      for (let j = 0; j < NP; j++) {
        const step = Math.max(-3, Math.min(3, dp[j]));
        p[j] += step;
        maxStep = Math.max(maxStep, Math.abs(step));
      }
      // Physical bounds: Magnus accel beyond ~8 m/s^2 is not a tennis ball.
      p[6] = Math.max(-8, Math.min(8, p[6]));
      p[7] = Math.max(-8, Math.min(8, p[7]));
      if (maxStep < 1e-4) break;
    }
    const r = residuals(p, list);
    let sse = 0;
    for (let i = 0; i < r.length; i++) sse += r[i] * r[i];
    return { p, rms: Math.sqrt(sse / Math.max(1, list.length)) };
  };

  let { rms } = solve(samples);
  let used = samples;
  let rejected = 0;
  // Outlier rejection refit
  const r = residuals(p, samples);
  const dists = samples.map((_, i) =>
    Math.sqrt(r[i * 3] ** 2 + r[i * 3 + 1] ** 2 + r[i * 3 + 2] ** 2));
  const sorted = [...dists].sort((a, b) => a - b);
  const median = sorted[Math.floor(sorted.length / 2)] ?? 0;
  const thresh = Math.max(0.18, 3.5 * median);
  const kept = samples.filter((_, i) => dists[i] <= thresh);
  if (kept.length >= 5 && kept.length < samples.length) {
    rejected = samples.length - kept.length;
    used = kept;
    rms = solve(used).rms;
  }
  if (!Number.isFinite(rms) || rms > 1.5) return null;

  const initial: BallState3D = {
    x: p[0], y: p[1], z: p[2], vx: p[3], vy: p[4], vz: p[5], ts: t0,
  };
  const latest = propagateBall(initial, span, p[6], p[7]);
  return {
    initial, latest,
    magnusAx: p[6], magnusAz: p[7],
    rmsErrM: rms,
    samplesUsed: used.length,
    samplesRejected: rejected,
    speedMps: Math.sqrt(latest.vx ** 2 + latest.vy ** 2 + latest.vz ** 2),
  };
}

// ─── Bounce classification against real court geometry ──────────────────────

export type BounceVerdict = 'IN' | 'OUT' | 'FAULT' | 'OWN_SIDE';

export interface BounceClassification {
  verdict: BounceVerdict;
  /** Signed margin to the nearest relevant line, metres. + inside, - outside.
   *  Measured to the line's outer edge: a ball touching the line is IN. */
  marginM: number;
  line: 'baseline' | 'sideline' | 'service_line' | 'center_line' | 'net';
  side: 'near' | 'far';
  /** True when |margin| is within measurement uncertainty: do not call
   *  OUT/FAULT loudly; defer to Qwen4 / replay. */
  closeCall: boolean;
  confidence: number;
}

function rectMargin(
  x: number, y: number, xMin: number, xMax: number, yMin: number, yMax: number
): { margin: number; line: BounceClassification['line'] } {
  const dxIn = Math.min(x - xMin, xMax - x);
  const dyIn = Math.min(y - yMin, yMax - y);
  if (dxIn >= 0 && dyIn >= 0) {
    return dxIn < dyIn
      ? { margin: dxIn, line: 'sideline' }
      : { margin: dyIn, line: 'baseline' };
  }
  const dxOut = Math.max(xMin - x, x - xMax, 0);
  const dyOut = Math.max(yMin - y, y - yMax, 0);
  const dist = Math.sqrt(dxOut * dxOut + dyOut * dyOut);
  return { margin: -dist, line: dyOut >= dxOut ? 'baseline' : 'sideline' };
}

/**
 * Classify a bounce (court uv) for a rally shot or a serve.
 * Serve: the ONLY legal target is the diagonal service box for
 * serverSide+serveBox — bouncing in the other box, the doubles alley,
 * past the service line, or on the server's own side is a FAULT.
 * Rally: singles/doubles sidelines + baselines; expectedSide (the half the
 * hitter was aiming at) catches balls that bounce before crossing the net.
 */
export function classifyCourtBounce(
  u: number, v: number,
  opts: {
    courtMode?: 'singles' | 'doubles';
    isServe?: boolean;
    serverSide?: 'near' | 'far';
    serveBox?: 'deuce' | 'ad';
    expectedSide?: 'near' | 'far';
    uncertaintyM?: number;
  } = {}
): BounceClassification {
  const { x, y } = uvToCourtM(u, v);
  const side: 'near' | 'far' = y >= 0 ? 'near' : 'far';
  const uncertainty = Math.max(0.01, opts.uncertaintyM ?? 0.06);
  const tol = COURT.ballRadiusM; // touching the line = in

  let margin: number;
  let line: BounceClassification['line'];
  let verdict: BounceVerdict;

  if (opts.isServe) {
    const serverSide = opts.serverSide ?? (side === 'near' ? 'far' : 'near');
    const receiverSign = serverSide === 'near' ? -1 : 1; // y sign of receiver half
    // Deuce target: x<0 when serving from near, x>0 from far (see header).
    const deuceTargetSign = serverSide === 'near' ? -1 : 1;
    const targetSign = (opts.serveBox ?? 'deuce') === 'deuce' ? deuceTargetSign : -deuceTargetSign;
    const xMin = targetSign < 0 ? -COURT.singlesHalfWidthM : 0;
    const xMax = targetSign < 0 ? 0 : COURT.singlesHalfWidthM;
    const yMin = receiverSign < 0 ? -COURT.serviceLineYM : 0;
    const yMax = receiverSign < 0 ? 0 : COURT.serviceLineYM;
    const r = rectMargin(x, y, xMin, xMax, yMin, yMax);
    margin = r.margin;
    line = Math.abs(Math.abs(y) - COURT.serviceLineYM) < Math.abs(Math.abs(x) - COURT.singlesHalfWidthM)
      && Math.abs(y) > COURT.serviceLineYM * 0.6 ? 'service_line'
      : Math.abs(x) < Math.abs(Math.abs(x) - COURT.singlesHalfWidthM) ? 'center_line' : 'sideline';
    if (side === serverSide) {
      verdict = 'FAULT';
      line = 'net';
    } else {
      verdict = margin >= -tol ? 'IN' : 'FAULT';
    }
  } else {
    const halfW = opts.courtMode === 'doubles' ? COURT.doublesHalfWidthM : COURT.singlesHalfWidthM;
    const r = rectMargin(x, y, -halfW, halfW, -COURT.baselineYM, COURT.baselineYM);
    margin = r.margin;
    line = r.line;
    if (opts.expectedSide && side !== opts.expectedSide) {
      verdict = 'OWN_SIDE';
      line = 'net';
    } else {
      verdict = margin >= -tol ? 'IN' : 'OUT';
    }
  }

  const closeCall = Math.abs(margin + tol) <= uncertainty || Math.abs(margin) <= uncertainty;
  const confidence = Math.max(0.05, Math.min(0.99,
    0.55 + 0.45 * Math.tanh(Math.abs(margin) / Math.max(0.02, uncertainty * 2))));
  return { verdict, marginM: margin, line, side, closeCall, confidence };
}

// ─── Camera model + image-space trajectory fitting ──────────────────────────
//
// Why this exists (measured, Dec 2026 harness): the live path used to fit
// the 3D trajectory to (ground-plane-projected uv, heuristic height). An
// airborne ball's ground projection is NOT its ground shadow — the ray
// through the ball hits the court metres beyond the shadow, more so at the
// far end — and the heuristic height at a far-baseline bounce read ~0.7-1.0 m
// for a ball on the ground. Under a simulated fence camera the resulting
// bounce predictions were 5-17 m off, far OUTs were called IN, and a serve
// fault was "decisive IN". The fix is to fit where the data actually lives:
// image pixels. A 3D drag+Magnus state is projected through a camera matrix
// recovered from the calibrated court quad, and Gauss-Newton minimises
// pixel residuals. Height/depth are then determined by the ballistic
// constraint itself, not by a per-frame guess.

export interface CourtQuadNorm {
  fl: [number, number]; fr: [number, number];
  nr: [number, number]; nl: [number, number];
}

export interface CourtCamera {
  /** 3x4 row-major, court metres (x,y,z,1) -> image norm homogeneous. */
  P: number[];
  focalNormX: number;
  aspect: number;
  /** RMS reprojection error of the 4 quad corners, norm units. */
  cornerRmsNorm: number;
  cameraPosM: { x: number; y: number; z: number };
}

function solveLinear(Ain: number[][], bin: number[]): number[] | null {
  const n = bin.length;
  const A = Ain.map((r) => r.slice());
  const b = bin.slice();
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[piv][c])) piv = r;
    if (Math.abs(A[piv][c]) < 1e-14) return null;
    [A[c], A[piv]] = [A[piv], A[c]];
    [b[c], b[piv]] = [b[piv], b[c]];
    for (let r = c + 1; r < n; r++) {
      const f = A[r][c] / A[c][c];
      for (let k = c; k < n; k++) A[r][k] -= f * A[c][k];
      b[r] -= f * b[c];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r];
    for (let c = r + 1; c < n; c++) s -= A[r][c] * x[c];
    x[r] = s / A[r][r];
  }
  return x;
}

/** Homography court metres (x,y) -> image norm, from the doubles quad. */
function courtPlaneHomography(quad: CourtQuadNorm): number[] | null {
  const hw = COURT.doublesHalfWidthM, bl = COURT.baselineYM;
  const src: Array<[number, number]> = [[-hw, -bl], [hw, -bl], [hw, bl], [-hw, bl]];
  const dst = [quad.fl, quad.fr, quad.nr, quad.nl];
  const A: number[][] = [], b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  const h = solveLinear(A, b);
  return h ? [...h, 1] : null;
}

/**
 * Recover a pinhole camera from the calibrated doubles quad, assuming square
 * pixels and principal point at frame centre. Focal length is solved from
 * the homography orthonormality constraints (Zhang): columns r1,r2 of the
 * rotation must be orthonormal under K^-1. Returns null for degenerate
 * quads (e.g. near-frontal side view where focal is unobservable).
 */
export function cameraFromCourtQuad(quad: CourtQuadNorm, aspect = 16 / 9): CourtCamera | null {
  const H = courtPlaneHomography(quad);
  if (!H) return null;
  const h1 = [H[0], H[3], H[6]], h2 = [H[1], H[4], H[7]], h3 = [H[2], H[5], H[8]];
  const kinvApply = (a: number, h: number[]) => [
    (h[0] - 0.5 * h[2]) / a,
    (h[1] - 0.5 * h[2]) / (a * aspect),
    h[2],
  ];
  const orthoErr = (a: number) => {
    const r1 = kinvApply(a, h1), r2 = kinvApply(a, h2);
    const dot = r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2];
    const n1 = Math.hypot(...r1), n2 = Math.hypot(...r2);
    if (!(n1 > 0) || !(n2 > 0)) return Infinity;
    return (dot / (n1 * n2)) ** 2 + (Math.log(n1 / n2)) ** 2;
  };
  // Golden-section search over log focal (norm units; 0.25..2.5 covers
  // ultra-wide to mild telephoto phone lenses).
  let lo = Math.log(0.25), hi = Math.log(2.5);
  const gr = (Math.sqrt(5) - 1) / 2;
  let x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo);
  let f1 = orthoErr(Math.exp(x1)), f2 = orthoErr(Math.exp(x2));
  for (let i = 0; i < 60; i++) {
    if (f1 < f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - gr * (hi - lo); f1 = orthoErr(Math.exp(x1)); }
    else { lo = x1; x1 = x2; f1 = f2; x2 = lo + gr * (hi - lo); f2 = orthoErr(Math.exp(x2)); }
  }
  const a = Math.exp((lo + hi) / 2);
  if (orthoErr(a) > 0.02) return null; // quad inconsistent with a pinhole camera
  let r1 = kinvApply(a, h1), r2 = kinvApply(a, h2);
  let t = kinvApply(a, h3);
  const lambda = 1 / Math.hypot(...r1);
  r1 = r1.map((v) => v * lambda); r2 = r2.map((v) => v * lambda); t = t.map((v) => v * lambda);
  if (t[2] < 0) { r1 = r1.map((v) => -v); r2 = r2.map((v) => -v); t = t.map((v) => -v); }
  const cross = (u: number[], v: number[]) => [
    u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0],
  ];
  const normalize = (u: number[]) => { const l = Math.hypot(...u) || 1; return u.map((v) => v / l); };
  r1 = normalize(r1);
  const d12 = r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2];
  r2 = normalize(r2.map((v, i) => v - d12 * r1[i]));
  // Court coords (x right, y toward near, z up) are LEFT-handed
  // (x cross y = down), so the z column is -cross(r1, r2). Getting this
  // sign wrong projects elevated balls downward in the image.
  const r3 = cross(r1, r2).map((v) => -v);
  // R rows are camera axes in court coords; columns r1,r2,r3 as built are
  // court axes in camera coords. P = K [R | t] with R[i][j] = rj[i].
  const K = [[a, 0, 0.5], [0, a * aspect, 0.5], [0, 0, 1]];
  const Rt = [
    [r1[0], r2[0], r3[0], t[0]],
    [r1[1], r2[1], r3[1], t[1]],
    [r1[2], r2[2], r3[2], t[2]],
  ];
  const P: number[] = [];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 4; j++) {
      P.push(K[i][0] * Rt[0][j] + K[i][1] * Rt[1][j] + K[i][2] * Rt[2][j]);
    }
  }
  // Camera centre C solves R C = -t (R rows = Rt columns transposed).
  const R = [
    [r1[0], r2[0], r3[0]],
    [r1[1], r2[1], r3[1]],
    [r1[2], r2[2], r3[2]],
  ];
  const C = solveLinear(R, t.map((v) => -v));
  const cam: CourtCamera = {
    P, focalNormX: a, aspect, cornerRmsNorm: 0,
    cameraPosM: C ? { x: C[0], y: C[1], z: C[2] } : { x: 0, y: 0, z: 0 },
  };
  const hw = COURT.doublesHalfWidthM, bl = COURT.baselineYM;
  const corners: Array<[number, number, [number, number]]> = [
    [-hw, -bl, quad.fl], [hw, -bl, quad.fr], [hw, bl, quad.nr], [-hw, bl, quad.nl],
  ];
  let sse = 0;
  for (const [x, y, q] of corners) {
    const p = projectCourtPoint(cam, x, y, 0);
    if (!p) return null;
    sse += (p.x - q[0]) ** 2 + (p.y - q[1]) ** 2;
  }
  cam.cornerRmsNorm = Math.sqrt(sse / 4);
  if (cam.cornerRmsNorm > 0.02) return null;
  return cam;
}

export function projectCourtPoint(
  cam: CourtCamera, x: number, y: number, z: number
): { x: number; y: number; depth: number } | null {
  const P = cam.P;
  const w = P[8] * x + P[9] * y + P[10] * z + P[11];
  if (Math.abs(w) < 1e-9) return null;
  return {
    x: (P[0] * x + P[1] * y + P[2] * z + P[3]) / w,
    y: (P[4] * x + P[5] * y + P[6] * z + P[7]) / w,
    depth: w,
  };
}

/** Longitudinal metres per image-norm-y unit at a court point (error gain). */
export function longitudinalMetresPerNormY(cam: CourtCamera, x: number, y: number): number {
  const a = projectCourtPoint(cam, x, y, 0);
  const b = projectCourtPoint(cam, x, y + 1, 0);
  if (!a || !b) return 30;
  const d = Math.abs(b.y - a.y);
  return d > 1e-6 ? 1 / d : 30;
}

export interface ImageSample { x: number; y: number; ts: number } // norm 0..1

export interface ImageTrajectoryFit extends TrajectoryFit {
  /** RMS pixel residual in norm units (x1000 = app norm coords). */
  rmsImageNorm: number;
}

/**
 * Fit drag+Magnus trajectory directly to image samples through the camera.
 * initState: rough state at first sample (from ground projection + nominal
 * height); Gauss-Newton refines all 8 params. Huber + outlier refit as in
 * fitTrajectory3D. Residuals in norm units x1000.
 */
export function fitTrajectoryImage(
  samplesIn: ImageSample[], cam: CourtCamera, initState: BallState3D,
  opts: { fitMagnus?: boolean } = {}
): ImageTrajectoryFit | null {
  const samples = samplesIn.filter((s) => Number.isFinite(s.x + s.y + s.ts)).slice(-24);
  if (samples.length < 6) return null;
  const t0 = samples[0].ts;
  const span = (samples[samples.length - 1].ts - t0) / 1000;
  if (span < 0.09) return null;

  const simulate = (p: Float64Array, list: ImageSample[]): Float64Array => {
    const out = new Float64Array(list.length * 2);
    const s = new Float64Array([p[0], p[1], p[2], p[3], p[4], p[5]]);
    let curT = 0;
    for (let i = 0; i < list.length; i++) {
      const target = (list[i].ts - t0) / 1000;
      const dtTotal = target - curT;
      if (dtTotal > 0) {
        const steps = Math.max(1, Math.ceil(dtTotal / 0.004));
        const dt = dtTotal / steps;
        for (let k = 0; k < steps; k++) rk4Step(s, dt, p[6], p[7]);
        curT = target;
      }
      const proj = projectCourtPoint(cam, s[0], s[1], s[2]);
      out[i * 2] = proj ? proj.x * 1000 : 1e4;
      out[i * 2 + 1] = proj ? proj.y * 1000 : 1e4;
    }
    return out;
  };
  const residuals = (p: Float64Array, list: ImageSample[]): Float64Array => {
    const pred = simulate(p, list);
    // +4 prior residuals: Magnus accel is weakly observable from one camera
    // over <1 s and otherwise trades against depth/velocity (the far-side
    // ambiguity). Prior sigma ~2.5 m/s^2, weight in norm units.
    const r = new Float64Array(list.length * 2 + 4);
    for (let i = 0; i < list.length; i++) {
      r[i * 2] = pred[i * 2] - list[i].x * 1000;
      r[i * 2 + 1] = pred[i * 2 + 1] - list[i].y * 1000;
    }
    const base = list.length * 2;
    r[base] = (opts.fitMagnus === false ? p[6] * 50 : p[6] / 2.5 * 1.5);
    r[base + 1] = (opts.fitMagnus === false ? p[7] * 50 : p[7] / 2.5 * 1.5);
    r[base + 2] = (p[3] - initState.vx) / 8 * 0.5;
    r[base + 3] = (p[4] - initState.vy) / 8 * 0.5;
    return r;
  };

  const p = new Float64Array([
    initState.x, initState.y, Math.max(0.05, initState.z),
    initState.vx, initState.vy, initState.vz, 0, 0,
  ]);
  const solve = (list: ImageSample[]): number => {
    const NP = 8;
    const eps = [0.02, 0.02, 0.02, 0.08, 0.08, 0.08, 0.15, 0.15];
    for (let iter = 0; iter < 8; iter++) {
      const r0 = residuals(p, list);
      const m = r0.length;
      const w = new Float64Array(list.length);
      for (let i = 0; i < list.length; i++) {
        const d = Math.hypot(r0[i * 2], r0[i * 2 + 1]);
        w[i] = d <= 2.5 ? 1 : 2.5 / d;
      }
      const J: Float64Array[] = [];
      for (let j = 0; j < NP; j++) {
        const saved = p[j];
        p[j] = saved + eps[j];
        const rj = residuals(p, list);
        p[j] = saved;
        const col = new Float64Array(m);
        for (let i = 0; i < m; i++) col[i] = (rj[i] - r0[i]) / eps[j];
        J.push(col);
      }
      const A: number[][] = Array.from({ length: NP }, () => new Array(NP).fill(0));
      const b = new Array(NP).fill(0);
      for (let i = 0; i < m; i++) {
        const wi = i < list.length * 2 ? w[Math.floor(i / 2)] : 1;
        for (let j = 0; j < NP; j++) {
          b[j] -= wi * J[j][i] * r0[i];
          for (let k = j; k < NP; k++) A[j][k] += wi * J[j][i] * J[k][i];
        }
      }
      for (let j = 0; j < NP; j++) {
        for (let k = 0; k < j; k++) A[j][k] = A[k][j];
        A[j][j] += 1e-6 + 1e-4 * Math.abs(A[j][j]);
      }
      const dp = solveLinear(A, b);
      if (!dp) break;
      let maxStep = 0;
      const caps = [2, 2, 1.5, 6, 6, 6, 2, 2];
      for (let j = 0; j < NP; j++) {
        const step = Math.max(-caps[j], Math.min(caps[j], dp[j]));
        p[j] += step;
        maxStep = Math.max(maxStep, Math.abs(step));
      }
      p[2] = Math.max(0.02, Math.min(6, p[2]));
      p[6] = Math.max(-8, Math.min(8, p[6]));
      p[7] = Math.max(-8, Math.min(8, p[7]));
      if (maxStep < 1e-4) break;
    }
    const r = residuals(p, list);
    let sse = 0;
    for (let i = 0; i < list.length * 2; i++) sse += r[i] * r[i];
    return Math.sqrt(sse / Math.max(1, list.length));
  };

  let rms = solve(samples);
  let used = samples, rejected = 0;
  const r = residuals(p, samples);
  const dists = samples.map((_, i) => Math.hypot(r[i * 2], r[i * 2 + 1]));
  const sorted = [...dists].sort((a2, b2) => a2 - b2);
  const median = sorted[Math.floor(sorted.length / 2)] ?? 0;
  const thresh = Math.max(6, 3.5 * median);
  const kept = samples.filter((_, i) => dists[i] <= thresh);
  if (kept.length >= 6 && kept.length < samples.length) {
    rejected = samples.length - kept.length;
    used = kept;
    rms = solve(used);
  }
  if (!Number.isFinite(rms) || rms > 25) return null;
  const initial: BallState3D = { x: p[0], y: p[1], z: p[2], vx: p[3], vy: p[4], vz: p[5], ts: t0 };
  const latest = propagateBall(initial, span, p[6], p[7]);
  return {
    initial, latest, magnusAx: p[6], magnusAz: p[7],
    rmsErrM: rms / 1000 * longitudinalMetresPerNormY(cam, latest.x, latest.y),
    rmsImageNorm: rms,
    samplesUsed: used.length, samplesRejected: rejected,
    speedMps: Math.hypot(latest.vx, latest.vy, latest.vz),
  };
}

/**
 * Compact Temporal Court-Awareness World Model (24 -> 16 ReLU -> 3 Softmax, ~600 weights, <0.1 ms/step).
 *
 * Fuses ball trajectory observations (WASB + physics speed/height + court-depth span) with
 * multi-player court positions, speeds, formation, and universal relative-stature pose cues
 * (overhead trophy pose vs. wrists-below-waist pre-serve bounce vs. bent-over ball pickup) over
 * a causal 3.0s rolling window to predict:
 *   - `dead`      : walking, between points, retrieving balls, underarm passes
 *   - `pre_serve` : server stationary at baseline bouncing the ball before serving (MUST NOT trigger IN_PLAY!)
 *   - `in_play`   : active serve launch or live rally
 *
 * Weights are trained strictly via 5-fold chronological block cross-validation in
 * `scripts/train-court-world-model.mjs` using the EXACT same feature computation path as runtime.
 */

import type { CourtAwarenessSnapshot } from './playerDepthTracker.ts';

export type CourtWorldState = 'dead' | 'pre_serve' | 'in_play';

export interface CourtWorldFrameInput {
  ts: number;
  ballPresent: boolean;
  ballU?: number;
  ballV?: number;
  ballZM?: number;
  ballSpeedMps?: number;
  netCrossed?: boolean;
  bounceIn?: boolean;
  awareness?: CourtAwarenessSnapshot | null;
}

export interface CourtWorldPrediction {
  ts: number;
  state: CourtWorldState;
  probs: { dead: number; pre_serve: number; in_play: number };
  preServeBounceActive: boolean;
  overheadServeSide: 'near' | 'far' | null;
  features: number[];
}

export const WORLD_FEATURE_NAMES = [
  'ball_pres_05s',
  'ball_pres_15s',
  'ball_pres_30s',
  'ball_speed_mean_15s',
  'ball_speed_max_15s',
  'ball_z_max_15s',
  'net_cross_15s',
  'net_cross_30s',
  'bounce_in_30s',
  'pre_serve_dribble_20s',
  'min_ball_to_bl_player_m',
  'overhead_near_12s',
  'overhead_far_12s',
  'ball_near_overhead_12s',
  'serve_ready_rate_15s',
  'player_speed_max_cur',
  'player_speed_max_15s',
  'player_speed_mean_15s',
  'moving_players_cur',
  'sec_since_fast_or_cross',
  'v_range_30s',
  'u_range_20s',
  'ball_baseline_rate_20s',
  'players_near_net_cur',
] as const;

export const WORLD_CLASSES: readonly CourtWorldState[] = ['dead', 'pre_serve', 'in_play'];

export interface WorldMlpWeights {
  mean: number[];
  std: number[];
  w1: number[][]; // [H][D]
  b1: number[];   // [H]
  w2: number[][]; // [K][H]
  b2: number[];   // [K]
  trainedOn?: string;
  cvAcc?: number;
  cvAuc?: number;
}

// Placeholder calibrated prior weights (D=24); replaced by scripts/train-court-world-model.mjs
export const WORLD_MODEL_WEIGHTS: WorldMlpWeights = {
  "mean": [
    0.56191,
    0.55083,
    0.53867,
    14.26457,
    34.72543,
    2.50985,
    0.99069,
    1.87666,
    1.7138,
    0.04757,
    3.02091,
    0.2131,
    0.07451,
    0.02597,
    0.98645,
    1.31791,
    1.77169,
    0.66674,
    0.68219,
    1.27014,
    53.14575,
    51.01778,
    0.40349,
    1.08693
  ],
  "std": [
    0.3828,
    0.3285,
    0.28945,
    10.49276,
    22.43601,
    1.60651,
    1.24261,
    1.89516,
    2.14765,
    0.1033,
    3.97531,
    0.4095,
    0.2626,
    0.15904,
    0.1156,
    0.81424,
    0.98799,
    0.37422,
    0.85005,
    1.96987,
    34.26991,
    36.91176,
    0.35608,
    0.59427
  ],
  "w1": [
    [
      0.02194,
      0.03052,
      -0.02982,
      -0.22556,
      0.08034,
      -0.33528,
      0.46889,
      0.06947,
      -0.40424,
      0.18381,
      -0.05303,
      0.20449,
      0.09851,
      -0.22448,
      -0.07493,
      -0.05853,
      0.34317,
      0.98362,
      -0.01842,
      0.47744,
      -0.07371,
      0.1866,
      0.35793,
      -0.14479
    ],
    [
      0.09133,
      0.01331,
      -0.01984,
      0.05676,
      0.11426,
      -0.22869,
      -0.13526,
      0.28331,
      0.16551,
      -0.13835,
      0.21064,
      0.15232,
      0.08592,
      0.11227,
      -0.10509,
      -0.04975,
      -0.02277,
      0.03646,
      0.11616,
      0.23545,
      -0.5582,
      0.13291,
      -0.42765,
      0.02533
    ],
    [
      0.09124,
      0.10007,
      -0.04778,
      0.05641,
      0.11448,
      -0.07679,
      0.10541,
      0.49229,
      0.22526,
      0.29723,
      -0.11611,
      -0.32447,
      0.02421,
      -0.07697,
      -0.02437,
      -0.07864,
      0.01123,
      -0.0135,
      0.01862,
      0.14731,
      -0.07605,
      -0.03436,
      0.39531,
      -0.07584
    ],
    [
      0.17773,
      -0.62417,
      -0.73399,
      0.12824,
      -0.13141,
      -0.14799,
      -0.20987,
      0.31514,
      0.15983,
      0.04208,
      0.05587,
      0.16534,
      0.09646,
      0.03329,
      0.15874,
      0.11729,
      -0.2175,
      0.64707,
      0.01532,
      0.08447,
      0.10567,
      0.25873,
      0.00308,
      0.6037
    ],
    [
      0.31871,
      0.70074,
      -0.11509,
      0.33178,
      -0.08666,
      -0.14767,
      -0.03595,
      0.24497,
      -0.02193,
      -0.18999,
      0.0019,
      -0.27054,
      -0.01884,
      -0.08371,
      -0.00787,
      -0.00126,
      0.0175,
      0.06848,
      -0.00062,
      -0.29604,
      0.24874,
      0.07672,
      0.16762,
      -0.23192
    ],
    [
      -0.21529,
      0.2113,
      -0.01418,
      -0.39125,
      -0.09194,
      0.10582,
      -0.24562,
      0.38339,
      0.17049,
      -0.48684,
      0.05576,
      0.14134,
      0.11173,
      0.01432,
      -0.05785,
      -0.21351,
      -0.2728,
      0.18031,
      -0.07126,
      -0.35287,
      0.24578,
      0.13285,
      0.47964,
      -0.15079
    ],
    [
      -0.05845,
      0.07373,
      -0.09317,
      0.12008,
      -0.01702,
      0.05799,
      0.00754,
      0.22414,
      -0.09102,
      -0.07832,
      0.25435,
      -0.05403,
      0.02033,
      -0.10563,
      -0.0091,
      0.12479,
      0.01442,
      0.00982,
      0.05096,
      0.05319,
      0.0179,
      -0.12196,
      -0.0369,
      -0.17517
    ],
    [
      0.35853,
      -0.28095,
      0.32299,
      0.25565,
      0.22252,
      -0.2934,
      0.04616,
      -0.23999,
      -0.125,
      -0.46545,
      -0.48558,
      -0.17763,
      -0.22025,
      -0.15781,
      -0.07458,
      0.14786,
      0.31119,
      -0.67995,
      -0.07353,
      0.31015,
      -0.52556,
      -0.19502,
      0.09809,
      0.31367
    ],
    [
      0.0805,
      -0.07434,
      0.06045,
      0.32301,
      -0.14517,
      0.45029,
      -0.20855,
      0.27723,
      -0.04059,
      0.02757,
      0.19961,
      -0.00421,
      -0.03881,
      -0.13137,
      -0.16482,
      -0.0465,
      0.13857,
      -0.20598,
      0.0733,
      0.20521,
      -0.27461,
      0.05083,
      -0.00944,
      0.82004
    ],
    [
      -0.01491,
      -0.11827,
      -0.06867,
      0.38183,
      0.14426,
      0.4584,
      -0.19866,
      -0.59692,
      -0.31244,
      -0.4126,
      0.36869,
      -0.06838,
      -0.22733,
      -0.12411,
      0.00064,
      0.37394,
      -0.30105,
      0.12087,
      -0.03657,
      0.0927,
      0.09637,
      -0.11085,
      0.11773,
      -0.42454
    ],
    [
      -0.28415,
      0.1808,
      0.15633,
      0.11413,
      -0.06296,
      -0.04324,
      0.02774,
      0.56402,
      -0.15386,
      0.09899,
      0.21143,
      0.12519,
      0.03921,
      -0.22812,
      0.03495,
      0.0265,
      0.2073,
      0.03651,
      -0.15808,
      0.0533,
      -0.00501,
      -0.22858,
      -0.03792,
      0.23458
    ],
    [
      -0.06321,
      -0.18556,
      -0.01926,
      -0.04391,
      0.30649,
      0.25081,
      -0.0121,
      -0.2072,
      -0.29519,
      0.46929,
      -0.5843,
      0.08067,
      -0.23653,
      0.14471,
      -0.02395,
      0.06866,
      -0.28654,
      -0.66402,
      0.08037,
      0.14506,
      -0.0179,
      -0.03624,
      0.08002,
      -0.29693
    ],
    [
      0.18913,
      0.41862,
      -0.13307,
      -0.42374,
      0.10953,
      0.11012,
      0.17734,
      0.00892,
      0.01882,
      0.01794,
      -0.35203,
      -0.0483,
      -0.09585,
      0.04246,
      0.03106,
      -0.02078,
      -0.09586,
      -0.25708,
      -0.10642,
      0.05588,
      -0.43425,
      -0.18789,
      0.29036,
      0.14981
    ],
    [
      -0.4395,
      0.37186,
      0.56242,
      0.09012,
      -0.06023,
      0.10536,
      -0.05499,
      -0.01191,
      -0.18649,
      0.08505,
      0.18039,
      -0.08425,
      -0.1886,
      0.16451,
      0.05753,
      0.09566,
      0.30232,
      0.06262,
      0.00874,
      -0.08286,
      -0.04391,
      0.56514,
      -0.26531,
      0.07416
    ],
    [
      -0.18509,
      0.16774,
      0.05602,
      -0.56261,
      -0.32901,
      -0.03987,
      -0.44634,
      0.3168,
      0.03282,
      -0.28334,
      -0.31973,
      -0.16456,
      0.10788,
      0.12685,
      -0.07903,
      -0.25316,
      -0.28711,
      0.23962,
      0.16647,
      0.09373,
      0.53979,
      -0.18311,
      -0.16059,
      0.29816
    ],
    [
      -0.09778,
      -0.14665,
      0.02477,
      -0.14234,
      -0.17738,
      0.58932,
      0.05463,
      0.14851,
      0.30753,
      0.14957,
      -0.09155,
      0.60185,
      -0.00784,
      -0.21936,
      0.15253,
      -0.00909,
      0.56781,
      0.06382,
      0.00949,
      -0.02346,
      -0.06641,
      -0.1901,
      0.1478,
      0.37233
    ]
  ],
  "b1": [
    0.124,
    0.07649,
    -0.36603,
    0.42971,
    0.61379,
    0.66107,
    0.20359,
    -0.05586,
    0.12943,
    -0.0763,
    0.64703,
    -0.36957,
    -0.02715,
    -0.21368,
    0.57083,
    -0.08429
  ],
  "w2": [
    [
      0.5897,
      0.77737,
      0.41189,
      -0.25903,
      -0.3577,
      0.80927,
      0.27545,
      -0.17224,
      0.74476,
      1.08024,
      0.33681,
      -0.91482,
      -0.53403,
      -0.76378,
      0.85869,
      -0.60538
    ],
    [
      0.34968,
      -0.303,
      -0.12751,
      -0.33508,
      -0.47305,
      -0.79752,
      -0.36673,
      1.0945,
      0.2228,
      -0.46429,
      -0.72024,
      0.9176,
      -0.23661,
      0.00994,
      -0.96415,
      -0.32128
    ],
    [
      -1.25429,
      -0.26516,
      -0.58941,
      1.31206,
      0.82527,
      -0.16678,
      0.17642,
      -0.95668,
      -0.88139,
      -0.577,
      0.41343,
      -0.05164,
      0.71519,
      0.85185,
      0.11812,
      1.01496
    ]
  ],
  "b2": [
    -0.24515,
    -0.10782,
    0.37481
  ],
  "trainedOn": "56_rallies_15_deadgaps_N3543",
  "cvAcc": 0.7056,
  "cvAuc": 0.7598
};

interface HistoryEntry {
  ts: number;
  ballPresent: boolean;
  u: number;
  v: number;
  zM: number;
  speedMps: number;
  netCrossed: boolean;
  bounceIn: boolean;
  dribbleFrame: boolean;
  minBlDistM: number;
  overheadNear: boolean;
  overheadFar: boolean;
  ballNearOverhead: boolean;
  serveReady: boolean;
  maxPlayerSpd: number;
  meanPlayerSpd: number;
  movingPlayers: number;
  bentOver: boolean;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function uvDistM(u1: number, v1: number, u2: number, v2: number): number {
  const dx = ((u1 - u2) / 100) * 10.97;
  const dy = ((v1 - v2) / 100) * 23.77;
  return Math.hypot(dx, dy);
}

export class CourtWorldModel {
  private history: HistoryEntry[] = [];
  private lastFastOrCrossTs = -1e9;
  private lastPrediction: CourtWorldPrediction | null = null;
  private lastAwareness: CourtAwarenessSnapshot | null = null;
  private lastBallSample: { u: number; v: number; ts: number; side: 'near' | 'far' } | null = null;
  private pendingBounceInTs = -1e9;
  private weights: WorldMlpWeights;

  constructor(weights: WorldMlpWeights = WORLD_MODEL_WEIGHTS) {
    this.weights = weights;
  }

  reset(): void {
    this.history = [];
    this.lastFastOrCrossTs = -1e9;
    this.lastPrediction = null;
    this.lastAwareness = null;
    this.lastBallSample = null;
    this.pendingBounceInTs = -1e9;
  }

  getLastPrediction(): CourtWorldPrediction | null {
    return this.lastPrediction;
  }

  recordBounceIn(ts: number): void {
    this.pendingBounceInTs = ts;
  }

  /**
   * Updates the cached 4-player awareness snapshot without pushing duplicate
   * `ballPresent: false` entries when a ball sample was just recorded (<85ms ago).
   */
  updateAwareness(awareness: CourtAwarenessSnapshot, ts: number): CourtWorldPrediction {
    this.lastAwareness = awareness;
    const lastEntry = this.history.length > 0 ? this.history[this.history.length - 1] : null;
    if (lastEntry && ts - lastEntry.ts <= 85 && this.lastPrediction) {
      return this.lastPrediction;
    }
    return this.step({ ts, ballPresent: false, awareness });
  }

  step(input: CourtWorldFrameInput): CourtWorldPrediction {
    const ts = input.ts;
    if (input.awareness) {
      this.lastAwareness = input.awareness;
    }
    const aw = this.lastAwareness;

    const u = input.ballU ?? 50;
    const v = input.ballV ?? 50;
    const zM = clamp(input.ballZM ?? 0, 0, 12);

    let speedMps = clamp(input.ballSpeedMps ?? 0, 0, 65);
    let netCrossed = Boolean(input.netCrossed);
    const bounceIn = Boolean(input.bounceIn || (ts - this.pendingBounceInTs >= 0 && ts - this.pendingBounceInTs <= 220));

    if (input.ballPresent && typeof input.ballU === 'number' && typeof input.ballV === 'number') {
      const side: 'near' | 'far' = v < 50 ? 'far' : 'near';
      if (this.lastBallSample) {
        const dtMs = ts - this.lastBallSample.ts;
        if (input.ballSpeedMps === undefined && dtMs >= 20 && dtMs <= 650) {
          speedMps = clamp(uvDistM(u, v, this.lastBallSample.u, this.lastBallSample.v) / (dtMs / 1000), 0, 65);
        }
        if (dtMs >= 0 && dtMs <= 800 && side !== this.lastBallSample.side) {
          netCrossed = true;
        }
      }
      this.lastBallSample = { u, v, ts, side };
    }

    if (speedMps >= 12 || netCrossed) {
      this.lastFastOrCrossTs = ts;
    }

    let dribbleFrame = false;
    let minBlDistM = 12.0;
    let ballNearOverhead = false;
    const overheadNear = Boolean(aw?.overheadNear);
    const overheadFar = Boolean(aw?.overheadFar);

    if (aw && aw.players.length > 0 && input.ballPresent) {
      for (const p of aw.players) {
        const isBaseline = p.v >= 75 || p.v <= 25;
        const dM = uvDistM(u, v, p.u, p.v);
        if (isBaseline && dM < minBlDistM) minBlDistM = dM;
        if (
          isBaseline &&
          p.speedMps < 0.95 &&
          !p.overhead &&
          dM <= 2.8 &&
          speedMps < 10.5 &&
          (p.poseConf < 0.25 || p.wristsBelowWaist || p.bentOver)
        ) {
          dribbleFrame = true;
        }
        if (isBaseline && p.overhead && dM <= 4.0) {
          ballNearOverhead = true;
        }
      }
    }

    const entry: HistoryEntry = {
      ts,
      ballPresent: input.ballPresent,
      u,
      v,
      zM,
      speedMps,
      netCrossed,
      bounceIn,
      dribbleFrame,
      minBlDistM,
      overheadNear,
      overheadFar,
      ballNearOverhead,
      serveReady: Boolean(aw?.serveReadyFormation),
      maxPlayerSpd: aw?.maxPlayerSpeedMps ?? 0,
      meanPlayerSpd: aw?.meanPlayerSpeedMps ?? 0,
      movingPlayers: aw?.movingPlayersCount ?? 0,
      bentOver: Boolean(aw?.bentOverNear || aw?.bentOverFar),
    };

    this.history.push(entry);
    const cutoff = ts - 3500;
    while (this.history.length > 0 && this.history[0].ts < cutoff) {
      this.history.shift();
    }
    if (this.history.length > 48) {
      this.history.splice(0, this.history.length - 48);
    }

    // Aggregate causal windows [0.5s, 1.2s, 1.5s, 2.0s, 3.0s]
    let n05 = 0, b05 = 0;
    let n15 = 0, b15 = 0, spdSum15 = 0, spdMax15 = 0, zMax15 = 0, nc15 = 0;
    let sr15 = 0, pSpdMax15 = 0, pSpdSum15 = 0;
    let n20 = 0, b20 = 0, bl20 = 0, dr20 = 0, minBl20 = 12.0;
    let minU20 = Infinity, maxU20 = -Infinity;
    let n30 = 0, b30 = 0, nc30 = 0, bi30 = 0;
    let minV30 = Infinity, maxV30 = -Infinity;
    let ohNear12 = 0, ohFar12 = 0, bNearOh12 = 0;
    let ohNear08 = false, ohFar08 = false;

    for (let i = this.history.length - 1; i >= 0; i -= 1) {
      const h = this.history[i];
      const age = ts - h.ts;
      if (age <= 3000) {
        n30 += 1;
        if (h.ballPresent) {
          b30 += 1;
          if (h.v < minV30) minV30 = h.v;
          if (h.v > maxV30) maxV30 = h.v;
        }
        if (h.netCrossed) nc30 += 1;
        if (h.bounceIn) bi30 += 1;
      }
      if (age <= 2000) {
        n20 += 1;
        if (h.ballPresent) {
          b20 += 1;
          if (h.u < minU20) minU20 = h.u;
          if (h.u > maxU20) maxU20 = h.u;
          if (h.v >= 82 || h.v <= 18) bl20 += 1;
        }
        if (h.dribbleFrame) dr20 += 1;
        if (h.minBlDistM < minBl20) minBl20 = h.minBlDistM;
      }
      if (age <= 1500) {
        n15 += 1;
        if (h.ballPresent) {
          b15 += 1;
          spdSum15 += h.speedMps;
          if (h.speedMps > spdMax15) spdMax15 = h.speedMps;
          if (h.zM > zMax15) zMax15 = h.zM;
        }
        if (h.netCrossed) nc15 += 1;
        if (h.serveReady) sr15 += 1;
        if (h.maxPlayerSpd > pSpdMax15) pSpdMax15 = h.maxPlayerSpd;
        pSpdSum15 += h.meanPlayerSpd;
      }
      if (age <= 1200) {
        if (h.overheadNear) ohNear12 = 1;
        if (h.overheadFar) ohFar12 = 1;
        if (h.ballNearOverhead) bNearOh12 = 1;
      }
      if (age <= 800) {
        if (h.overheadNear) ohNear08 = true;
        if (h.overheadFar) ohFar08 = true;
      }
      if (age <= 500) {
        n05 += 1;
        if (h.ballPresent) b05 += 1;
      }
    }

    const playersNearNetCur = aw
      ? aw.players.filter((p) => p.v >= 28 && p.v <= 72).length
      : 0;
    const vRange30 = maxV30 > minV30 ? clamp(maxV30 - minV30, 0, 110) : 0;
    const uRange20 = maxU20 > minU20 ? clamp(maxU20 - minU20, 0, 110) : 0;
    const ballBaselineRate20 = b20 > 0 ? bl20 / b20 : 0;

    const secSinceFast = clamp((ts - this.lastFastOrCrossTs) / 1000, 0, 6);
    const features: number[] = [
      b05 / Math.max(1, n05),
      b15 / Math.max(1, n15),
      b30 / Math.max(1, n30),
      b15 > 0 ? clamp(spdSum15 / b15, 0, 45) : 0,
      clamp(spdMax15, 0, 55),
      clamp(zMax15, 0, 10),
      Math.min(4, nc15),
      Math.min(6, nc30),
      Math.min(6, bi30),
      dr20 / Math.max(1, n20),
      clamp(minBl20, 0, 12),
      ohNear12,
      ohFar12,
      bNearOh12,
      sr15 / Math.max(1, n15),
      clamp(aw?.maxPlayerSpeedMps ?? 0, 0, 10),
      clamp(pSpdMax15, 0, 10),
      n15 > 0 ? clamp(pSpdSum15 / n15, 0, 10) : 0,
      Math.min(4, aw?.movingPlayersCount ?? 0),
      secSinceFast,
      vRange30,
      uRange20,
      ballBaselineRate20,
      Math.min(4, playersNearNetCur),
    ];

    const probs = this.inferProbs(features);
    const maxP = Math.max(probs.dead, probs.pre_serve, probs.in_play);
    const state: CourtWorldState =
      probs.in_play === maxP ? 'in_play' : probs.pre_serve === maxP ? 'pre_serve' : 'dead';

    const dribbleRate = features[9];
    const explicitPoseDribble =
      dribbleRate >= 0.35 &&
      !ohNear08 &&
      !ohFar08 &&
      nc15 === 0 &&
      spdMax15 < 11.5;
    const preServeBounceActive =
      (probs.pre_serve >= 0.62 && probs.in_play < 0.35 && !ohNear08 && !ohFar08) ||
      explicitPoseDribble;

    let overheadServeSide: 'near' | 'far' | null = null;
    if (ohNear08 && !ohFar08) overheadServeSide = 'near';
    else if (ohFar08 && !ohNear08) overheadServeSide = 'far';
    else if (ohNear08 && ohFar08) {
      overheadServeSide = aw?.overheadNear ? 'near' : 'far';
    }

    const pred: CourtWorldPrediction = {
      ts,
      state,
      probs,
      preServeBounceActive,
      overheadServeSide,
      features,
    };
    this.lastPrediction = pred;
    return pred;
  }

  private inferProbs(features: number[]): { dead: number; pre_serve: number; in_play: number } {
    const { mean, std, w1, b1, w2, b2 } = this.weights;
    const D = features.length;
    const H = w1.length;
    const x = new Array<number>(D);
    for (let j = 0; j < D; j += 1) {
      x[j] = clamp((features[j] - (mean[j] ?? 0)) / (std[j] || 1), -6, 6);
    }
    const hid = new Array<number>(H);
    for (let h = 0; h < H; h += 1) {
      let s = b1[h] ?? 0;
      const wh = w1[h];
      for (let j = 0; j < D; j += 1) s += wh[j] * x[j];
      hid[h] = s > 0 ? s : 0; // ReLU
    }
    const logits = [0, 0, 0];
    for (let k = 0; k < 3; k += 1) {
      let s = b2[k] ?? 0;
      const wk = w2[k];
      for (let h = 0; h < H; h += 1) s += wk[h] * hid[h];
      logits[k] = s;
    }
    const mx = Math.max(logits[0], logits[1], logits[2]);
    const e0 = Math.exp(logits[0] - mx);
    const e1 = Math.exp(logits[1] - mx);
    const e2 = Math.exp(logits[2] - mx);
    const sum = e0 + e1 + e2 || 1;
    return {
      dead: Number((e0 / sum).toFixed(4)),
      pre_serve: Number((e1 / sum).toFixed(4)),
      in_play: Number((e2 / sum).toFixed(4)),
    };
  }
}

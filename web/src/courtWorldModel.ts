/**
 * Bidirectional Temporal Court-Awareness World Model v3 (36 -> H ReLU -> 3 Softmax, <0.15 ms/step).
 *
 * Fuses:
 *   - 24 causal features over [t - 3.0s, t] (WASB ball presence/speed/height/crossings, 4-player
 *     positions/speeds/formation, universal relative-stature pose cues, pre-serve dribble cues)
 *   - 6 future-window lookahead features over (t, t + 1.0s] (matched to our ~1.2s call budget)
 *   - 6 Vid2Player3D-inspired features: forward physics projection (`pred_bounce_in`,
 *     `pred_will_cross_net`), cyclic shot phase (`cycle_sin`, `cycle_cos`), court-zone
 *     occupancy (`players_in_ready_zone`), and recovery velocity toward ready center
 *     (`recovery_toward_center_15s`).
 *
 * Predicts:
 *   - `dead`      : walking, between points, retrieving balls, underarm passes
 *   - `pre_serve` : server stationary at baseline bouncing the ball before serving
 *   - `in_play`   : active serve launch or live rally
 *
 * Weights are trained strictly via 5-fold chronological block cross-validation in
 * `scripts/train-court-world-model.mjs` using the EXACT same `CourtWorldModel.evaluateAt`
 * path as runtime.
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
  racketHit?: boolean;
  predBounceIn?: boolean;
  predWillCrossNet?: boolean;
  awareness?: CourtAwarenessSnapshot | null;
}

export interface CourtWorldPrediction {
  ts: number;
  state: CourtWorldState;
  probs: { dead: number; pre_serve: number; in_play: number };
  preServeBounceActive: boolean;
  overheadServeSide: 'near' | 'far' | null;
  hasLookahead: boolean;
  features: number[];
}

export const WORLD_FEATURE_NAMES = [
  // Causal [t - 3.0s, t] (0..23)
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
  // Future lookahead (t, t + 1.0s] (24..29)
  'fut_ball_pres_10s',
  'fut_ball_speed_max_10s',
  'fut_net_cross_10s',
  'fut_bounce_in_10s',
  'fut_v_range_10s',
  'fut_player_speed_mean_10s',
  // Vid2Player3D-inspired (30..35)
  'pred_bounce_in',
  'pred_will_cross_net',
  'cycle_sin',
  'cycle_cos',
  'players_in_ready_zone',
  'recovery_toward_center_15s',
] as const;

export const WORLD_CLASSES: readonly CourtWorldState[] = ['dead', 'pre_serve', 'in_play'];

/** Indices of the 24 proven causal features (exact v2 set; excludes future `fut_*` 24..29 and noisy causal 30..35). */
export const CAUSAL_FEATURE_INDICES: readonly number[] = [
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
];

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

// Placeholder causal weights (D=30); replaced by scripts/train-court-world-model.mjs
export const WORLD_MODEL_CAUSAL_WEIGHTS: WorldMlpWeights = {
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

// Bidirectional 36-feature weights (1.0s lookahead); replaced by scripts/train-court-world-model.mjs
export const WORLD_MODEL_WEIGHTS: WorldMlpWeights = {
  "mean": [
    0.57617,
    0.55854,
    0.5388,
    14.67872,
    35.54219,
    2.57644,
    1.03713,
    1.90099,
    1.38892,
    0.04948,
    2.93075,
    0.21009,
    0.06745,
    0.02568,
    0.98639,
    1.30011,
    1.74558,
    0.64687,
    0.65099,
    1.27287,
    53.10879,
    52.47129,
    0.40121,
    1.08663,
    0.59033,
    31.70094,
    0.70854,
    0.58137,
    28.57163,
    0.72712,
    0.03899,
    0.10984,
    0.1717,
    0.56576,
    2.27382,
    0.03816
  ],
  "std": [
    0.37723,
    0.32487,
    0.29049,
    10.46545,
    22.28248,
    1.59603,
    1.2534,
    1.89681,
    1.98977,
    0.10293,
    3.94198,
    0.40737,
    0.2508,
    0.15818,
    0.11588,
    0.81626,
    0.99225,
    0.36934,
    0.81946,
    2.04641,
    34.5111,
    37.31999,
    0.35168,
    0.59018,
    0.34914,
    22.44898,
    1.01922,
    1.15567,
    27.08696,
    0.37322,
    0.19356,
    0.31269,
    0.46802,
    0.6568,
    0.61657,
    0.22969
  ],
  "w1": [
    [
      -0.05842,
      0.03927,
      -0.00431,
      0.02239,
      -0.04528,
      0.02516,
      0.03943,
      -0.00208,
      0.11741,
      0.11288,
      -0.07523,
      0.11383,
      -0.06406,
      0.06158,
      0.10224,
      0.0735,
      0.11556,
      0.0412,
      -0.00883,
      -0.11372,
      0.06591,
      0.06933,
      0.01277,
      0.0458,
      0.08422,
      0.07222,
      0.04406,
      0.0784,
      0.09041,
      0.04612,
      -0.01153,
      0.0219,
      -0.00626,
      -0.0109,
      0.00932,
      0.03407
    ],
    [
      0.05182,
      -0.13269,
      -0.05124,
      0.14338,
      0.17066,
      0.04546,
      -0.07149,
      -0.26571,
      -0.23939,
      -0.08661,
      -0.00039,
      -0.06383,
      -0.21435,
      -0.09049,
      -0.04543,
      0.08093,
      -0.06246,
      -0.06762,
      0.09575,
      0.14145,
      -0.09002,
      -0.07121,
      -0.01798,
      -0.27799,
      -0.11915,
      0.12329,
      0.02799,
      -0.09075,
      0.05571,
      0.19312,
      0.00194,
      -0.01129,
      0.0201,
      0.08043,
      0.04575,
      -0.06117
    ],
    [
      0.07166,
      -0.04457,
      -0.00064,
      0.05817,
      0.04914,
      0.08456,
      -0.03975,
      -0.0804,
      -0.04155,
      -0.04585,
      -0.05482,
      -0.04036,
      -0.03254,
      -0.06144,
      -0.05409,
      -0.00597,
      -0.06942,
      -0.11793,
      -0.005,
      0.05945,
      -0.08832,
      -0.03479,
      -0.05628,
      0.00376,
      0.00497,
      -0.01852,
      0.01433,
      -0.02602,
      -0.0221,
      -0.00752,
      -0.00691,
      -0.01693,
      0.01066,
      0.04366,
      0.02729,
      -0.05541
    ],
    [
      0.04192,
      0.01654,
      -0.0065,
      0.00651,
      0.02071,
      -0.03473,
      0.05572,
      -0.05489,
      0.00106,
      0.16323,
      -0.17501,
      -0.00963,
      -0.05924,
      0.00713,
      -0.00007,
      -0.00854,
      -0.06095,
      -0.15201,
      -0.05246,
      0.02869,
      -0.0279,
      -0.02808,
      0.04428,
      -0.0303,
      0.01237,
      0.02202,
      0.04103,
      0.02731,
      0.01427,
      -0.02048,
      -0.00071,
      -0.00418,
      0.03007,
      0.00105,
      0.02056,
      -0.02517
    ],
    [
      0.01447,
      -0.0017,
      -0.00154,
      0.00719,
      0.00325,
      0.04551,
      -0.00136,
      -0.00708,
      -0.01574,
      -0.00704,
      0.03515,
      -0.03508,
      0.00855,
      -0.00744,
      -0.04013,
      0.00056,
      -0.00421,
      -0.02968,
      0.00118,
      0.02697,
      -0.03438,
      -0.00497,
      -0.02522,
      0.07212,
      0,
      -0.00795,
      0.02172,
      0.00857,
      0.00899,
      -0.00755,
      -0.00629,
      0.00185,
      0.00057,
      0.01484,
      0.00976,
      0.00861
    ],
    [
      -0.04429,
      -0.03894,
      -0.01661,
      -0.00371,
      -0.04485,
      0.05055,
      0.01764,
      0.01383,
      0.05546,
      0.03807,
      0.0023,
      0.09811,
      -0.02844,
      0.03372,
      0.06083,
      0.03135,
      0.04175,
      0.03203,
      0.00783,
      -0.03457,
      -0.02314,
      -0.01291,
      0.01495,
      0.09723,
      -0.01439,
      -0.0195,
      0.03499,
      -0.01065,
      0.00454,
      -0.00681,
      -0.0069,
      -0.00279,
      -0.00311,
      0.01112,
      -0.00139,
      0.0074
    ],
    [
      -0.02465,
      -0.02607,
      -0.01962,
      0.00127,
      -0.01672,
      0.01511,
      -0.00131,
      -0.00278,
      0.02044,
      0.01457,
      0.00535,
      0.03271,
      0.0095,
      0.01433,
      0.02416,
      0.00607,
      0.01885,
      0.01896,
      0.00376,
      -0.01507,
      -0.01048,
      -0.00134,
      0.00103,
      0.02883,
      -0.00405,
      -0.01167,
      0.00373,
      -0.00176,
      -0.00679,
      -0.00805,
      -0.00021,
      -0.00168,
      -0.00372,
      0.00938,
      -0.00013,
      0.00642
    ],
    [
      -0.04774,
      0.05554,
      0.01803,
      -0.02768,
      -0.06722,
      0.00643,
      0.01492,
      0.09028,
      0.05606,
      -0.03928,
      0.1037,
      0.06123,
      0.04698,
      0.02712,
      0.01617,
      -0.00062,
      0.04716,
      0.10568,
      -0.01661,
      -0.03849,
      0.06255,
      0.0322,
      0.004,
      0.00624,
      0.02395,
      -0.00183,
      -0.00323,
      0.03254,
      0.02323,
      -0.00776,
      -0.00008,
      0.02065,
      -0.02109,
      -0.00749,
      0.01402,
      0.0447
    ],
    [
      -0.04799,
      0.06943,
      0.03089,
      -0.05955,
      -0.08739,
      0.05895,
      0.01395,
      0.21694,
      0.00774,
      -0.32003,
      0.3054,
      -0.01841,
      0.08735,
      0.00704,
      -0.07536,
      -0.07755,
      -0.04392,
      0.18064,
      -0.0232,
      0.03928,
      0.11307,
      0.02309,
      -0.03402,
      -0.03372,
      -0.02949,
      -0.0107,
      -0.05574,
      -0.00508,
      0.02286,
      -0.04749,
      0.00514,
      0.01543,
      -0.04299,
      0.01905,
      0.00888,
      0.03699
    ],
    [
      0.00001,
      -0.00001,
      0.00002,
      -0.00002,
      -0.00002,
      -0.00005,
      -0.00001,
      0.00003,
      -0.00001,
      0.00003,
      0.00003,
      0.00001,
      0.00003,
      0.00001,
      0.00002,
      0.00002,
      -0.00004,
      0.00002,
      -0.00006,
      0.00001,
      -0.00001,
      0.00001,
      -0.00004,
      -0.00001,
      -0.00004,
      0,
      0.00003,
      -0.00001,
      -0.00001,
      0,
      0,
      -0.00002,
      -0.00003,
      -0.00003,
      -0.00004,
      0.00001
    ],
    [
      -0.01296,
      0.04687,
      0.00074,
      0.02998,
      -0.0198,
      0.05324,
      0.03366,
      -0.01463,
      0.08269,
      0.08556,
      -0.0615,
      0.05485,
      -0.0207,
      0.0539,
      0.05338,
      0.06849,
      0.10844,
      0.01435,
      -0.00743,
      -0.02165,
      0.04555,
      0.05886,
      -0.01747,
      0.03209,
      0.09463,
      0.08549,
      0.04616,
      0.06933,
      0.09054,
      0.03935,
      -0.00903,
      0.01846,
      0.00086,
      -0.01492,
      0.00374,
      0.02959
    ],
    [
      -0.00003,
      -0.00001,
      -0.00007,
      0.00004,
      -0.00003,
      -0.00002,
      0,
      0.00004,
      -0.00002,
      -0.00001,
      -0.00006,
      -0.00002,
      0,
      0,
      0.00002,
      -0.00004,
      0.00003,
      0.00004,
      0.00002,
      0.00001,
      -0.00001,
      -0.00003,
      0.00008,
      0.00002,
      -0.00004,
      0,
      -0.00001,
      0.00003,
      -0.00003,
      0.00001,
      0.00002,
      -0.00001,
      -0.00006,
      0.00003,
      0.00006,
      -0.00003
    ],
    [
      -0.06968,
      0.09856,
      0.03895,
      -0.05522,
      -0.11288,
      0.01595,
      0.01899,
      0.16516,
      0.07654,
      -0.09624,
      0.20025,
      0.08992,
      0.07876,
      0.03468,
      0.00367,
      -0.011,
      0.06738,
      0.19027,
      -0.02389,
      -0.05157,
      0.10057,
      0.04412,
      0.00173,
      0.00321,
      0.02858,
      -0.02051,
      -0.01599,
      0.0436,
      0.02377,
      -0.0168,
      0.00403,
      0.03079,
      -0.03809,
      -0.01027,
      0.02592,
      0.07276
    ],
    [
      0.06393,
      -0.09848,
      -0.02439,
      0.09157,
      0.10508,
      0.18827,
      -0.03757,
      -0.11213,
      -0.00116,
      -0.07297,
      -0.00597,
      -0.16297,
      -0.05485,
      -0.05994,
      -0.12355,
      0.04933,
      -0.04898,
      -0.16522,
      -0.00434,
      0.07179,
      -0.09957,
      -0.00512,
      0.01713,
      0.1352,
      -0.0435,
      0.00993,
      0.0122,
      0.01776,
      0.01571,
      -0.01715,
      0.01332,
      -0.02047,
      0.0286,
      0.04153,
      -0.16653,
      -0.06594
    ],
    [
      0.0263,
      0.10476,
      0.07264,
      0.05875,
      0.02785,
      -0.00056,
      0.07324,
      0.03154,
      0.03299,
      0.00106,
      -0.01712,
      -0.01388,
      -0.0408,
      -0.01511,
      0.00605,
      0.01582,
      0.0054,
      -0.02207,
      -0.02045,
      -0.01547,
      0.07856,
      0.08233,
      -0.02302,
      -0.00401,
      0.02082,
      0.05691,
      0.03489,
      0.01794,
      0.05183,
      0.04535,
      -0.02563,
      0.00573,
      0.02778,
      -0.0264,
      0.04131,
      -0.01514
    ],
    [
      0.09184,
      -0.02601,
      -0.0616,
      0.0775,
      0.10476,
      -0.0681,
      0.08998,
      -0.15115,
      -0.00216,
      0.32634,
      -0.40248,
      -0.04807,
      -0.09701,
      0.02154,
      -0.00099,
      0.00722,
      -0.03362,
      -0.28093,
      -0.04101,
      0.06198,
      -0.10373,
      -0.04156,
      0.10028,
      0.00409,
      -0.02733,
      0.02132,
      0.07158,
      -0.00665,
      -0.01525,
      -0.01465,
      0.00389,
      -0.02311,
      0.08066,
      0.02768,
      0.00469,
      -0.01974
    ],
    [
      0.00214,
      0.00019,
      0.00584,
      -0.00501,
      -0.02757,
      0.13598,
      0.01102,
      0.03303,
      -0.05169,
      -0.06192,
      0.08468,
      -0.09903,
      0.06136,
      -0.01992,
      -0.12799,
      -0.05313,
      -0.04883,
      -0.08237,
      -0.01494,
      0.05625,
      -0.04945,
      -0.01966,
      -0.07373,
      0.24239,
      -0.02615,
      -0.05962,
      0.06955,
      -0.00461,
      -0.02455,
      -0.08123,
      -0.00661,
      -0.00174,
      0.04217,
      -0.04098,
      -0.01274,
      -0.01745
    ],
    [
      0.01693,
      -0.00016,
      0.03886,
      -0.02864,
      0.0314,
      -0.01122,
      -0.09852,
      0.04827,
      -0.01965,
      -0.17024,
      -0.08624,
      0.03911,
      0.03062,
      -0.02462,
      -0.00011,
      -0.05627,
      -0.11163,
      0.20356,
      0.05576,
      -0.00998,
      0.15306,
      -0.03394,
      0.14116,
      -0.3742,
      -0.06886,
      -0.05075,
      -0.07688,
      -0.05067,
      -0.09423,
      0.03747,
      0.02752,
      -0.01095,
      0.00794,
      -0.00262,
      0.03096,
      0.03657
    ],
    [
      -0.03877,
      0.05255,
      0.02281,
      -0.04495,
      -0.06665,
      0.04482,
      0.01021,
      0.16382,
      0.00732,
      -0.24034,
      0.23004,
      -0.01397,
      0.06642,
      0.00575,
      -0.05443,
      -0.05877,
      -0.03255,
      0.13726,
      -0.01781,
      0.02931,
      0.08638,
      0.01849,
      -0.02538,
      -0.02483,
      -0.02221,
      -0.00761,
      -0.04465,
      -0.0025,
      0.01876,
      -0.03578,
      0.00198,
      0.01197,
      -0.03394,
      0.01489,
      0.00611,
      0.02869
    ],
    [
      -0.00348,
      0.08092,
      0.05575,
      0.05648,
      0.02516,
      0.01159,
      0.07817,
      0.02794,
      0.02882,
      0.00629,
      -0.02596,
      -0.02872,
      -0.06789,
      -0.02498,
      0.011,
      0.02142,
      0.01506,
      -0.04708,
      -0.03507,
      0.01114,
      0.10267,
      0.11359,
      -0.05654,
      -0.00032,
      0.02517,
      0.08148,
      0.04131,
      0.04051,
      0.07524,
      0.03292,
      -0.0139,
      0.01098,
      -0.00642,
      -0.04016,
      0.04841,
      -0.01619
    ]
  ],
  "b1": [
    1.18523,
    0.21071,
    0.16818,
    0.13357,
    0.00209,
    0.04198,
    0.02376,
    0.81364,
    1.09244,
    -0.11451,
    0.65236,
    -0.16434,
    1.40389,
    0.25094,
    -0.00668,
    0.4542,
    -0.01577,
    0.10545,
    0.82789,
    0.17854
  ],
  "w2": [
    [
      -0.24403,
      0.33628,
      0.04265,
      -0.26583,
      0.08796,
      -0.11555,
      -0.04337,
      0.05774,
      0.36925,
      -0.00004,
      -0.19975,
      0.00008,
      0.15751,
      0.19131,
      -0.14648,
      -0.49792,
      0.30131,
      0.44098,
      0.27816,
      -0.19341
    ],
    [
      -0.06553,
      0.23929,
      0.18462,
      0.18706,
      0.00561,
      -0.05871,
      -0.02465,
      -0.21112,
      -0.4528,
      0.00009,
      -0.03868,
      0.00004,
      -0.37258,
      0.20831,
      -0.04446,
      0.47206,
      -0.02182,
      -0.08276,
      -0.34422,
      -0.01553
    ],
    [
      0.30996,
      -0.57313,
      -0.22635,
      0.08065,
      -0.09462,
      0.17551,
      0.06908,
      0.15312,
      0.08409,
      -0.00007,
      0.23783,
      0.00001,
      0.21516,
      -0.39759,
      0.19128,
      0.02596,
      -0.2771,
      -0.35812,
      0.06722,
      0.2132
    ]
  ],
  "b2": [
    -0.09583,
    -0.28327,
    0.25546
  ],
  "trainedOn": "v3_bidir_56_rallies_15_deadgaps_N3232_H20_reg0.04",
  "cvAcc": 0.6999,
  "cvAuc": 0.7681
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
  racketHit: boolean;
  predBounceIn: boolean;
  predWillCrossNet: boolean;
  dribbleFrame: boolean;
  minBlDistM: number;
  overheadNear: boolean;
  overheadFar: boolean;
  ballNearOverhead: boolean;
  serveReady: boolean;
  maxPlayerSpd: number;
  meanPlayerSpd: number;
  movingPlayers: number;
  playersNearNet: number;
  playersInReadyZone: number;
  recoveryTowardCenter: number;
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

const HISTORY_RETENTION_MS = 5200;
const MAX_HISTORY_LEN = 96;
const LOOKAHEAD_WINDOW_MS = 1000;
const LOOKAHEAD_READY_MS = 800;

export class CourtWorldModel {
  private history: HistoryEntry[] = [];
  private lastPrediction: CourtWorldPrediction | null = null;
  private lastDelayedPrediction: CourtWorldPrediction | null = null;
  private lastAwareness: CourtAwarenessSnapshot | null = null;
  private lastAwarenessPlayers: Array<{ side: 'near' | 'far'; u: number; v: number; ts: number }> | null = null;
  private lastRecoveryVal = 0;
  private lastBallSample: { u: number; v: number; ts: number; side: 'near' | 'far' } | null = null;
  private prevBallSample: { u: number; v: number; ts: number } | null = null;
  private pendingBounceInTs = -1e9;
  private pendingRacketHitTs = -1e9;
  private pendingPhysicsHint: { ts: number; predBounceIn: boolean; predWillCrossNet: boolean } | null = null;
  private weights: WorldMlpWeights;
  private causalWeights: WorldMlpWeights;

  constructor(
    bidirWeights: WorldMlpWeights = WORLD_MODEL_WEIGHTS,
    causalWeights: WorldMlpWeights = WORLD_MODEL_CAUSAL_WEIGHTS
  ) {
    this.weights = bidirWeights;
    this.causalWeights = causalWeights;
  }

  reset(): void {
    this.history = [];
    this.lastPrediction = null;
    this.lastDelayedPrediction = null;
    this.lastAwareness = null;
    this.lastAwarenessPlayers = null;
    this.lastRecoveryVal = 0;
    this.lastBallSample = null;
    this.prevBallSample = null;
    this.pendingBounceInTs = -1e9;
    this.pendingRacketHitTs = -1e9;
    this.pendingPhysicsHint = null;
  }

  getLastPrediction(): CourtWorldPrediction | null {
    return this.lastPrediction;
  }

  getLastDelayedPrediction(): CourtWorldPrediction | null {
    return this.lastDelayedPrediction;
  }

  recordBounceIn(ts: number): void {
    this.pendingBounceInTs = ts;
  }

  recordRacketHit(ts: number): void {
    this.pendingRacketHitTs = ts;
  }

  recordPhysicsHint(ts: number, predBounceIn: boolean, predWillCrossNet: boolean): void {
    this.pendingPhysicsHint = { ts, predBounceIn, predWillCrossNet };
  }

  /**
   * Updates the cached 4-player awareness snapshot without pushing duplicate
   * `ballPresent: false` entries when a ball sample was just recorded (<85ms ago).
   */
  updateAwareness(awareness: CourtAwarenessSnapshot, ts: number): CourtWorldPrediction {
    this.updatePlayerRecovery(awareness, ts);
    this.lastAwareness = awareness;
    const lastEntry = this.history.length > 0 ? this.history[this.history.length - 1] : null;
    if (lastEntry && ts - lastEntry.ts <= 85 && this.lastPrediction) {
      return this.lastPrediction;
    }
    return this.step({ ts, ballPresent: false, awareness });
  }

  private updatePlayerRecovery(aw: CourtAwarenessSnapshot, ts: number): void {
    if (!aw.players || aw.players.length === 0) return;
    if (this.lastAwarenessPlayers && this.lastAwarenessPlayers.length > 0) {
      const prevTs = this.lastAwarenessPlayers[0].ts;
      const dtMs = ts - prevTs;
      if (dtMs >= 40 && dtMs <= 1200) {
        const dtSec = dtMs / 1000;
        let sumRec = 0;
        let matched = 0;
        for (const p of aw.players) {
          let bestPrev: { side: 'near' | 'far'; u: number; v: number; ts: number } | null = null;
          let bestD = 3.5;
          for (const prev of this.lastAwarenessPlayers) {
            if (prev.side !== p.side) continue;
            const d = uvDistM(p.u, p.v, prev.u, prev.v);
            if (d < bestD) {
              bestD = d;
              bestPrev = prev;
            }
          }
          if (!bestPrev) continue;
          const anchorV = p.side === 'near' ? 82 : 18;
          const prevDist = uvDistM(bestPrev.u, bestPrev.v, 50, anchorV);
          const curDist = uvDistM(p.u, p.v, 50, anchorV);
          sumRec += clamp((prevDist - curDist) / dtSec, -4, 4);
          matched += 1;
        }
        if (matched > 0) {
          this.lastRecoveryVal = sumRec / matched;
        }
      }
    }
    this.lastAwarenessPlayers = aw.players.map((p) => ({ side: p.side, u: p.u, v: p.v, ts }));
  }

  step(input: CourtWorldFrameInput): CourtWorldPrediction {
    const ts = input.ts;
    if (input.awareness) {
      if (input.awareness !== this.lastAwareness) {
        this.updatePlayerRecovery(input.awareness, ts);
      }
      this.lastAwareness = input.awareness;
    }
    const aw = this.lastAwareness;

    const u = input.ballU ?? 50;
    const v = input.ballV ?? 50;
    const zM = clamp(input.ballZM ?? 0, 0, 12);

    let speedMps = clamp(input.ballSpeedMps ?? 0, 0, 65);
    let netCrossed = Boolean(input.netCrossed);
    const bounceIn = Boolean(
      input.bounceIn || (ts - this.pendingBounceInTs >= 0 && ts - this.pendingBounceInTs <= 220)
    );
    const racketHit = Boolean(
      input.racketHit || (ts - this.pendingRacketHitTs >= 0 && ts - this.pendingRacketHitTs <= 220)
    );

    let predBounceIn = Boolean(input.predBounceIn);
    let predWillCrossNet = Boolean(input.predWillCrossNet);
    if (
      this.pendingPhysicsHint &&
      ts - this.pendingPhysicsHint.ts >= 0 &&
      ts - this.pendingPhysicsHint.ts <= 240
    ) {
      if (this.pendingPhysicsHint.predBounceIn) predBounceIn = true;
      if (this.pendingPhysicsHint.predWillCrossNet) predWillCrossNet = true;
    }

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
        // Fallback velocity extrapolation when no explicit physics hint is active
        if (!predBounceIn && !predWillCrossNet && dtMs >= 20 && dtMs <= 650 && speedMps >= 10) {
          const dtSec = dtMs / 1000;
          const vu = (u - this.lastBallSample.u) / dtSec;
          const vv = (v - this.lastBallSample.v) / dtSec;
          if ((v > 50 && vv < -8) || (v < 50 && vv > 8)) {
            const tNet = (50 - v) / vv;
            if (tNet > 0 && tNet <= 1.2) predWillCrossNet = true;
          }
          const projU = u + vu * 0.7;
          const projV = v + vv * 0.7;
          if (projU >= 0 && projU <= 100 && projV >= 0 && projV <= 100 && ((v > 50 && vv < -8) || (v < 50 && vv > 8))) {
            predBounceIn = true;
          }
        }
      }
      this.prevBallSample = this.lastBallSample
        ? { u: this.lastBallSample.u, v: this.lastBallSample.v, ts: this.lastBallSample.ts }
        : null;
      this.lastBallSample = { u, v, ts, side };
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

    const playersNearNet = aw
      ? aw.players.filter((p) => p.v >= 28 && p.v <= 72).length
      : 0;
    const playersInReadyZone = aw
      ? aw.players.filter((p) => p.u >= 5 && p.u <= 95 && p.v >= 4 && p.v <= 96).length
      : 0;

    const entry: HistoryEntry = {
      ts,
      ballPresent: input.ballPresent,
      u,
      v,
      zM,
      speedMps,
      netCrossed,
      bounceIn,
      racketHit,
      predBounceIn,
      predWillCrossNet,
      dribbleFrame,
      minBlDistM,
      overheadNear,
      overheadFar,
      ballNearOverhead,
      serveReady: Boolean(aw?.serveReadyFormation),
      maxPlayerSpd: aw?.maxPlayerSpeedMps ?? 0,
      meanPlayerSpd: aw?.meanPlayerSpeedMps ?? 0,
      movingPlayers: aw?.movingPlayersCount ?? 0,
      playersNearNet,
      playersInReadyZone,
      recoveryTowardCenter: this.lastRecoveryVal,
      bentOver: Boolean(aw?.bentOverNear || aw?.bentOverFar),
    };

    this.history.push(entry);
    const cutoff = ts - HISTORY_RETENTION_MS;
    while (this.history.length > 0 && this.history[0].ts < cutoff) {
      this.history.shift();
    }
    if (this.history.length > MAX_HISTORY_LEN) {
      this.history.splice(0, this.history.length - MAX_HISTORY_LEN);
    }

    const pred = this.evaluateAt(ts)!;
    this.lastPrediction = pred;

    const delayedTargetTs = ts - LOOKAHEAD_WINDOW_MS;
    if (this.history.length > 0 && delayedTargetTs >= this.history[0].ts) {
      const delayed = this.evaluateAt(delayedTargetTs);
      if (delayed && delayed.hasLookahead) {
        this.lastDelayedPrediction = delayed;
      }
    }

    return pred;
  }

  /**
   * Evaluates the bidirectional 36-feature model centered at `targetTs`, using past
   * `[targetTs - 3000, targetTs]` and future `(targetTs, targetTs + 1000]`.
   */
  evaluateAt(targetTs: number): CourtWorldPrediction | null {
    if (this.history.length === 0) return null;
    const latestTs = this.history[this.history.length - 1].ts;
    const hasLookahead = latestTs - targetTs >= LOOKAHEAD_READY_MS;

    // Locate latest entry at or before targetTs for instantaneous context
    let curEntry: HistoryEntry | null = null;
    let lastFastOrCrossTs = -1e9;
    let lastAnchorTs = -1e9;

    // Causal aggregates [targetTs - 3000, targetTs]
    let n05 = 0, b05 = 0;
    let n15 = 0, b15 = 0, spdSum15 = 0, spdMax15 = 0, zMax15 = 0, nc15 = 0;
    let sr15 = 0, pSpdMax15 = 0, pSpdSum15 = 0, recSum15 = 0;
    let n20 = 0, b20 = 0, bl20 = 0, dr20 = 0, minBl20 = 12.0;
    let minU20 = Infinity, maxU20 = -Infinity;
    let n30 = 0, b30 = 0, nc30 = 0, bi30 = 0;
    let minV30 = Infinity, maxV30 = -Infinity;
    let ohNear12 = 0, ohFar12 = 0, bNearOh12 = 0;
    let ohNear08 = false, ohFar08 = false;

    // Future aggregates (targetTs, targetTs + 1000]
    let fn = 0, fb = 0, fSpdMax = 0, fNc = 0, fBi = 0, fPSpdSum = 0;
    let fMinV = Infinity, fMaxV = -Infinity;

    for (let i = this.history.length - 1; i >= 0; i -= 1) {
      const h = this.history[i];
      if (h.ts > targetTs) {
        if (h.ts - targetTs <= LOOKAHEAD_WINDOW_MS) {
          fn += 1;
          if (h.ballPresent) {
            fb += 1;
            if (h.speedMps > fSpdMax) fSpdMax = h.speedMps;
            if (h.v < fMinV) fMinV = h.v;
            if (h.v > fMaxV) fMaxV = h.v;
          }
          if (h.netCrossed) fNc += 1;
          if (h.bounceIn) fBi += 1;
          fPSpdSum += h.meanPlayerSpd;
        }
        continue;
      }

      if (!curEntry) curEntry = h;
      if (lastFastOrCrossTs < -1e8 && (h.speedMps >= 12 || h.netCrossed)) {
        lastFastOrCrossTs = h.ts;
      }
      if (lastAnchorTs < -1e8 && (h.netCrossed || h.bounceIn || h.racketHit)) {
        lastAnchorTs = h.ts;
      }

      const age = targetTs - h.ts;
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
        recSum15 += h.recoveryTowardCenter;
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

    if (!curEntry) {
      curEntry = this.history[0];
    }

    const vRange30 = maxV30 > minV30 ? clamp(maxV30 - minV30, 0, 110) : 0;
    const uRange20 = maxU20 > minU20 ? clamp(maxU20 - minU20, 0, 110) : 0;
    const ballBaselineRate20 = b20 > 0 ? bl20 / b20 : 0;
    const secSinceFast = clamp((targetTs - lastFastOrCrossTs) / 1000, 0, 6);

    const futBallPres = fn > 0 ? fb / fn : 0;
    const futVRange = fMaxV > fMinV ? clamp(fMaxV - fMinV, 0, 110) : 0;
    const futPSpdMean = fn > 0 ? clamp(fPSpdSum / fn, 0, 10) : 0;

    // Cyclic shot phase anchored on last netCrossed / bounceIn / racketHit
    let cycleSin = 0;
    let cycleCos = 1;
    if (lastAnchorTs > -1e8) {
      const theta = 2 * Math.PI * clamp((targetTs - lastAnchorTs) / 1800, 0, 1);
      cycleSin = Number(Math.sin(theta).toFixed(5));
      cycleCos = Number(Math.cos(theta).toFixed(5));
    }

    const features: number[] = [
      // 0..23 causal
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
      clamp(curEntry.maxPlayerSpd, 0, 10),
      clamp(pSpdMax15, 0, 10),
      n15 > 0 ? clamp(pSpdSum15 / n15, 0, 10) : 0,
      Math.min(4, curEntry.movingPlayers),
      secSinceFast,
      vRange30,
      uRange20,
      ballBaselineRate20,
      Math.min(4, curEntry.playersNearNet),
      // 24..29 future lookahead (t, t + 1.0s]
      futBallPres,
      clamp(fSpdMax, 0, 55),
      Math.min(4, fNc),
      Math.min(4, fBi),
      futVRange,
      futPSpdMean,
      // 30..35 Vid2Player3D-inspired
      curEntry.predBounceIn ? 1 : 0,
      curEntry.predWillCrossNet ? 1 : 0,
      cycleSin,
      cycleCos,
      Math.min(4, curEntry.playersInReadyZone),
      n15 > 0 ? clamp(recSum15 / n15, -4, 4) : 0,
    ];

    const probs = hasLookahead
      ? this.inferProbs(features, this.weights)
      : this.inferProbs(
          CAUSAL_FEATURE_INDICES.map((idx) => features[idx]),
          this.causalWeights
        );
    const maxP = Math.max(probs.dead, probs.pre_serve, probs.in_play);
    const state: CourtWorldState =
      probs.in_play === maxP ? 'in_play' : probs.pre_serve === maxP ? 'pre_serve' : 'dead';

    const dribbleRate = features[9];
    const explicitPoseDribble =
      dribbleRate >= 0.35 &&
      !ohNear08 &&
      !ohFar08 &&
      nc15 === 0 &&
      spdMax15 < 11.5 &&
      (!hasLookahead || (fNc === 0 && fSpdMax < 11.5));
    const preServeBounceActive =
      (probs.pre_serve >= 0.62 && probs.in_play < 0.35 && !ohNear08 && !ohFar08) ||
      explicitPoseDribble;

    let overheadServeSide: 'near' | 'far' | null = null;
    if (ohNear08 && !ohFar08) overheadServeSide = 'near';
    else if (ohFar08 && !ohNear08) overheadServeSide = 'far';
    else if (ohNear08 && ohFar08) {
      overheadServeSide = curEntry.overheadNear ? 'near' : 'far';
    }

    return {
      ts: targetTs,
      state,
      probs,
      preServeBounceActive,
      overheadServeSide,
      hasLookahead,
      features,
    };
  }

  private inferProbs(
    features: number[],
    model: WorldMlpWeights
  ): { dead: number; pre_serve: number; in_play: number } {
    const { mean, std, w1, b1, w2, b2 } = model;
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

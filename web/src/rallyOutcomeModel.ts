/**
 * Lightweight browser-native 3-class in-rally outcome classifier.
 *
 * Only resolves uncertain in-rally `rally_timeout` endings (`serve_fault` is
 * handled directly by physics/serve geometry). Using a compact 11-feature
 * vector avoids overfitting on club-match datasets and ships pure TypeScript
 * weights with zero runtime dependencies or cloud calls.
 *
 * Retrain via: `node scripts/train-rally-classifier.mjs`
 */

import { uvToCourtM } from './physics.ts';
import type { PointEvent } from './pointEngine.ts';

export type MlRallyOutcome = 'rally_out' | 'rally_net' | 'winner';

export interface MlOutcomePrediction {
  outcome: MlRallyOutcome;
  confidence: number;
  probs: Record<MlRallyOutcome, number>;
}

export const RALLY_FEATURE_NAMES = [
  'durSec',
  'bCount',
  'bIn',
  'nCount',
  'netCrossings',
  'netEvt',
  'lastNearNetFrames',
  'lastOutZoneFrames',
  'tailOutDist',
  'maxOutDist',
  'endSpeedMps',
] as const;

export const RALLY_OUTCOME_CLASSES: readonly MlRallyOutcome[] = [
  'rally_out',
  'rally_net',
  'winner',
] as const;

// BEGIN_TRAINED_MODEL_WEIGHTS
export const RALLY_OUTCOME_MODEL = {
  version: 2,
  trainedOnCount: 38,
  cvAccuracy: 0.5526,
  regularization: 0.6,
  classes: RALLY_OUTCOME_CLASSES,
  featureNames: RALLY_FEATURE_NAMES,
  mean: [7.797368,4.210526,3.342105,0.394737,4.921053,0.131579,2.184211,6.684211,10.752632,20.365789,35.708073],
  std: [5.068348,2.857657,2.784131,0.488794,2.506639,0.338032,3.21882,5.439162,11.214083,9.283723,17.020655],
  weights: [[0.041408,-0.018904,-0.076496,-0.081169,0.023267,-0.017643,-0.148076,0.247213,0.092988,0.101273,0.052332],[0.018276,0.052025,0.117805,0.163096,0.073149,0.054072,0.135898,-0.179498,-0.179355,0.044391,0.047508],[-0.059684,-0.03312,-0.041309,-0.081926,-0.096416,-0.036429,0.012177,-0.067715,0.086367,-0.145664,-0.09984]],
  bias: [-0.012462,-0.069895,0.082357],
};
// END_TRAINED_MODEL_WEIGHTS

export function predictRallyOutcome(features: number[]): MlOutcomePrediction {
  const { classes, mean, std, weights, bias } = RALLY_OUTCOME_MODEL;
  const x = features.map((v, j) => (v - (mean[j] ?? 0)) / (std[j] || 1));
  const logits = weights.map((w, k) => {
    let acc = bias[k] ?? 0;
    for (let j = 0; j < w.length; j += 1) {
      acc += w[j] * (x[j] ?? 0);
    }
    return acc;
  });
  const maxLogit = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - maxLogit));
  const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
  const probsArr = exps.map((e) => e / sumExp);

  let bestIdx = 0;
  for (let k = 1; k < probsArr.length; k += 1) {
    if (probsArr[k] > probsArr[bestIdx]) bestIdx = k;
  }
  const probs: Record<MlRallyOutcome, number> = {
    rally_out: probsArr[0] ?? 0,
    rally_net: probsArr[1] ?? 0,
    winner: probsArr[2] ?? 0,
  };
  return {
    outcome: classes[bestIdx] ?? 'winner',
    confidence: probsArr[bestIdx] ?? 0,
    probs,
  };
}

interface BallSampleRec {
  u: number;
  v: number;
  ts: number;
  speedMps: number;
}

/**
 * Shared 11-feature extractor used identically by `scripts/train-rally-classifier.mjs`
 * and runtime `MatchTurnTracker`.
 */
export class RallyFeatureCollector {
  private startTs = 0;
  private bCount = 0;
  private bIn = 0;
  private nCount = 0;
  private netCrossings = 0;
  private lastSide: 'near' | 'far' | null = null;
  private netEvt = 0;
  private prevM: { x: number; y: number } | null = null;
  private prevTs = 0;
  private recentBalls: BallSampleRec[] = [];

  reset(startTs = 0): void {
    this.startTs = startTs;
    this.bCount = 0;
    this.bIn = 0;
    this.nCount = 0;
    this.netCrossings = 0;
    this.lastSide = null;
    this.netEvt = 0;
    this.prevM = null;
    this.prevTs = 0;
    this.recentBalls = [];
  }

  onBall(u: number, v: number, ts: number): void {
    if (this.startTs <= 0) this.startTs = ts;
    const m = uvToCourtM(u, v);
    const side: 'near' | 'far' = v < 50 ? 'far' : 'near';
    if (this.lastSide && side !== this.lastSide) {
      this.netCrossings += 1;
    }
    this.lastSide = side;

    let speedMps = 0;
    if (this.prevM && ts > this.prevTs && ts - this.prevTs < 500) {
      const sp = Math.hypot(m.x - this.prevM.x, m.y - this.prevM.y) / ((ts - this.prevTs) / 1000);
      if (sp < 70) {
        speedMps = sp;
      }
    }
    this.prevM = m;
    this.prevTs = ts;

    this.recentBalls.push({ u, v, ts, speedMps });
    const cutoff = ts - 3500;
    while (this.recentBalls.length > 80 || (this.recentBalls.length > 1 && this.recentBalls[0].ts < cutoff)) {
      this.recentBalls.shift();
    }
  }

  onBounce(_u: number, _v: number, callLabel: string, _ts: number): void {
    this.bCount += 1;
    if (callLabel === 'IN') this.bIn += 1;
  }

  onNet(_ts: number): void {
    this.nCount += 1;
  }

  onRacketHit(_ts: number): void {
    // kept for API symmetry with MatchTurnTracker
  }

  onEngineEvent(ev: PointEvent): void {
    if (ev.reason === 'net' || ev.type === 'net') this.netEvt += 1;
  }

  extractFeatures(endTs: number, explicitDurSec?: number): number[] {
    const durSec =
      typeof explicitDurSec === 'number' && Number.isFinite(explicitDurSec)
        ? Math.max(0, explicitDurSec)
        : Math.max(0, (endTs - this.startTs) / 1000);

    const tailCutoff = endTs - 2000;
    let lastNearNetFrames = 0;
    let lastOutZoneFrames = 0;
    let minBallU = 50;
    let maxBallU = 50;
    let minBallV = 50;
    let maxBallV = 50;
    let endSpeedMps = 0;
    let tailBall: BallSampleRec | null = null;

    for (const s of this.recentBalls) {
      if (s.ts < tailCutoff || s.ts > endTs + 50) continue;
      tailBall = s;
      if (s.u < minBallU) minBallU = s.u;
      if (s.u > maxBallU) maxBallU = s.u;
      if (s.v < minBallV) minBallV = s.v;
      if (s.v > maxBallV) maxBallV = s.v;
      if (s.v >= 38 && s.v <= 62) lastNearNetFrames += 1;
      if (s.u < 0 || s.u > 100 || s.v < 0 || s.v > 100) lastOutZoneFrames += 1;
      if (s.ts >= endTs - 1500 && s.speedMps > endSpeedMps) endSpeedMps = s.speedMps;
    }

    const tailOutDist = tailBall
      ? Math.max(0, -tailBall.u, tailBall.u - 100, -tailBall.v, tailBall.v - 100)
      : 0;
    const maxOutDist = Math.max(0, -minBallU, maxBallU - 100, -minBallV, maxBallV - 100);

    return [
      durSec,
      this.bCount,
      this.bIn,
      this.nCount,
      this.netCrossings,
      this.netEvt,
      lastNearNetFrames,
      lastOutZoneFrames,
      tailOutDist,
      maxOutDist,
      endSpeedMps,
    ];
  }

  predict(endTs: number): MlOutcomePrediction | null {
    if (RALLY_OUTCOME_MODEL.trainedOnCount <= 0) return null;
    if (this.recentBalls.length === 0 && this.bCount === 0 && this.nCount === 0) return null;
    return predictRallyOutcome(this.extractFeatures(endTs));
  }
}

/**
 * Live trajectory predictor: wires per-frame tracked ball samples into the
 * metric 3D drag+Magnus predictor (physics.ts) during a point.
 *
 * Before this module, fitTrajectory3D/predictFlight were library-only:
 * TennisCoach fed court-uv samples to the point engine for segmentation and
 * classified bounces after the fact, but no predicted bounce, uncertainty or
 * net clearance was ever computed in the realtime path.
 *
 * Data flow (realtime):
 *   OnDeviceLineJudge (optical ~30 fps + TrackNet anchors)
 *     -> TennisCoach.applyTrackerResult
 *     -> MatchTurnTracker.onBallSample(u, v, ts, { zM, calibrationLocked })
 *     -> PointEngine.onBall (segmentation / dead-ball gating)
 *     -> LiveTrajectoryPredictor.onSample (this module)
 *     -> PointEngine.onPrediction (arm / close-call deferral / recovery)
 *
 * Cadence / cost: samples are buffered every frame (bounded ring, no fit),
 * but the Gauss-Newton fit runs at most once per PREDICT_MIN_INTERVAL_MS
 * (66 ms, ~15 Hz) and only while a point is in play (serve_flight/rally),
 * with >= 6 samples spanning >= 110 ms. A fit measured ~2.4 ms on synthetic
 * 16-sample windows in Node, so 15 Hz is ~4% of one core worst case and
 * leaves the 33 ms frame budget to tracking. Between points the buffer is
 * still maintained (so serve-launch samples are available the moment the
 * engine confirms a serve) but nothing is fitted, emitted or armed: a
 * passed-around dead ball can never produce a prediction-driven call.
 *
 * Height honesty: a metric fit needs a metric height. Samples without zM
 * (court calibration not locked, so the tracker has no height estimate) are
 * counted and dropped, never fitted with an invented z. Fit quality is
 * gated on RMS residual: only 'good' fits may drive missed-bounce recovery
 * in the point engine; 'usable' fits may flag close calls for deferral;
 * 'poor' fits are reported for diagnostics and otherwise ignored.
 */

import {
  cameraFromCourtQuad,
  classifyCourtBounce,
  fitTrajectory3D,
  fitTrajectoryImage,
  predictFlight,
  uvToCourtM,
  type BounceClassification,
  type CourtCamera,
  type CourtQuadNorm,
  type MetricSample,
} from './physics.ts';

export const PREDICT_MIN_INTERVAL_MS = 66;
export const PREDICT_MIN_SAMPLES = 6;
export const PREDICT_MIN_SPAN_MS = 110;
export const PREDICT_MAX_WINDOW_MS = 600;
export const PREDICT_GAP_RESET_MS = 400;
/** RMS at/below this may drive missed-bounce recovery (with other gates). */
export const PREDICT_RMS_GOOD_MAX_M = 0.2;
/** RMS at/below this may flag close calls; above it the fit is ignored. */
export const PREDICT_RMS_USABLE_MAX_M = 0.45;
/** Slowest ball worth fitting; below this it is a pass/roll, not a shot. */
export const PREDICT_MIN_SPEED_MPS = 7;

export interface LiveBallSample {
  u: number; // court uv 0..100 (doubles width / far->near baseline)
  v: number;
  /** Height above court in metres, when the tracker has a calibrated
   *  estimate. Undefined = no metric prediction for this sample. */
  zM?: number;
  ts: number; // ms
  calibrationLocked?: boolean;
  /** Image position 0..1000 + calibrated quad: enables camera-model
   *  image-space fitting, which is the accurate path (see physics.ts).
   *  Without these, falls back to uv+z metric fitting. */
  imgX?: number;
  imgY?: number;
  quad?: CourtQuadNorm;
  aspect?: number;
}

export interface PredictionContext {
  /** True only in serve_flight/rally. Dead balls are never predicted. */
  inPlay: boolean;
  isServe: boolean;
  serverSide: 'near' | 'far';
  serveBox: 'deuce' | 'ad';
  courtMode: 'singles' | 'doubles';
  expectedSide?: 'near' | 'far';
}

export type PredictionQuality = 'good' | 'usable' | 'poor';

export interface LivePrediction {
  /** Timestamp of the newest sample the fit is based on. */
  ts: number;
  bounce: {
    u: number;
    v: number;
    xM: number;
    yM: number;
    ts: number; // predicted ground-contact time
    tSec: number; // seconds after `ts`
    sigmaAlongM: number;
    sigmaAcrossM: number;
    confidence: number; // 0..1
    impactSpeedMps: number;
  } | null;
  net: {
    clearanceM: number; // < 0 = into the net
    heightM: number;
    xM: number;
    tSec: number;
    willHitNet: boolean;
    /** Clearance within a ball radius of the cord: possible let on serve. */
    possibleLet: boolean;
  } | null;
  classification: BounceClassification | null;
  speedMps: number;
  /** Fitted velocity at the newest sample (for along-track recovery gates). */
  vxMps: number;
  vyMps: number;
  vzMps: number;
  magnusAx: number;
  magnusAz: number; // topspin < 0
  rmsErrM: number;
  samplesUsed: number;
  samplesRejected: number;
  quality: PredictionQuality;
  /** Margin is far beyond uncertainty: safe to act on if the bounce
   *  detector misses the bounce entirely. Never true for close calls. */
  decisive: boolean;
  closeCall: boolean;
}

export interface LivePredictorStats {
  samplesIngested: number;
  samplesWithoutHeight: number;
  fitsRun: number;
  fitsFailed: number;
  shotResets: number;
  lastFitAtMs: number;
}

const MAX_BUFFER = 32;

export class LiveTrajectoryPredictor {
  private buffer: MetricSample[] = [];
  private imgBuffer: Array<{ x: number; y: number; ts: number }> = [];
  private camera: CourtCamera | null = null;
  private cameraKey = '';
  private lastFitAtMs = -Infinity;
  private lastFitSampleTs = -Infinity;
  lastPrediction: LivePrediction | null = null;
  readonly stats: LivePredictorStats = {
    samplesIngested: 0,
    samplesWithoutHeight: 0,
    fitsRun: 0,
    fitsFailed: 0,
    shotResets: 0,
    lastFitAtMs: 0,
  };

  reset(): void {
    this.buffer.length = 0;
    this.imgBuffer.length = 0;
    this.lastPrediction = null;
    this.lastFitAtMs = -Infinity;
    this.lastFitSampleTs = -Infinity;
  }

  /** Drop the current shot's samples (bounce / net / point end / new hit). */
  resetShot(): void {
    if (this.buffer.length > 0) this.stats.shotResets += 1;
    this.buffer.length = 0;
    this.imgBuffer.length = 0;
    this.lastPrediction = null;
    this.lastFitSampleTs = -Infinity;
  }

  get bufferedSamples(): number {
    return this.buffer.length;
  }

  /**
   * Ingest one per-frame sample. Returns a fresh prediction only when a fit
   * actually ran this call (throttled); otherwise null. The freshest
   * prediction is always on `lastPrediction`.
   */
  onSample(sample: LiveBallSample, ctx: PredictionContext): LivePrediction | null {
    this.stats.samplesIngested += 1;
    const hasImage =
      typeof sample.imgX === 'number' && typeof sample.imgY === 'number' &&
      !!sample.quad && sample.calibrationLocked !== false;
    if (
      !hasImage &&
      (typeof sample.zM !== 'number' ||
        !Number.isFinite(sample.zM) ||
        sample.calibrationLocked === false)
    ) {
      // No calibrated metric height: do not invent one. Also drop any stale
      // shot so a later calibrated sample cannot fit across the gap.
      this.stats.samplesWithoutHeight += 1;
      return null;
    }

    const { x, y } = uvToCourtM(sample.u, sample.v);
    const metric: MetricSample = {
      x,
      y,
      z: Math.max(0.02, Math.min(8, sample.zM ?? 1)),
      ts: sample.ts,
    };

    const prev = this.buffer[this.buffer.length - 1];
    if (prev) {
      const dtMs = metric.ts - prev.ts;
      if (dtMs <= 0) return null; // out-of-order / duplicate frame
      const jumpM = Math.hypot(metric.x - prev.x, metric.y - prev.y, metric.z - prev.z);
      if (dtMs > PREDICT_GAP_RESET_MS || (dtMs < 60 && jumpM > 3.5)) {
        this.resetShot(); // gap or teleport: not the same flight
      } else if (this.buffer.length >= 2) {
        const prevPrev = this.buffer[this.buffer.length - 2];
        const dtPrev = Math.max(1, prev.ts - prevPrev.ts) / 1000;
        const dtNow = dtMs / 1000;
        const vyPrev = (prev.y - prevPrev.y) / dtPrev;
        const vyNow = (metric.y - prev.y) / dtNow;
        const vzPrev = (prev.z - prevPrev.z) / dtPrev;
        const vzNow = (metric.z - prev.z) / dtNow;
        // Racket hit: longitudinal direction reverses at shot speed.
        const hitReversal =
          Math.sign(vyPrev) !== Math.sign(vyNow) &&
          Math.abs(vyPrev) > 6 &&
          Math.abs(vyNow) > 6;
        // Bounce between samples: was descending into the ground, now rising
        // from near ground level, or z bottomed out at the previous sample.
        // Fitting across a bounce bends the arc.
        const bounced =
          (prev.z <= 0.35 && vzPrev < -1 && vzNow > 1 && metric.z > prev.z + 0.03) ||
          (prev.z <= 0.45 && prevPrev.z > prev.z + 0.02 && metric.z > prev.z + 0.05);
        if (hitReversal || bounced) this.resetShot();
      }
    }

    this.buffer.push(metric);
    if (hasImage) {
      this.imgBuffer.push({ x: sample.imgX! / 1000, y: sample.imgY! / 1000, ts: sample.ts });
      const key = JSON.stringify(sample.quad) + '|' + (sample.aspect ?? 16 / 9);
      if (key !== this.cameraKey) {
        this.cameraKey = key;
        this.camera = cameraFromCourtQuad(sample.quad!, sample.aspect ?? 16 / 9);
      }
    } else {
      this.imgBuffer.length = 0;
    }
    // Bounded window: last PREDICT_MAX_WINDOW_MS, at most MAX_BUFFER samples.
    while (
      this.buffer.length > MAX_BUFFER ||
      (this.buffer.length > 0 && metric.ts - this.buffer[0].ts > PREDICT_MAX_WINDOW_MS)
    ) {
      this.buffer.shift();
      if (this.imgBuffer.length > 0) this.imgBuffer.shift();
    }
    while (this.imgBuffer.length > this.buffer.length) this.imgBuffer.shift();

    if (!ctx.inPlay) return null; // dead ball: buffer only, never predict
    // Ball at ground level: bounce is imminent or just happened and the
    // window may straddle it. Keep the earlier armed prediction instead of
    // refitting across the bounce.
    if (!hasImage && metric.z <= 0.3) return null;
    if (metric.ts - this.lastFitAtMs < PREDICT_MIN_INTERVAL_MS) return null;
    if (metric.ts === this.lastFitSampleTs) return null;
    if (this.buffer.length < PREDICT_MIN_SAMPLES) return null;
    const spanMs = metric.ts - this.buffer[0].ts;
    if (spanMs < PREDICT_MIN_SPAN_MS) return null;

    // Cheap speed gate before the fit: slow balls are passes, not shots.
    const first = this.buffer[0];
    const roughSpeed =
      Math.hypot(metric.x - first.x, metric.y - first.y) / (spanMs / 1000);
    if (roughSpeed < PREDICT_MIN_SPEED_MPS) return null;

    this.lastFitAtMs = metric.ts;
    this.stats.lastFitAtMs = metric.ts;
    this.lastFitSampleTs = metric.ts;
    this.stats.fitsRun += 1;

    let fit = null as ReturnType<typeof fitTrajectory3D>;
    let rmsImageNorm: number | null = null;
    if (hasImage && this.camera && this.imgBuffer.length >= PREDICT_MIN_SAMPLES) {
      const f0 = this.buffer[0];
      const spanS = Math.max(0.05, (metric.ts - f0.ts) / 1000);
      const init = {
        x: f0.x, y: f0.y, z: Math.max(0.2, f0.z),
        vx: (metric.x - f0.x) / spanS,
        vy: (metric.y - f0.y) / spanS,
        vz: (metric.z - f0.z) / spanS,
        ts: f0.ts,
      };
      const imgFit = fitTrajectoryImage(this.imgBuffer, this.camera, init);
      if (imgFit) { fit = imgFit; rmsImageNorm = imgFit.rmsImageNorm; }
    }
    if (!fit) fit = fitTrajectory3D(this.buffer);
    if (!fit) {
      this.stats.fitsFailed += 1;
      return null;
    }

    // Uncertainty must reflect how well the metric samples actually fit,
    // not just the predictor's horizon growth.
    // Floor reflects court-calibration / uv-mapping error, which a clean
    // synthetic-looking fit must not talk us out of: close-call deferral
    // depends on this not collapsing toward zero as the bounce nears.
    // Image-fit sigma calibrated on simulated fence-camera trials: raw
    // sigma under-reads true bounce error ~3.5x at the far end (2 px there
    // is ~0.6 m longitudinal), so inflate before close-call/decisive gates.
    const uncertaintyM = rmsImageNorm !== null
      ? Math.max(0.15, 3 * fit.rmsErrM)
      : Math.max(0.12, 2 * fit.rmsErrM);
    const flight = predictFlight(fit.latest, {
      magnusAx: fit.magnusAx,
      magnusAz: fit.magnusAz,
      uncertaintyM,
    });

    const quality: PredictionQuality = rmsImageNorm !== null
      ? rmsImageNorm <= 2 ? 'good' : rmsImageNorm <= 4.5 ? 'usable' : 'poor'
      : fit.rmsErrM <= PREDICT_RMS_GOOD_MAX_M
        ? 'good'
        : fit.rmsErrM <= PREDICT_RMS_USABLE_MAX_M
          ? 'usable'
          : 'poor';

    let classification: BounceClassification | null = null;
    if (flight.bounce && quality !== 'poor') {
      classification = classifyCourtBounce(flight.bounce.u, flight.bounce.v, {
        courtMode: ctx.courtMode,
        isServe: ctx.isServe,
        serverSide: ctx.serverSide,
        serveBox: ctx.serveBox,
        expectedSide: ctx.isServe ? undefined : ctx.expectedSide,
        uncertaintyM: Math.max(uncertaintyM, flight.bounce.sigmaAlongM),
      });
    }

    const sigma = flight.bounce
      ? Math.max(flight.bounce.sigmaAlongM, flight.bounce.sigmaAcrossM)
      : Infinity;
    const decisive =
      quality === 'good' &&
      classification !== null &&
      flight.bounce !== null &&
      !classification.closeCall &&
      Math.abs(classification.marginM) > Math.max(0.5, 3 * sigma) &&
      flight.bounce.confidence >= 0.7;

    const prediction: LivePrediction = {
      ts: metric.ts,
      bounce: flight.bounce
        ? {
            u: flight.bounce.u,
            v: flight.bounce.v,
            xM: flight.bounce.point.x,
            yM: flight.bounce.point.y,
            ts: flight.bounce.ts,
            tSec: flight.bounce.tSec,
            sigmaAlongM: flight.bounce.sigmaAlongM,
            sigmaAcrossM: flight.bounce.sigmaAcrossM,
            confidence: flight.bounce.confidence,
            impactSpeedMps: flight.bounce.impactSpeedMps,
          }
        : null,
      net: flight.netCrossing
        ? {
            clearanceM: flight.netCrossing.clearanceM,
            heightM: flight.netCrossing.heightM,
            xM: flight.netCrossing.x,
            tSec: flight.netCrossing.tSec,
            willHitNet: flight.netCrossing.willHitNet,
            possibleLet: Math.abs(flight.netCrossing.clearanceM) <= 0.07,
          }
        : null,
      classification,
      speedMps: fit.speedMps,
      vxMps: fit.latest.vx,
      vyMps: fit.latest.vy,
      vzMps: fit.latest.vz,
      magnusAx: fit.magnusAx,
      magnusAz: fit.magnusAz,
      rmsErrM: fit.rmsErrM,
      samplesUsed: fit.samplesUsed,
      samplesRejected: fit.samplesRejected,
      quality,
      decisive,
      closeCall: classification?.closeCall ?? false,
    };
    this.lastPrediction = prediction;
    return prediction;
  }
}

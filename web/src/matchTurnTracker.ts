/**
 * Stateful Tennis Point, Turn, Rally & Serve Tracker.
 *
 * Thin adapter over PointEngine (pointEngine.ts), which owns the real
 * segmentation logic: dead-ball gating between points (passed/rolled/carried
 * balls never start a point or produce OUT calls), serve-pattern launch
 * detection, first/second serve + fault/let/double-fault handling, rally
 * shot counting, and point-end reasons (out, net, double bounce,
 * winner/no-return). This class preserves the legacy phase names and API
 * used by TennisCoach / TennisVideoStudio.
 */

import {
  DEFAULT_CONFIRM_DELAY_MS, PointEngine, type PointEvent, type PredictionSummary,
} from './pointEngine.ts';
import {
  LiveTrajectoryPredictor, type LivePrediction, type LivePredictorStats,
} from './liveTrajectory.ts';
import {
  RallyFeatureCollector, type MlOutcomePrediction, type MlRallyOutcome,
} from './rallyOutcomeModel.ts';
import {
  CourtWorldModel, type CourtWorldPrediction,
} from './courtWorldModel.ts';
import type { CourtAwarenessSnapshot } from './playerDepthTracker.ts';
import type { CourtQuadNorm } from './physics.ts';

export { DEFAULT_CONFIRM_DELAY_MS };
export type { LivePrediction, LivePredictorStats, PredictionSummary, MlOutcomePrediction, MlRallyOutcome, CourtWorldPrediction };

export type PointPhase = 'ready_to_serve' | 'serving' | 'in_rally' | 'point_over';
export type CourtHalf = 'near' | 'far';

export interface MatchTurnState {
  phase: PointPhase;
  serverSide: CourtHalf;
  serveNumber: 1 | 2;
  serveBox: 'deuce' | 'ad';
  rallyShots: number;
  ballHeadingTo: CourtHalf | null;
  lastBounceSide: CourtHalf | null;
  pointNumber: number;
  lastPointReason: string;
  lastPointWinnerSide: CourtHalf | null;
  statusLine: string;
  updatedAtMs: number;
  /** Freshest armed live trajectory prediction (bounce/net), if in play. */
  prediction: PredictionSummary | null;
}

export class MatchTurnTracker {
  private engine: PointEngine;
  private predictor = new LiveTrajectoryPredictor();
  private mlCollector = new RallyFeatureCollector();
  private worldModel = new CourtWorldModel();
  private lastAwareness: CourtAwarenessSnapshot | null = null;
  private lastMlOutcome: MlOutcomePrediction | null = null;
  private lastGamesCount = 0;
  /** Events from the most recent ingestion (for UI/audio hooks). */
  lastEvents: PointEvent[] = [];

  constructor(
    initialServer: CourtHalf = 'near',
    courtMode: 'singles' | 'doubles' = 'singles',
    opts?: { confirmDelayMs?: number }
  ) {
    this.engine = new PointEngine({
      serverSide: initialServer,
      courtMode,
      confirmDelayMs: opts?.confirmDelayMs ?? 0,
    });
    this.engine.setWorldEvaluator((targetTs) => this.worldModel.evaluateAt(targetTs));
  }

  getLastMlOutcome(): MlOutcomePrediction | null {
    return this.lastMlOutcome;
  }

  getLastWorldPrediction(): CourtWorldPrediction | null {
    return this.worldModel.getLastPrediction();
  }

  onCourtAwareness(awareness: CourtAwarenessSnapshot, nowMs = Date.now()): CourtWorldPrediction {
    this.lastAwareness = awareness;
    const pred = this.worldModel.updateAwareness(awareness, nowMs);
    this.engine.setWorldPrediction(pred);
    return pred;
  }

  private trackMlEvents(events: PointEvent[], nowMs: number): void {
    for (const e of events) {
      if (e.type === 'serve_started' || (e.type === 'rally_confirmed' && e.detail.includes('Rally '))) {
        this.mlCollector.reset(nowMs);
        this.lastMlOutcome = null;
      }
      this.mlCollector.onEngineEvent(e);
      if (e.type === 'point_end' && e.reason === 'rally_timeout') {
        const ml = this.mlCollector.predict(nowMs);
        this.lastMlOutcome = ml;
        if (ml && ml.confidence >= 0.42) {
          e.mlOutcome = ml.outcome;
          e.detail =
            ml.outcome === 'rally_out'
              ? 'OUT (ML)'
              : ml.outcome === 'rally_net'
                ? 'Into the net (ML)'
                : 'Winner (ML)';
        }
      }
    }
  }

  private mapState(): MatchTurnState {
    const s = this.engine.getState();
    const phase: PointPhase =
      s.phase === 'between_points' ? 'ready_to_serve'
      : s.phase === 'serve_flight' ? 'serving'
      : s.phase === 'rally' ? 'in_rally'
      : 'point_over';
    return { ...s, phase };
  }

  getState(): MatchTurnState {
    return this.mapState();
  }

  reset(serverSide: CourtHalf = 'near'): MatchTurnState {
    this.engine.reset(serverSide);
    this.predictor.reset();
    this.mlCollector.reset(0);
    this.worldModel.reset();
    this.lastAwareness = null;
    this.lastMlOutcome = null;
    this.lastGamesCount = 0;
    this.lastEvents = [];
    return this.mapState();
  }

  setServerSide(side: CourtHalf, nowMs = Date.now()): MatchTurnState {
    this.engine.setServerSide(side, nowMs);
    return this.mapState();
  }

  setCourtMode(mode: 'singles' | 'doubles'): void {
    this.engine.setCourtMode(mode);
  }

  onServeLaunch(side: CourtHalf, u: number, nowMs = Date.now()): MatchTurnState | null {
    const events = this.engine.onServeLaunch(side, u, nowMs);
    if (events.length > 0) {
      this.predictor.resetShot();
      this.trackMlEvents(events, nowMs);
      this.lastEvents = events;
      return this.mapState();
    }
    return null;
  }

  onRacketHit(u: number, v: number, nowMs = Date.now()): MatchTurnState | null {
    this.mlCollector.onRacketHit(nowMs);
    this.worldModel.recordRacketHit(nowMs);
    const events = this.engine.onRacketHit(u, v, nowMs);
    if (events.length > 0) {
      this.predictor.resetShot();
      this.trackMlEvents(events, nowMs);
      this.lastEvents = events;
      return this.mapState();
    }
    return null;
  }

  syncFromScore(totalPointsInGame: number, totalGamesCompleted: number, nowMs = Date.now()): MatchTurnState {
    let serverSide = this.engine.getState().serverSide;
    if (totalGamesCompleted > this.lastGamesCount) {
      serverSide = serverSide === 'near' ? 'far' : 'near';
      this.lastGamesCount = totalGamesCompleted;
    }
    this.engine.syncFromScore(totalPointsInGame, serverSide, nowMs);
    return this.mapState();
  }

  /** Predictor diagnostics for the perf/debug snapshot. */
  getPredictionStats(): LivePredictorStats & { bufferedSamples: number } {
    return { ...this.predictor.stats, bufferedSamples: this.predictor.bufferedSamples };
  }

  getLastPrediction(): LivePrediction | null {
    return this.predictor.lastPrediction;
  }

  /**
   * Ingest a tracked ball position in court uv. Speed is estimated from
   * uv motion inside the engine; pass zM (calibrated height in metres) and
   * calibrationLocked when known.
   *
   * Every sample is buffered by the live trajectory predictor; while a
   * point is in play it fits the 3D drag+Magnus trajectory at most every
   * 66 ms and arms the point engine with the predicted bounce / net
   * clearance / uncertainty (close-call deferral + missed-bounce recovery).
   * Between points nothing is fitted or armed, so passed-around dead balls
   * cannot produce prediction-driven calls.
   * Returns updated state if anything changed, else null.
   */
  onBallSample(
    u: number, v: number, nowMs = Date.now(),
    extra?: { zM?: number; speedMps?: number; calibrationLocked?: boolean; imgX?: number; imgY?: number; quad?: CourtQuadNorm; aspect?: number }
  ): MatchTurnState | null {
    if (this.lastAwareness) {
      const wp = this.worldModel.step({
        ts: nowMs,
        ballPresent: true,
        ballU: u,
        ballV: v,
        ballZM: extra?.zM,
        ballSpeedMps: extra?.speedMps,
        awareness: this.lastAwareness,
      });
      this.engine.setWorldPrediction(wp);
    }
    const before = this.engine.getState();
    const events = this.engine.onBall({
      u, v, ts: nowMs, zM: extra?.zM, speedMps: extra?.speedMps,
    });
    // A bounce counted inside onBall (missed-bounce recovery) ends the
    // shot: start the predictor buffer fresh with this post-bounce sample.
    if (events.some((e) =>
      e.type === 'point_end' || e.type === 'double_fault' || e.type === 'fault' ||
      e.type === 'let' || e.type === 'serve_in' || e.type === 'bounce_in')) {
      this.predictor.resetShot();
    }
    const mid = this.engine.getState();
    const prediction = this.predictor.onSample(
      { u, v, zM: extra?.zM, ts: nowMs, calibrationLocked: extra?.calibrationLocked, imgX: extra?.imgX, imgY: extra?.imgY, quad: extra?.quad, aspect: extra?.aspect },
      {
        inPlay: mid.phase === 'serve_flight' || mid.phase === 'rally',
        isServe: mid.phase === 'serve_flight',
        serverSide: mid.serverSide,
        serveBox: mid.serveBox,
        courtMode: this.engine.courtMode,
        expectedSide: mid.ballHeadingTo ?? undefined,
      }
    );
    if (prediction) {
      this.worldModel.recordPhysicsHint(
        nowMs,
        prediction.classification?.verdict === 'IN',
        Boolean(prediction.net && !prediction.net.willHitNet)
      );
      events.push(...this.engine.onPrediction(prediction));
    }
    this.trackMlEvents(events, nowMs);
    const curPhase = this.engine.getState().phase;
    if (curPhase === 'serve_flight' || curPhase === 'rally') {
      this.mlCollector.onBall(u, v, nowMs);
    }
    this.lastEvents = events;
    const after = this.engine.getState();
    const changed =
      before.phase !== after.phase ||
      before.rallyShots !== after.rallyShots ||
      before.ballHeadingTo !== after.ballHeadingTo ||
      before.serverSide !== after.serverSide ||
      events.length > 0;
    return changed ? this.mapState() : null;
  }

  /**
   * Ingest a bounce with court coordinates: the engine classifies it
   * against the correct service box / rally lines and applies serve
   * fault, let, out, double-bounce logic. Dead-ball bounces are ignored.
   */
  onClassifiedBounce(
    u: number, v: number, nowMs = Date.now(), uncertaintyM?: number
  ): { state: MatchTurnState; pointJustEnded: boolean; events: PointEvent[] } {
    const events = this.engine.onBounce(u, v, nowMs, uncertaintyM);
    const ev0 = events[0];
    if (ev0 && ev0.type !== 'dead_ball_ignored' && ev0.type !== 'duplicate_bounce_ignored') {
      const lbl =
        ev0.classification?.verdict === 'OUT'
          ? 'OUT'
          : ev0.classification?.verdict === 'FAULT'
            ? 'FAULT'
            : 'IN';
      this.mlCollector.onBounce(u, v, lbl, nowMs);
    }
    if (ev0?.classification?.verdict === 'IN') {
      this.worldModel.recordBounceIn(nowMs);
    }
    this.trackMlEvents(events, nowMs);
    // Shot is over at the bounce: never fit across it. Post-bounce samples
    // start a fresh buffer for the return.
    this.predictor.resetShot();
    this.lastEvents = events;
    return {
      state: this.mapState(),
      pointJustEnded: events.some((e) => e.type === 'point_end' || e.type === 'double_fault'),
      events,
    };
  }

  /** Legacy side-only bounce: synthesises a mid-court bounce on that half. */
  onGroundBounce(side: CourtHalf, nowMs = Date.now()): { state: MatchTurnState; pointJustEnded: boolean } {
    const v = side === 'near' ? 75 : 25;
    const { state, pointJustEnded } = this.onClassifiedBounce(50, v, nowMs);
    return { state, pointJustEnded };
  }

  onNetContact(crossedNet: boolean, nowMs = Date.now()): { state: MatchTurnState; pointJustEnded: boolean } {
    this.mlCollector.onNet(nowMs);
    const events = this.engine.onNetContact(nowMs, crossedNet);
    if (!crossedNet) this.predictor.resetShot();
    this.trackMlEvents(events, nowMs);
    this.lastEvents = events;
    return {
      state: this.mapState(),
      pointJustEnded: events.some((e) => e.type === 'point_end' || e.type === 'double_fault'),
    };
  }

  /**
   * Confirmatory call from Qwen4 / manual. Gated by dead-ball rules in
   * the engine: OUT between points no longer ends a non-existent point.
   */
  onVerifiedCall(
    label: 'IN' | 'OUT' | 'FAULT' | 'NET',
    side: CourtHalf | 'net' | 'unknown',
    nowMs = Date.now()
  ): { state: MatchTurnState; pointJustEnded: boolean } {
    const events = this.engine.onVerifiedCall(label, side, nowMs);
    this.predictor.resetShot();
    this.lastEvents = events;
    return {
      state: this.mapState(),
      pointJustEnded: events.some((e) => e.type === 'point_end' || e.type === 'double_fault'),
    };
  }

  onTick(nowMs = Date.now()): MatchTurnState | null {
    const before = this.engine.getState().phase;
    const events = this.engine.onTick(nowMs);
    this.trackMlEvents(events, nowMs);
    this.lastEvents = events;
    const after = this.engine.getState().phase;
    // Tick can end a point via missed-bounce recovery; surface that too.
    return before !== after || this.lastEvents.length > 0 ? this.mapState() : null;
  }
}

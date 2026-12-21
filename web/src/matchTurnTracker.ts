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

import { PointEngine, type PointEvent } from './pointEngine.ts';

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
}

export class MatchTurnTracker {
  private engine: PointEngine;
  private lastGamesCount = 0;
  /** Events from the most recent ingestion (for UI/audio hooks). */
  lastEvents: PointEvent[] = [];

  constructor(initialServer: CourtHalf = 'near', courtMode: 'singles' | 'doubles' = 'singles') {
    this.engine = new PointEngine({ serverSide: initialServer, courtMode });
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
    this.lastGamesCount = 0;
    this.lastEvents = [];
    return this.mapState();
  }

  setServerSide(side: CourtHalf, nowMs = Date.now()): MatchTurnState {
    this.engine.setServerSide(side, nowMs);
    return this.mapState();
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

  /**
   * Ingest a tracked ball position in court uv. Speed is estimated from
   * uv motion inside the engine; pass zM/speedMps when known (TrackNet
   * height estimate) for sharper serve-launch detection.
   * Returns updated state if anything changed, else null.
   */
  onBallSample(
    u: number, v: number, nowMs = Date.now(),
    extra?: { zM?: number; speedMps?: number }
  ): MatchTurnState | null {
    const before = this.engine.getState();
    this.lastEvents = this.engine.onBall({ u, v, ts: nowMs, zM: extra?.zM, speedMps: extra?.speedMps });
    const after = this.engine.getState();
    const changed =
      before.phase !== after.phase ||
      before.rallyShots !== after.rallyShots ||
      before.ballHeadingTo !== after.ballHeadingTo ||
      before.serverSide !== after.serverSide;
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
    const events = this.engine.onNetContact(nowMs, crossedNet);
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
    this.lastEvents = events;
    return {
      state: this.mapState(),
      pointJustEnded: events.some((e) => e.type === 'point_end' || e.type === 'double_fault'),
    };
  }

  onTick(nowMs = Date.now()): MatchTurnState | null {
    const before = this.engine.getState().phase;
    this.lastEvents = this.engine.onTick(nowMs);
    const after = this.engine.getState().phase;
    return before !== after ? this.mapState() : null;
  }
}

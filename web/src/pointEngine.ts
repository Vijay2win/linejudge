/**
 * Point / game segmentation engine.
 *
 * The hard problem in realtime line judging is not seeing a bounce — it is
 * knowing whether the ball is IN PLAY. Between points players pass balls
 * around, roll them, carry them, bounce them before serving. Those bounces
 * must never produce OUT calls, and a warm-up rally must not start a point.
 *
 * This engine is a hysteresis state machine driven by ball observations,
 * classified bounces, net events and a tick:
 *
 *   between_points ──serve launch──▶ serve_flight ──in box──▶ rally
 *        ▲                              │ fault (1st)            │
 *        │                              ▼                        │ out / net /
 *        │                        between_points (2nd serve)     │ double bounce /
 *        │                              │ fault (2nd)            │ no return
 *        └──────────── point_over ◀─────┴────────────────────────┘
 *
 * Dead-ball rules (the anti-false-OUT core):
 * - In between_points, bounces and OUT/FAULT verdicts are IGNORED.
 * - A point only starts on a serve-pattern launch: ball near a baseline,
 *   high (serve contact) or fast, travelling toward the net. Slow passes,
 *   hand-carried balls and rolling balls never start a point.
 * - Recovery: if the serve launch was missed (occlusion), two consecutive
 *   fast net crossings with an in-court bounce between them confirm a rally
 *   retroactively. One crossing alone (a passed ball) does not.
 * - After point_over, a cooldown ignores the dead ball being retrieved.
 *
 * Serve logic: first/second serve tracked explicitly; fault = net, wrong
 * box, wide/long; let = net cord touched AND ball lands in the correct box
 * (replay same serve); net cord + out = fault. Double fault ends the point.
 *
 * Scoring: optionally owns a TennisMatchScore and applies awardPoint /
 * recordServeFault, so points segment into games/sets with existing rules.
 * Physics (physics.ts) is the primary realtime caller; Qwen4 verdicts enter
 * through onVerifiedCall as confirmation and are gated by the same
 * dead-ball rules.
 *
 * Live trajectory predictions (liveTrajectory.ts, fitted from per-frame
 * metric samples during a point) enter through onPrediction. They never
 * call a point by themselves while the ball is still in flight — a player
 * may volley or the fit may be wrong. They are used three ways, all gated
 * by the same dead-ball rules:
 * - close-call deferral: a predicted/measured margin inside uncertainty
 *   flags the bounce event deferToReview (Qwen4/replay decides, no loud OUT);
 * - net warning: a solid predicted net hit is surfaced early, but the
 *   actual net contact / bounce still decides let vs fault vs point;
 * - missed-bounce recovery: if a DECISIVE prediction (margin far beyond
 *   its uncertainty, good fit) said the ball would bounce at T, the bounce
 *   detector stayed silent past T, and the ball is then seen rising low
 *   near the predicted spot (or vanishes right at T), the predicted bounce
 *   is fed through the normal onBounce path. Close calls never recover.
 */

import { classifyCourtBounce, uvToCourtM, type BounceClassification } from './physics.ts';
import type { CourtWorldPrediction } from './courtWorldModel.ts';
import {
  awardPoint, recordServeFault,
  type PlayerSide, type TennisMatchScore,
} from './tennisScore.ts';

export type PointPhase =
  | 'between_points'
  | 'serve_flight'
  | 'rally'
  | 'point_over';

export type CourtHalf = 'near' | 'far';
export type PointEndReason =
  | 'out' | 'net' | 'double_bounce' | 'winner_no_return'
  | 'double_fault' | 'own_side' | 'rally_timeout';

export interface PointEvent {
  type:
    | 'serve_started' | 'serve_in' | 'fault' | 'let' | 'double_fault'
    | 'bounce_in' | 'bounce_out' | 'net' | 'point_end' | 'rally_confirmed'
    | 'dead_ball_ignored' | 'predicted_bounce' | 'predicted_net'
    | 'duplicate_bounce_ignored';
  ts: number;
  detail: string;
  winnerSide?: CourtHalf | null;
  reason?: PointEndReason;
  classification?: BounceClassification;
  /** Margin inside measurement uncertainty: defer to Qwen4/replay. */
  deferToReview?: boolean;
  prediction?: PredictionSummary;
  /** Optional ML outcome classification refining uncertain in-rally endings (rally_timeout). */
  mlOutcome?: 'rally_out' | 'rally_net' | 'winner';
}

/** Structural input from LiveTrajectoryPredictor (liveTrajectory.ts). */
export interface EnginePredictionInput {
  ts: number;
  bounce: {
    u: number; v: number; ts: number;
    sigmaAlongM: number; confidence: number;
  } | null;
  net: {
    clearanceM: number; willHitNet: boolean; possibleLet: boolean;
  } | null;
  classification: BounceClassification | null;
  quality: 'good' | 'usable' | 'poor';
  decisive: boolean;
  closeCall: boolean;
  speedMps: number;
  vxMps?: number;
  vyMps?: number;
}

export interface PredictionSummary {
  verdict: string | null;
  marginM: number | null;
  closeCall: boolean;
  decisive: boolean;
  quality: 'good' | 'usable' | 'poor';
  bounceU: number | null;
  bounceV: number | null;
  bounceTs: number | null;
  netClearanceM: number | null;
  willHitNet: boolean;
  possibleLet: boolean;
  confidence: number | null;
  speedMps: number;
}

export interface BallObservation {
  u: number; // court uv 0..100
  v: number;
  zM?: number; // height above court, metres, if known
  speedMps?: number; // if caller knows; else estimated from uv motion
  ts: number;
}

export interface PointEngineState {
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
  /** Freshest armed live trajectory prediction, if a point is in play. */
  prediction: PredictionSummary | null;
  /** Compact court-awareness world model output when player/pose data is active. */
  courtAwareness?: {
    state: 'dead' | 'pre_serve' | 'in_play';
    pDead: number;
    pPreServe: number;
    pInPlay: number;
    preServeBounceActive: boolean;
    overheadServeSide: 'near' | 'far' | null;
  } | null;
}

export const DEFAULT_CONFIRM_DELAY_MS = 1200;

const SERVE_MIN_SPEED_MPS = 10.5; // tuned for 10fps club streams; still >> slow passes (<=9 m/s)
const PASS_MAX_SPEED_MPS = 9;
const RALLY_MIN_SPEED_MPS = 11.5;
const POINT_OVER_COOLDOWN_MS = 1600;
/** Wait this long past the predicted bounce before recovery, so a real
 *  bounce detection (1-2 frames) always wins over the prediction. */
const PREDICTION_RECOVERY_MIN_DELAY_MS = 100;
const PREDICTION_RECOVERY_MAX_DELAY_MS = 900;
/** Ball-lost recovery: silence this long after the predicted bounce. */
const PREDICTION_LOST_RECOVERY_MS = 500;
const NO_RETURN_MS = 2400;
const SERVE_FLIGHT_MAX_MS = 2400;
const RALLY_TIMEOUT_MS = 4200;

export class PointEngine {
  private phase: PointPhase = 'between_points';
  private serverSide: CourtHalf;
  private serveNumber: 1 | 2 = 1;
  private serveBox: 'deuce' | 'ad' = 'deuce';
  private rallyShots = 0;
  private ballHeadingTo: CourtHalf | null = null;
  private lastHitterSide: CourtHalf | null = null;
  private lastBounceSide: CourtHalf | null = null;
  private lastBounceUv: { u: number; v: number } | null = null;
  private bounceCountThisShot = 0;
  private lastBounceAtMs = 0;
  private pointNumber = 1;
  private lastPointReason = '';
  private lastPointWinnerSide: CourtHalf | null = null;
  private pointEndedAtMs = 0;
  private netTouchedThisServe = false;
  private lastObs: BallObservation | null = null;
  private lastSideConfirmed: CourtHalf | null = null;
  private lastBallAtMs = 0;
  private serveStartedAtMs = 0;
  private serveApproachedNet = false;
  private candidateCrossings = 0;
  private candidateBounceIn = false;
  private candidateLastInBounce: { side: CourtHalf; ts: number } | null = null;
  private candidateSinceMs = 0;
  private lastFaultAtMs = 0;
  private lastMarginalOutAtMs = 0;
  private lastFaultServeNum: 1 | 2 = 1;
  private armedPrediction: EnginePredictionInput | null = null;
  private lastPredictionKey = '';
  private netWarnedThisShot = false;
  private recoveredBounce: { ts: number; u: number; v: number } | null = null;
  private lastWorldPred: CourtWorldPrediction | null = null;
  private worldEvaluator: ((targetTs: number) => CourtWorldPrediction | null) | null = null;
  private confirmDelayMs: number;
  private pendingEnd: {
    reason: PointEndReason;
    winnerSide: CourtHalf | null;
    ts: number;
    confirmAtMs: number;
    detail: string;
    cls?: BounceClassification;
    eventSide: CourtHalf | null;
    deferToReview?: boolean;
    predSummary?: PredictionSummary;
    racketVetoArmed?: boolean;
  } | null = null;
  private pendingFault: {
    ts: number;
    confirmAtMs: number;
    detail: string;
    cls?: BounceClassification;
    serverSide: CourtHalf;
    fromNet: boolean;
    predSummary?: PredictionSummary;
    deferToReview?: boolean;
    racketVetoArmed?: boolean;
  } | null = null;
  private deadWorldSinceMs = 0;
  private lastRacketHitAtMs = 0;
  private lastNetCrossAtMs = 0;
  private updatedAtMs = Date.now();
  courtMode: 'singles' | 'doubles';
  score: TennisMatchScore | null;

  constructor(opts: {
    serverSide?: CourtHalf;
    courtMode?: 'singles' | 'doubles';
    score?: TennisMatchScore | null;
    confirmDelayMs?: number;
  } = {}) {
    this.serverSide = opts.serverSide ?? 'near';
    this.courtMode = opts.courtMode ?? 'singles';
    this.score = opts.score ?? null;
    this.confirmDelayMs = Math.max(0, opts.confirmDelayMs ?? 0);
  }

  setCourtMode(mode: 'singles' | 'doubles'): void {
    this.courtMode = mode;
  }

  setWorldPrediction(pred: CourtWorldPrediction | null): void {
    this.lastWorldPred = pred;
  }

  setWorldEvaluator(fn: ((targetTs: number) => CourtWorldPrediction | null) | null): void {
    this.worldEvaluator = fn;
  }

  hasPendingCall(): boolean {
    return this.pendingEnd !== null || this.pendingFault !== null;
  }

  /**
   * Commits any deferred pendingEnd / pendingFault whose confirm window has elapsed.
   * Preserves original event timestamp (`p.ts`) so timeline pins land on the true contact/bounce.
   */
  private flushPending(nowMs: number): PointEvent[] {
    if (this.pendingEnd && nowMs >= this.pendingEnd.confirmAtMs) {
      const p = this.pendingEnd;
      this.pendingEnd = null;
      const ev = this.endPoint(p.reason, p.winnerSide, p.ts, p.detail, p.cls);
      this.pointEndedAtMs = nowMs;
      if (p.deferToReview) ev.deferToReview = true;
      if (p.predSummary) ev.prediction = p.predSummary;
      this.updatedAtMs = nowMs;
      return [ev];
    }
    if (this.pendingFault && nowMs >= this.pendingFault.confirmAtMs) {
      const p = this.pendingFault;
      this.pendingFault = null;
      const wp = this.worldEvaluator?.(this.serveStartedAtMs) ?? null;
      if (
        wp?.hasLookahead &&
        !this.serveApproachedNet &&
        (wp.preServeBounceActive || (wp.probs.dead >= 0.68 && wp.probs.in_play < 0.25))
      ) {
        this.phase = 'between_points';
        this.rallyShots = 0;
        this.ballHeadingTo = null;
        this.bounceCountThisShot = 0;
        this.lastBounceSide = null;
        this.lastBounceUv = null;
        this.netTouchedThisServe = false;
        this.clearPrediction();
        this.updatedAtMs = nowMs;
        return [];
      }
      const ev = this.registerFault(p.ts, p.detail, p.cls);
      if (ev.type === 'double_fault') {
        this.pointEndedAtMs = nowMs;
      }
      if (p.deferToReview) ev.deferToReview = true;
      if (p.predSummary) ev.prediction = p.predSummary;
      this.updatedAtMs = nowMs;
      return [ev];
    }
    return [];
  }

  getState(): PointEngineState {
    const srv = this.serverSide === 'near' ? 'Near' : 'Far';
    const box = this.serveBox === 'deuce' ? 'Deuce' : 'Ad';
    let statusLine: string;
    if (this.phase === 'serve_flight') {
      statusLine = `Serving: ${srv} (${this.serveNumber === 1 ? '1st' : '2nd'} • ${box})`;
    } else if (this.phase === 'rally') {
      const dir = this.ballHeadingTo ? ` • → ${this.ballHeadingTo === 'near' ? 'Near' : 'Far'}` : '';
      statusLine = `Rally: ${this.rallyShots} shot${this.rallyShots === 1 ? '' : 's'}${dir}`;
    } else if (this.phase === 'point_over') {
      const win = this.lastPointWinnerSide
        ? ` • Pt ${this.lastPointWinnerSide === 'near' ? 'Near' : 'Far'}` : '';
      statusLine = `Point Over${this.lastPointReason ? ` (${this.lastPointReason})` : ''}${win}`;
    } else {
      statusLine = `Ready: ${srv} ${this.serveNumber === 1 ? '1st' : '2nd'} Serve (${box})`;
    }
    const prediction = this.predictionSummary();
    if (prediction && (this.phase === 'serve_flight' || this.phase === 'rally')) {
      if (prediction.willHitNet && prediction.netClearanceM !== null) {
        statusLine += ` • pred NET ${prediction.netClearanceM.toFixed(2)} m`;
      } else if (prediction.verdict) {
        statusLine += ` • pred ${prediction.verdict}${prediction.closeCall ? ' (close)' : ''}`;
      }
    }
    return {
      phase: this.phase,
      serverSide: this.serverSide,
      serveNumber: this.serveNumber,
      serveBox: this.serveBox,
      rallyShots: this.rallyShots,
      ballHeadingTo: this.ballHeadingTo,
      lastBounceSide: this.lastBounceSide,
      pointNumber: this.pointNumber,
      lastPointReason: this.lastPointReason,
      lastPointWinnerSide: this.lastPointWinnerSide,
      statusLine,
      updatedAtMs: this.updatedAtMs,
      prediction,
      courtAwareness: this.lastWorldPred
        ? {
            state: this.lastWorldPred.state,
            pDead: this.lastWorldPred.probs.dead,
            pPreServe: this.lastWorldPred.probs.pre_serve,
            pInPlay: this.lastWorldPred.probs.in_play,
            preServeBounceActive: this.lastWorldPred.preServeBounceActive,
            overheadServeSide: this.lastWorldPred.overheadServeSide,
          }
        : null,
    };
  }

  private predictionSummary(): PredictionSummary | null {
    const p = this.armedPrediction;
    if (!p) return null;
    return {
      verdict: p.classification?.verdict ?? null,
      marginM: p.classification?.marginM ?? null,
      closeCall: p.closeCall,
      decisive: p.decisive,
      quality: p.quality,
      bounceU: p.bounce?.u ?? null,
      bounceV: p.bounce?.v ?? null,
      bounceTs: p.bounce?.ts ?? null,
      netClearanceM: p.net?.clearanceM ?? null,
      willHitNet: p.net?.willHitNet ?? false,
      possibleLet: p.net?.possibleLet ?? false,
      confidence: p.bounce?.confidence ?? null,
      speedMps: p.speedMps,
    };
  }

  private clearPrediction(): void {
    this.armedPrediction = null;
    this.lastPredictionKey = '';
    this.netWarnedThisShot = false;
  }

  /**
   * Arm a live trajectory prediction for the current shot. Dead-ball gated:
   * predictions between points / after a point, and poor-quality fits, are
   * ignored. Emits predicted_bounce / predicted_net only when the verdict
   * (or its close/decisive character) changes, so callers can re-render on
   * events without a 15 Hz state churn.
   */
  onPrediction(pred: EnginePredictionInput): PointEvent[] {
    if (this.phase !== 'serve_flight' && this.phase !== 'rally') return [];
    if (pred.quality === 'poor') return [];
    // A solid net hit has no bounce/classification; it still arms (and
    // warns) — the ball is not going to bounce on the other side.
    if (!pred.bounce && !pred.net?.willHitNet) return [];
    this.armedPrediction = pred;
    const events: PointEvent[] = [];
    const summary = this.predictionSummary() ?? undefined;
    if (
      pred.net?.willHitNet && pred.net.clearanceM < -0.08 && !this.netWarnedThisShot
    ) {
      this.netWarnedThisShot = true;
      events.push({
        type: 'predicted_net', ts: pred.ts,
        detail: `Predicted into net (clearance ${pred.net.clearanceM.toFixed(2)} m)`,
        prediction: summary,
      });
    }
    const key = pred.classification
      ? `${pred.classification.verdict}|${pred.closeCall}|${pred.decisive}`
      : 'net';
    if (pred.classification && pred.bounce && key !== this.lastPredictionKey) {
      this.lastPredictionKey = key;
      const inMs = Math.max(0, Math.round(pred.bounce.ts - pred.ts));
      events.push({
        type: 'predicted_bounce', ts: pred.ts,
        detail:
          `Predicted ${pred.classification.verdict} ` +
          `${pred.classification.marginM >= 0 ? '+' : ''}${pred.classification.marginM.toFixed(2)} m ` +
          `(${pred.classification.line}) in ${inMs} ms, ` +
          `sigma ${pred.bounce.sigmaAlongM.toFixed(2)} m` +
          (pred.closeCall ? ' — close call, defer to Qwen4/replay' : ''),
        classification: pred.classification,
        deferToReview: pred.closeCall,
        prediction: summary,
      });
    }
    if (events.length) this.updatedAtMs = pred.ts;
    return events;
  }

  /** Feed an armed decisive prediction through the normal bounce path. */
  private recoverPredictedBounce(nowMs: number, how: string): PointEvent[] {
    const pred = this.armedPrediction;
    if (!pred?.bounce) return [];
    const { u, v, ts, sigmaAlongM } = pred.bounce;
    const summary = this.predictionSummary() ?? undefined;
    this.recoveredBounce = { ts, u, v };
    this.clearPrediction();
    const events = this.onBounce(u, v, Math.round(ts), sigmaAlongM);
    for (const e of events) {
      e.detail += ` (missed-bounce recovery: ${how}, decisive trajectory prediction)`;
      if (!e.prediction && summary) e.prediction = summary;
    }
    this.updatedAtMs = nowMs;
    return events;
  }

  reset(serverSide: CourtHalf = 'near'): void {
    this.phase = 'between_points';
    this.serverSide = serverSide;
    this.serveNumber = 1;
    this.serveBox = 'deuce';
    this.rallyShots = 0;
    this.ballHeadingTo = null;
    this.lastHitterSide = null;
    this.lastBounceSide = null;
    this.lastBounceUv = null;
    this.bounceCountThisShot = 0;
    this.pointNumber = 1;
    this.lastPointReason = '';
    this.lastPointWinnerSide = null;
    this.netTouchedThisServe = false;
    this.lastObs = null;
    this.lastSideConfirmed = null;
    this.serveStartedAtMs = 0;
    this.serveApproachedNet = false;
    this.candidateCrossings = 0;
    this.candidateBounceIn = false;
    this.candidateLastInBounce = null;
    this.lastFaultAtMs = 0;
    this.lastMarginalOutAtMs = 0;
    this.lastFaultServeNum = 1;
    this.clearPrediction();
    this.recoveredBounce = null;
    this.lastWorldPred = null;
    this.pendingEnd = null;
    this.pendingFault = null;
    this.deadWorldSinceMs = 0;
    this.lastRacketHitAtMs = 0;
    this.lastNetCrossAtMs = 0;
    this.updatedAtMs = Date.now();
  }

  setServerSide(side: CourtHalf, nowMs = Date.now()): void {
    this.serverSide = side;
    this.serveNumber = 1;
    this.updatedAtMs = nowMs;
  }

  /**
   * Explicit overhead serve trigger from visual toss + strike detection.
   * Starts serve_flight immediately when between points or right after cooldown.
   */
  onServeLaunch(side: CourtHalf, u: number, ts: number): PointEvent[] {
    const outEvents: PointEvent[] = [];
    if (this.pendingEnd && ts - this.pendingEnd.ts >= 400) {
      const p = this.pendingEnd;
      this.pendingEnd = null;
      const ev = this.endPoint(p.reason, p.winnerSide, p.ts, p.detail, p.cls);
      this.pointEndedAtMs = ts;
      if (p.deferToReview) ev.deferToReview = true;
      if (p.predSummary) ev.prediction = p.predSummary;
      outEvents.push(ev);
    } else {
      outEvents.push(...this.flushPending(ts));
    }
    const wp = this.lastWorldPred && ts - this.lastWorldPred.ts <= 1800 ? this.lastWorldPred : null;
    if (
      wp &&
      (wp.preServeBounceActive ||
        wp.probs.dead >= 0.85 ||
        (wp.probs.dead >= 0.62 && wp.probs.in_play < 0.34 && wp.overheadServeSide !== side))
    ) {
      return outEvents;
    }
    const staleServe =
      this.phase === 'serve_flight' &&
      ts - this.serveStartedAtMs >= 1600 &&
      this.lastBounceAtMs < this.serveStartedAtMs;
    const staleRally =
      this.phase === 'rally' &&
      this.lastBounceAtMs > 0 &&
      ts - this.lastBounceAtMs >= 2200;
    if (this.phase !== 'between_points' && this.phase !== 'point_over' && !staleServe && !staleRally) {
      return outEvents;
    }
    if (staleRally) {
      outEvents.push(this.endPoint('rally_timeout', null, ts - 1, 'Rally ended (new overhead serve)'));
    }
    this.serverSide = side;
    if (!this.score && Math.abs(u - 50) >= 8) {
      this.serveBox = side === 'near' ? (u >= 50 ? 'deuce' : 'ad') : u < 50 ? 'deuce' : 'ad';
    }
    this.phase = 'serve_flight';
    this.rallyShots = 1;
    this.lastHitterSide = side;
    this.ballHeadingTo = side === 'near' ? 'far' : 'near';
    this.bounceCountThisShot = 0;
    this.lastBounceSide = null;
    this.lastBounceUv = null;
    this.netTouchedThisServe = false;
    this.lastSideConfirmed = side;
    this.candidateCrossings = 0;
    this.candidateBounceIn = false;
    this.candidateLastInBounce = null;
    this.serveStartedAtMs = ts;
    this.serveApproachedNet = false;
    this.lastBallAtMs = ts;
    this.clearPrediction();
    this.updatedAtMs = ts;
    outEvents.push({
      type: 'serve_started',
      ts,
      detail: `${side === 'near' ? 'Near' : 'Far'} ${this.serveNumber === 1 ? '1st' : '2nd'} serve (${this.serveBox}) — overhead strike`,
    });
    return outEvents;
  }

  /** Sync serve box / server alternation from an external scoreboard. */
  syncFromScore(totalPointsInGame: number, serverSide?: CourtHalf, nowMs = Date.now()): void {
    this.serveBox = totalPointsInGame % 2 === 0 ? 'deuce' : 'ad';
    if (serverSide) this.serverSide = serverSide;
    this.updatedAtMs = nowMs;
  }

  private estimateSpeed(obs: BallObservation): number {
    if (typeof obs.speedMps === 'number') return obs.speedMps;
    if (!this.lastObs) return 0;
    const dt = (obs.ts - this.lastObs.ts) / 1000;
    if (dt <= 0.005 || dt > 0.65) return 0;
    const a = uvToCourtM(this.lastObs.u, this.lastObs.v);
    const b = uvToCourtM(obs.u, obs.v);
    const dz = (obs.zM ?? 0) - (this.lastObs.zM ?? 0);
    return Math.sqrt((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + dz * dz) / dt;
  }

  /**
   * Feed a tracked ball position. Returns events (usually empty).
   * Dead-ball motion between points produces no events and no phase change.
   */
  onBall(obs: BallObservation): PointEvent[] {
    const events: PointEvent[] = this.flushPending(obs.ts);
    const speed = this.estimateSpeed(obs);
    const { x: obsXM, y } = uvToCourtM(obs.u, obs.v);
    const prevY = this.lastObs ? uvToCourtM(this.lastObs.u, this.lastObs.v).y : y;
    const vySign = Math.sign(y - prevY); // + toward near, - toward far
    const side: CourtHalf = y >= 0 ? 'near' : 'far';
    const prevObs = this.lastObs;
    this.lastBallAtMs = obs.ts;

    // Continuation veto checks while a call awaits lookahead confirmation
    if (this.pendingEnd && obs.ts < this.pendingEnd.confirmAtMs) {
      const p = this.pendingEnd;
      const clearSide: CourtHalf | null = y <= -1.9 ? 'far' : y >= 1.9 ? 'near' : null;
      const crossedAway =
        Boolean(p.eventSide) &&
        clearSide !== null &&
        clearSide !== p.eventSide &&
        obs.ts >= p.ts + 150 &&
        speed >= SERVE_MIN_SPEED_MPS;
      const racketCont =
        Boolean(p.racketVetoArmed) &&
        Boolean(p.eventSide) &&
        speed >= SERVE_MIN_SPEED_MPS &&
        ((p.eventSide === 'near' && vySign < 0) || (p.eventSide === 'far' && vySign > 0));
      if (crossedAway || racketCont) {
        this.pendingEnd = null;
        this.deadWorldSinceMs = 0;
        const targetSide: CourtHalf = clearSide ?? (p.eventSide === 'near' ? 'far' : 'near');
        this.phase = 'rally';
        this.bounceCountThisShot = 0;
        this.ballHeadingTo = targetSide;
        this.lastHitterSide = p.eventSide;
        this.lastSideConfirmed = clearSide ?? p.eventSide;
        if (crossedAway) {
          this.rallyShots += 1;
          this.lastNetCrossAtMs = obs.ts;
        }
        this.updatedAtMs = obs.ts;
      }
      this.lastObs = obs;
      return events;
    }
    if (this.pendingFault && obs.ts < this.pendingFault.confirmAtMs) {
      const p = this.pendingFault;
      const serveCrossedTowardReceiver =
        this.serveApproachedNet && (!p.cls || p.cls.side !== p.serverSide);
      const clearSide: CourtHalf | null = y <= -1.9 ? 'far' : y >= 1.9 ? 'near' : null;
      const crossedBack =
        serveCrossedTowardReceiver &&
        clearSide === p.serverSide &&
        obs.ts >= p.ts + 150 &&
        speed >= SERVE_MIN_SPEED_MPS;
      const receiverSide: CourtHalf = p.serverSide === 'near' ? 'far' : 'near';
      const racketCont =
        serveCrossedTowardReceiver &&
        Boolean(p.racketVetoArmed) &&
        speed >= SERVE_MIN_SPEED_MPS &&
        ((receiverSide === 'near' && vySign < 0) || (receiverSide === 'far' && vySign > 0));
      if (crossedBack || racketCont) {
        this.pendingFault = null;
        this.phase = 'rally';
        this.rallyShots = Math.max(2, this.rallyShots + 1);
        this.lastHitterSide = receiverSide;
        this.ballHeadingTo = p.serverSide;
        this.bounceCountThisShot = 0;
        this.netTouchedThisServe = false;
        this.lastSideConfirmed = clearSide ?? receiverSide;
        if (crossedBack) this.lastNetCrossAtMs = obs.ts;
        this.clearPrediction();
        this.updatedAtMs = obs.ts;
        events.push({
          type: 'serve_in',
          ts: obs.ts,
          detail: 'Serve returned — rally underway!',
        });
      }
      this.lastObs = obs;
      return events;
    }

    // Missed-bounce recovery: a decisive prediction said the ball would
    // bounce at bounce.ts, the bounce detector stayed silent, and the ball
    // is now rising low near the predicted spot. Close calls never reach
    // here (decisive is false for them) and dead balls have no armed
    // prediction, so this cannot manufacture an OUT between points.
    if (
      (this.phase === 'serve_flight' || this.phase === 'rally') &&
      this.armedPrediction?.decisive &&
      this.armedPrediction.bounce
    ) {
      const b = this.armedPrediction.bounce;
      const sinceBounceMs = obs.ts - b.ts;
      if (sinceBounceMs > PREDICTION_RECOVERY_MAX_DELAY_MS) {
        this.clearPrediction(); // stale: shot moved on without bouncing there
      } else if (sinceBounceMs >= PREDICTION_RECOVERY_MIN_DELAY_MS) {
        const bp = uvToCourtM(b.u, b.v);
        // Along-track gate: a fast serve is ~2 m past its bounce 100 ms
        // later, so proximity alone is the wrong test. The ball must be
        // beyond the predicted bounce along its flight direction (within
        // the distance it could have travelled since), close laterally.
        const vx = this.armedPrediction.vxMps ?? 0;
        const vy = this.armedPrediction.vyMps ?? 0;
        const vHoriz = Math.hypot(vx, vy);
        const dx = obsXM - bp.x;
        const dy = y - bp.y;
        let nearPredicted: boolean;
        if (vHoriz > 3) {
          const along = (dx * vx + dy * vy) / vHoriz;
          const lateral = Math.abs(dx * vy - dy * vx) / vHoriz;
          const maxAlong = 0.8 + 0.95 * vHoriz * (sinceBounceMs / 1000);
          nearPredicted = along >= -0.3 && along <= maxAlong && lateral <= 1.2;
        } else {
          nearPredicted = Math.hypot(dx, dy) <= 2.0;
        }
        const risingLow =
          typeof obs.zM === 'number' &&
          typeof prevObs?.zM === 'number' &&
          obs.zM > prevObs.zM + 0.04 &&
          obs.zM <= 1.1;
        if (nearPredicted && risingLow) {
          this.lastObs = obs;
          return this.recoverPredictedBounce(obs.ts, 'ball rising after predicted bounce');
        }
      }
    }

    if (this.phase === 'point_over' && obs.ts - this.pointEndedAtMs >= POINT_OVER_COOLDOWN_MS) {
      this.phase = 'between_points';
    }

    if (this.phase === 'between_points') {
      // Court-awareness world model gate (only active when player/pose data is supplied):
      // suppresses false starts during pre-serve baseline dribbles or clearly dead between-point walks.
      const wp = this.lastWorldPred && obs.ts - this.lastWorldPred.ts <= 1800 ? this.lastWorldPred : null;
      const worldBlocksStart =
        Boolean(wp) &&
        (wp!.preServeBounceActive ||
          wp!.probs.dead >= 0.85 ||
          (wp!.probs.dead >= 0.58 && wp!.probs.in_play < 0.38) ||
          (wp!.probs.dead + wp!.probs.pre_serve >= 0.74 && wp!.probs.in_play < 0.26));

      // Serve launch pattern: near a baseline, moving toward the net,
      // fast and/or from serve-contact height. Passes are slow and low.
      const nearBaseline = Math.abs(y) > 8.0;
      const towardNet = (y > 0 && vySign < 0) || (y < 0 && vySign > 0);
      const hasHeight = typeof obs.zM === 'number';
      const highContact = hasHeight && obs.zM! >= 1.75;
      const lowFallingParallax = hasHeight && obs.zM! < 1.45;
      const serveLaunchOk =
        nearBaseline &&
        towardNet &&
        speed >= SERVE_MIN_SPEED_MPS &&
        !lowFallingParallax &&
        !worldBlocksStart &&
        (highContact || (!hasHeight && speed >= 13.5) || speed >= 18);
      if (serveLaunchOk) {
        this.serverSide = side;
        // When no live scoreboard dictates deuce/ad, infer the serve box from the server's side of the court!
        if (!this.score) {
          const launchU =
            Math.abs(obs.u - 50) >= 8
              ? obs.u
              : prevObs && Math.abs(prevObs.u - 50) >= 8
                ? prevObs.u
                : null;
          if (launchU !== null) {
            this.serveBox =
              side === 'near' ? (launchU >= 50 ? 'deuce' : 'ad') : launchU < 50 ? 'deuce' : 'ad';
          }
        }
        this.phase = 'serve_flight';
        this.rallyShots = 1;
        this.lastHitterSide = side;
        this.ballHeadingTo = side === 'near' ? 'far' : 'near';
        this.bounceCountThisShot = 0;
        this.lastBounceSide = null;
        this.netTouchedThisServe = false;
        this.lastSideConfirmed = side;
        this.candidateCrossings = 0;
        this.candidateBounceIn = false;
        this.candidateLastInBounce = null;
        this.serveStartedAtMs = obs.ts;
        this.serveApproachedNet = false;
        this.clearPrediction();
        events.push({
          type: 'serve_started', ts: obs.ts,
          detail: `${side} ${this.serveNumber === 1 ? '1st' : '2nd'} serve (${this.serveBox}) at ${speed.toFixed(0)} m/s`,
        });
      } else if (speed >= RALLY_MIN_SPEED_MPS && !worldBlocksStart) {
        // Possible missed serve: count fast net crossings as candidates.
        // A single crossing is just a passed/thrown ball; confirm only on
        // the second crossing with an in-court bounce in between.
        const crossed = Math.sign(y) !== Math.sign(prevY) && Math.abs(prevY) > 0.5;
        if (crossed) {
          if (obs.ts - this.candidateSinceMs > 3500) {
            this.candidateCrossings = 0;
            this.candidateBounceIn = false;
            this.candidateSinceMs = obs.ts;
          }
          this.candidateCrossings += 1;
          if (this.candidateCrossings >= 1 && this.candidateBounceIn) {
            this.phase = 'rally';
            this.rallyShots = 3;
            this.lastHitterSide = side === 'near' ? 'far' : 'near';
            this.ballHeadingTo = side;
            this.bounceCountThisShot = 0;
            this.candidateCrossings = 0;
            this.clearPrediction();
            events.push({
              type: 'rally_confirmed', ts: obs.ts,
              detail: 'Rally confirmed by two fast crossings + in bounce (serve launch missed)',
            });
          }
        }
      }
      // Slow / low / rolling / carried: dead ball. Explicitly nothing.
    } else if (this.phase === 'serve_flight' || this.phase === 'rally') {
      if (this.phase === 'serve_flight' && Math.abs(y) < 5.5) {
        this.serveApproachedNet = true;
      }
      const clearSide: CourtHalf | null = y <= -1.9 ? 'far' : y >= 1.9 ? 'near' : null;
      if (clearSide && this.lastSideConfirmed && clearSide !== this.lastSideConfirmed) {
        // Clean net crossing: the receiver's turn. A new shot begins only
        // if the ball was actually struck back, which the next bounce /
        // crossing sequence confirms; crossing alone after a bounce means
        // the return was hit.
        this.lastSideConfirmed = clearSide;
        this.lastNetCrossAtMs = obs.ts;
        if (this.phase === 'rally' && this.bounceCountThisShot >= 1) {
          this.rallyShots += 1;
          this.lastHitterSide = clearSide === 'near' ? 'far' : 'near';
          this.bounceCountThisShot = 0;
        }
        this.ballHeadingTo = clearSide;
      } else if (clearSide && !this.lastSideConfirmed) {
        this.lastSideConfirmed = clearSide;
      }
    }

    this.lastObs = obs;
    if (events.length) this.updatedAtMs = obs.ts;
    return events;
  }

  /**
   * Feed a detected bounce at court uv. Classification is computed here
   * (serve box / rally lines) unless the caller supplies one.
   * Bounces between points are dead balls and are ignored by design.
   */
  onBounce(u: number, v: number, ts: number, uncertaintyM?: number): PointEvent[] {
    const settled = this.flushPending(ts);
    // Continuation veto for pendingEnd / pendingFault before normal bounce handling
    if (this.pendingEnd && ts < this.pendingEnd.confirmAtMs) {
      const p = this.pendingEnd;
      const clsCheck = classifyCourtBounce(u, v, { courtMode: this.courtMode });
      const oppIn =
        clsCheck.verdict === 'IN' &&
        p.eventSide !== null &&
        clsCheck.side !== p.eventSide &&
        ts >= p.ts + 150;
      const netIn =
        clsCheck.verdict === 'IN' &&
        p.reason === 'net' &&
        ts >= p.ts + 250;
      if (oppIn || netIn) {
        this.pendingEnd = null;
        this.deadWorldSinceMs = 0;
        this.phase = 'rally';
        this.bounceCountThisShot = 1;
        this.lastBounceSide = clsCheck.side;
        this.lastBounceUv = { u, v };
        this.lastBounceAtMs = ts;
        this.ballHeadingTo = clsCheck.side;
        this.lastHitterSide = clsCheck.side === 'near' ? 'far' : 'near';
        this.lastSideConfirmed = clsCheck.side;
        this.updatedAtMs = ts;
        return [...settled, {
          type: 'bounce_in',
          ts,
          detail: `IN (${clsCheck.side}), margin ${clsCheck.marginM.toFixed(2)} m (call vetoed)`,
          classification: clsCheck,
        }];
      }
      return [...settled, {
        type: 'duplicate_bounce_ignored',
        ts,
        detail: 'Bounce arrived while point end awaits confirmation',
      }];
    }
    if (this.pendingFault && ts < this.pendingFault.confirmAtMs) {
      const p = this.pendingFault;
      const serveCrossedTowardReceiver =
        this.serveApproachedNet && (!p.cls || p.cls.side !== p.serverSide);
      const clsCheck = classifyCourtBounce(u, v, { courtMode: this.courtMode });
      if (
        serveCrossedTowardReceiver &&
        clsCheck.verdict === 'IN' &&
        clsCheck.side === p.serverSide &&
        ts >= p.ts + 150
      ) {
        this.pendingFault = null;
        this.phase = 'rally';
        this.rallyShots = Math.max(2, this.rallyShots + 1);
        this.lastHitterSide = p.serverSide === 'near' ? 'far' : 'near';
        this.ballHeadingTo = p.serverSide;
        this.bounceCountThisShot = 1;
        this.lastBounceSide = clsCheck.side;
        this.lastBounceUv = { u, v };
        this.lastBounceAtMs = ts;
        this.lastSideConfirmed = clsCheck.side;
        this.netTouchedThisServe = false;
        this.clearPrediction();
        this.updatedAtMs = ts;
        return [...settled, {
          type: 'serve_in',
          ts,
          detail: 'Serve returned — rally underway!',
          classification: clsCheck,
        }];
      }
      return [...settled, {
        type: 'duplicate_bounce_ignored',
        ts,
        detail: 'Bounce arrived while serve fault awaits confirmation',
      }];
    }

    // A real bounce detection arriving just after a prediction recovery for
    // the same bounce must not double-count (e.g. serve_in then a phantom
    // second bounce). The recovery itself passes the predicted ts exactly.
    if (this.recoveredBounce && ts - this.recoveredBounce.ts > 30 &&
        ts - this.recoveredBounce.ts < 800) {
      const a = uvToCourtM(u, v);
      const b = uvToCourtM(this.recoveredBounce.u, this.recoveredBounce.v);
      if (Math.hypot(a.x - b.x, a.y - b.y) <= 1.5) {
        return [...settled, {
          type: 'duplicate_bounce_ignored', ts,
          detail: 'Bounce already counted via trajectory-prediction recovery',
        }];
      }
    }
    if (
      this.phase === 'between_points' ||
      (this.phase === 'point_over' &&
        !this.score &&
        (ts - this.lastFaultAtMs < 3500 || ts - this.lastMarginalOutAtMs < 2600))
    ) {
      // Candidate-rally bookkeeping + self-healing recovery from opposite-side in-court bounces
      const cls = classifyCourtBounce(u, v, { courtMode: this.courtMode });
      if (cls.verdict === 'IN') {
        const wpBounce =
          this.lastWorldPred && ts - this.lastWorldPred.ts <= 1800 ? this.lastWorldPred : null;
        const worldBlocksRecovery =
          Boolean(wpBounce) &&
          (wpBounce!.preServeBounceActive || wpBounce!.probs.dead >= 0.72);
        if (
          !worldBlocksRecovery &&
          this.candidateLastInBounce &&
          this.candidateLastInBounce.side !== cls.side &&
          ts - this.candidateLastInBounce.ts >= 450 &&
          ts - this.candidateLastInBounce.ts <= 3800
        ) {
          this.phase = 'rally';
          this.rallyShots = 3;
          this.lastHitterSide = this.candidateLastInBounce.side;
          this.ballHeadingTo = cls.side;
          this.bounceCountThisShot = 1;
          this.lastBounceSide = cls.side;
          this.lastBounceUv = { u, v };
          this.lastBounceAtMs = ts;
          this.lastSideConfirmed = cls.side;
          this.candidateLastInBounce = null;
          this.candidateCrossings = 0;
          this.candidateBounceIn = false;
          this.clearPrediction();
          if (!this.score && ts - this.lastFaultAtMs < 4000) {
            this.serveNumber = this.lastFaultServeNum;
          }
          this.updatedAtMs = ts;
          return [{
            type: 'rally_confirmed',
            ts,
            detail: 'Rally recovered from opposite-side in-court bounces',
            classification: cls,
          }];
        }
        this.candidateBounceIn = true;
        this.candidateLastInBounce = { side: cls.side, ts };
      }
      return [...settled, {
        type: 'dead_ball_ignored', ts,
        detail: `Bounce ignored (${this.phase.replace('_', ' ')})`,
        classification: cls,
      }];
    }
    if (this.phase === 'point_over') {
      const cls = classifyCourtBounce(u, v, { courtMode: this.courtMode });
      if (cls.verdict === 'IN') this.candidateBounceIn = true;
      return [...settled, {
        type: 'dead_ball_ignored', ts,
        detail: `Bounce ignored (${this.phase.replace('_', ' ')})`,
        classification: cls,
      }];
    }

    const isServe = this.phase === 'serve_flight';
    const expectedSide = this.ballHeadingTo ?? undefined;
    const cls = classifyCourtBounce(u, v, {
      courtMode: this.courtMode,
      isServe,
      serverSide: this.serverSide,
      serveBox: this.serveBox,
      expectedSide: isServe ? undefined : expectedSide,
      // Measured-bounce classification inherits the live prediction's
      // uncertainty when the caller has none of its own, so close-call
      // deferral uses the same error budget as the prediction.
      uncertaintyM: uncertaintyM ??
        (this.armedPrediction?.bounce
          ? Math.max(0.12, this.armedPrediction.bounce.sigmaAlongM)
          : undefined),
    });
    // Guard against double-counting a single noisy bounce cusp as a double_bounce
    if (
      this.phase === 'rally' &&
      this.bounceCountThisShot >= 1 &&
      this.lastBounceSide === cls.side &&
      this.lastBounceUv
    ) {
      const a = uvToCourtM(u, v);
      const b = uvToCourtM(this.lastBounceUv.u, this.lastBounceUv.v);
      const distM = Math.hypot(a.x - b.x, a.y - b.y);
      const dtSinceLast = ts - this.lastBounceAtMs;
      const isNearDupCusp = dtSinceLast < 550 && distM <= 1.8;
      const isBaselineStationary = (v <= 4 || v >= 96) && dtSinceLast < 1300 && distM <= 1.4;
      if (isNearDupCusp || isBaselineStationary) {
        return [{
          type: 'duplicate_bounce_ignored', ts,
          detail: isBaselineStationary
            ? 'Stationary baseline bounce ignored'
            : 'Near-duplicate bounce cusp ignored',
        }];
      }
    }
    const prevBounceSide = this.lastBounceSide;
    const dtSincePrevBounce = this.lastBounceAtMs > 0 ? ts - this.lastBounceAtMs : Infinity;
    this.lastBounceSide = cls.side;
    this.lastBounceUv = { u, v };
    this.lastBounceAtMs = ts;
    this.bounceCountThisShot += 1;

    // Close-call deferral: measured margin inside uncertainty, a predicted
    // close call, or prediction/measurement disagreement all mean "do not
    // call this loudly; Qwen4/replay decides".
    const pred = this.armedPrediction;
    const predSummary = this.predictionSummary() ?? undefined;
    const deferToReview =
      cls.closeCall ||
      (pred?.closeCall ?? false) ||
      (pred?.classification != null && pred.classification.verdict !== cls.verdict);
    this.clearPrediction();

    let events: PointEvent[];
    if (isServe) {
      events = this.handleServeBounce(cls, u, v, ts, deferToReview, predSummary);
    } else if (cls.verdict === 'OUT') {
      const winner = cls.side; // hitter missed into this half
      const detail = `OUT ${Math.abs(cls.marginM).toFixed(2)} m past ${cls.line} (${cls.side})`;
      if (this.confirmDelayMs > 0) {
        this.pendingEnd = {
          reason: 'out', winnerSide: winner, ts, confirmAtMs: ts + this.confirmDelayMs,
          detail, cls, eventSide: cls.side, deferToReview, predSummary,
        };
        events = [];
      } else {
        events = [this.endPoint('out', winner, ts, detail, cls)];
      }
      if (!this.score && (Math.abs(cls.marginM) <= 0.75 || deferToReview)) {
        this.lastMarginalOutAtMs = ts;
      }
    } else if (cls.verdict === 'OWN_SIDE') {
      if (prevBounceSide !== cls.side || dtSincePrevBounce >= 1300) {
        // Missed net crossing or volley at 10fps: ball moved to the other half, flip turn instead of killing rally
        this.ballHeadingTo = cls.side;
        this.lastHitterSide = cls.side === 'near' ? 'far' : 'near';
        this.bounceCountThisShot = 1;
        this.rallyShots += 1;
        this.lastSideConfirmed = cls.side;
        const reCls = classifyCourtBounce(u, v, {
          courtMode: this.courtMode,
          isServe: false,
          expectedSide: cls.side,
          uncertaintyM: uncertaintyM ??
            (this.armedPrediction?.bounce
              ? Math.max(0.12, this.armedPrediction.bounce.sigmaAlongM)
              : undefined),
        });
        if (reCls.verdict === 'OUT') {
          const detail = `OUT ${Math.abs(reCls.marginM).toFixed(2)} m past ${reCls.line} (${reCls.side})`;
          if (this.confirmDelayMs > 0) {
            this.pendingEnd = {
              reason: 'out', winnerSide: reCls.side, ts, confirmAtMs: ts + this.confirmDelayMs,
              detail, cls: reCls, eventSide: reCls.side, deferToReview, predSummary,
            };
            events = [];
          } else {
            events = [this.endPoint('out', reCls.side, ts, detail, reCls)];
          }
        } else {
          events = [{
            type: 'bounce_in', ts,
            detail: `IN (${reCls.side}), margin ${reCls.marginM.toFixed(2)} m`,
            classification: reCls,
          }];
        }
      } else {
        const winner: CourtHalf = cls.side === 'near' ? 'far' : 'near';
        const detail = `Ball bounced on hitter's own side (${cls.side})`;
        if (this.confirmDelayMs > 0) {
          this.pendingEnd = {
            reason: 'own_side', winnerSide: winner, ts, confirmAtMs: ts + this.confirmDelayMs,
            detail, cls, eventSide: cls.side, deferToReview, predSummary,
          };
          events = [];
        } else {
          events = [this.endPoint('own_side', winner, ts, detail, cls)];
        }
      }
    } else if (this.bounceCountThisShot >= 2) {
      const winner: CourtHalf = cls.side === 'near' ? 'far' : 'near';
      const detail = `Double bounce (${cls.side})`;
      if (this.confirmDelayMs > 0) {
        this.pendingEnd = {
          reason: 'double_bounce', winnerSide: winner, ts, confirmAtMs: ts + this.confirmDelayMs,
          detail, cls, eventSide: cls.side, deferToReview, predSummary,
        };
        events = [];
      } else {
        events = [this.endPoint('double_bounce', winner, ts, detail, cls)];
      }
    } else {
      events = [{
        type: 'bounce_in', ts,
        detail: `IN (${cls.side}), margin ${cls.marginM.toFixed(2)} m`,
        classification: cls,
      }];
    }
    if (predSummary) for (const e of events) e.prediction = predSummary;
    if (deferToReview) {
      for (const e of events) {
        e.deferToReview = true;
        e.detail += ' — close call: defer to Qwen4/replay';
      }
    }
    return settled.length > 0 ? [...settled, ...events] : events;
  }

  private handleServeBounce(
    cls: BounceClassification,
    u: number,
    v: number,
    ts: number,
    deferToReview?: boolean,
    predSummary?: PredictionSummary
  ): PointEvent[] {
    if (cls.verdict === 'IN') {
      if (this.netTouchedThisServe) {
        // Net cord + lands in the correct box = LET, replay same serve.
        this.phase = 'between_points';
        this.rallyShots = 0;
        this.netTouchedThisServe = false;
        this.clearPrediction();
        this.lastPointReason = 'LET — Replay Serve';
        this.updatedAtMs = ts;
        return [{ type: 'let', ts, detail: 'Let: net cord, landed in box', classification: cls }];
      }
      this.phase = 'rally';
      this.bounceCountThisShot = 1;
      this.ballHeadingTo = cls.side;
      this.updatedAtMs = ts;
      return [{ type: 'serve_in', ts, detail: `Serve in (${cls.side} box)`, classification: cls }];
    }
    // Cancel phantom serve triggered by a pre-serve baseline dribble (never moved toward net)
    if (
      cls.verdict === 'FAULT' &&
      cls.side === this.serverSide &&
      Math.abs(uvToCourtM(u, v).y) > 7.5 &&
      !this.serveApproachedNet &&
      ts - this.serveStartedAtMs < 3000
    ) {
      this.phase = 'between_points';
      this.rallyShots = 0;
      this.ballHeadingTo = null;
      this.bounceCountThisShot = 0;
      this.lastBounceSide = null;
      this.lastBounceUv = null;
      this.netTouchedThisServe = false;
      this.clearPrediction();
      this.updatedAtMs = ts;
      return [{
        type: 'dead_ball_ignored',
        ts,
        detail: 'Pre-serve baseline dribble ignored (phantom serve cancelled)',
        classification: cls,
      }];
    }
    // Fault: wrong box / wide / long / own side / net-then-out.
    const detail = `Fault: ${Math.abs(cls.marginM).toFixed(2)} m out (${cls.line})`;
    if (this.confirmDelayMs > 0) {
      this.pendingFault = {
        ts, confirmAtMs: ts + this.confirmDelayMs,
        detail, cls, serverSide: this.serverSide, fromNet: false,
        predSummary, deferToReview,
      };
      return [];
    }
    return [this.registerFault(ts, detail, cls)];
  }

  private registerFault(ts: number, detail: string, cls?: BounceClassification): PointEvent {
    const prevServeNumber = this.serveNumber;
    this.lastFaultAtMs = ts;
    this.lastFaultServeNum = prevServeNumber;
    this.candidateCrossings = 0;
    this.candidateBounceIn = false;
    this.candidateLastInBounce = null;
    this.candidateSinceMs = ts;
    if (!this.score && cls && cls.side !== this.serverSide && Math.abs(cls.marginM) <= 0.45) {
      this.candidateBounceIn = true;
      this.candidateLastInBounce = { side: cls.side, ts };
    }
    this.netTouchedThisServe = false;
    this.clearPrediction();
    if (this.score) this.score = recordServeFault(this.score);
    if (this.serveNumber === 1) {
      this.serveNumber = 2;
      this.phase = 'between_points';
      this.rallyShots = 0;
      this.ballHeadingTo = null;
      this.bounceCountThisShot = 0;
      this.lastPointReason = '1st Serve Fault → 2nd Serve';
      this.updatedAtMs = ts;
      return { type: 'fault', ts, detail, classification: cls };
    }
    const winner: CourtHalf = this.serverSide === 'near' ? 'far' : 'near';
    const ev = this.endPoint('double_fault', winner, ts, 'Double Fault', cls, true);
    ev.type = 'double_fault';
    return ev;
  }

  /**
   * Net contact. On serve: mark the cord touch; the bounce decides let vs
   * fault, unless the ball clearly fails to cross (crossedNet=false) which
   * is an immediate fault. In rally: point over.
   */
  onNetContact(ts: number, crossedNet: boolean): PointEvent[] {
    const settled = this.flushPending(ts);
    if (this.pendingEnd || this.pendingFault) {
      return settled;
    }
    if (this.phase === 'between_points' || this.phase === 'point_over') {
      return [...settled, { type: 'dead_ball_ignored', ts, detail: 'Net contact ignored (dead ball)' }];
    }
    // Cord touch that crosses: keep the armed prediction, it decides
    // let-vs-fault anticipation; every other net outcome ends the shot.
    if (!(this.phase === 'serve_flight' && crossedNet)) this.clearPrediction();
    if (this.phase === 'serve_flight') {
      if (crossedNet) {
        this.netTouchedThisServe = true;
        return [...settled, { type: 'net', ts, detail: 'Serve clipped net cord — awaiting bounce (let if in)' }];
      }
      if (this.confirmDelayMs > 0) {
        this.pendingFault = {
          ts, confirmAtMs: ts + this.confirmDelayMs,
          detail: 'Fault: serve into net', serverSide: this.serverSide, fromNet: true,
        };
        return settled;
      }
      return [...settled, this.registerFault(ts, 'Fault: serve into net')];
    }
    const winner = this.ballHeadingTo ?? (this.lastHitterSide === 'near' ? 'far' : 'near');
    if (this.confirmDelayMs > 0) {
      this.pendingEnd = {
        reason: 'net', winnerSide: winner, ts, confirmAtMs: ts + this.confirmDelayMs,
        detail: 'Into the net', eventSide: winner,
      };
      return settled;
    }
    return [...settled, this.endPoint('net', winner, ts, 'Into the net')];
  }

  /**
   * Explicit racket-hit event (depth reversal or sharp acceleration detected by CV/TrackNet).
   * Counts rally shots cleanly and primes serve tracking when struck near a baseline.
   */
  onRacketHit(u: number, v: number, ts: number): PointEvent[] {
    const settled = this.flushPending(ts);
    this.lastRacketHitAtMs = ts;
    const { y } = uvToCourtM(u, v);
    const side: CourtHalf = y >= 0 ? 'near' : 'far';

    if (this.pendingEnd && ts < this.pendingEnd.confirmAtMs) {
      const p = this.pendingEnd;
      if (
        ts >= p.ts + 200 &&
        p.eventSide === side &&
        (p.reason === 'double_bounce' || (p.reason === 'out' && p.eventSide === 'far'))
      ) {
        p.racketVetoArmed = true;
      }
      return settled;
    }
    if (this.pendingFault && ts < this.pendingFault.confirmAtMs) {
      const p = this.pendingFault;
      if (ts >= p.ts + 150 && side !== p.serverSide) {
        p.racketVetoArmed = true;
      }
      return settled;
    }

    if (this.phase === 'rally') {
      if (this.lastHitterSide !== side || this.bounceCountThisShot >= 1) {
        this.rallyShots += 1;
        this.lastHitterSide = side;
        this.ballHeadingTo = side === 'near' ? 'far' : 'near';
        this.bounceCountThisShot = 0;
        this.clearPrediction();
        this.updatedAtMs = ts;
        return [...settled, {
          type: 'rally_confirmed',
          ts,
          detail: `Racket hit on ${side} side (shot #${this.rallyShots})`,
        }];
      }
      return settled;
    }
    if (this.phase === 'serve_flight' && side !== this.serverSide) {
      // Receiver struck the serve back (e.g. missed serve bounce occlusion) -> rally active
      this.phase = 'rally';
      this.rallyShots = Math.max(2, this.rallyShots + 1);
      this.lastHitterSide = side;
      this.ballHeadingTo = this.serverSide;
      this.bounceCountThisShot = 0;
      this.clearPrediction();
      this.updatedAtMs = ts;
      return [...settled, { type: 'rally_confirmed', ts, detail: `Serve returned on ${side} side` }];
    }
    if (this.phase === 'between_points' && Math.abs(y) > 8.5) {
      // Prime candidate window if a player serves from the baseline
      if (ts - this.candidateSinceMs > 3500) {
        this.candidateCrossings = 0;
        this.candidateBounceIn = false;
        this.candidateSinceMs = ts;
      }
      this.serverSide = side;
      this.lastHitterSide = side;
      this.updatedAtMs = ts;
    }
    return settled;
  }

  /**
   * Confirmatory verdict from Qwen4 / manual call. Gated by dead-ball
   * rules: an OUT reported between points is ignored, never ends a point
   * that is not being played.
   */
  onVerifiedCall(
    label: 'IN' | 'OUT' | 'FAULT' | 'NET',
    side: CourtHalf | 'net' | 'unknown',
    ts: number
  ): PointEvent[] {
    if (this.phase === 'between_points' || this.phase === 'point_over') {
      // A FAULT can legitimately arrive just after serve detection missed;
      // accept it only in serve context (shots<=1 is not enough: require
      // that we recently saw a fast ball).
      const recentFastBall = ts - this.lastBallAtMs < 2500;
      if (!(label === 'FAULT' && recentFastBall && this.phase === 'between_points')) {
        return [{ type: 'dead_ball_ignored', ts, detail: `${label} ignored (${this.phase.replace('_', ' ')})` }];
      }
      this.phase = 'serve_flight';
    }
    if (label === 'NET') {
      if (this.phase === 'serve_flight') return this.onNetContact(ts, true);
      return this.onNetContact(ts, false);
    }
    if (label === 'FAULT') {
      if (this.phase === 'serve_flight') return [this.registerFault(ts, 'Fault (verified)')];
      const winner = this.ballHeadingTo ?? 'near';
      return [this.endPoint('net', winner, ts, 'Net fault (verified)')];
    }
    if (label === 'OUT') {
      const winner: CourtHalf | null = side === 'near' || side === 'far' ? side : this.ballHeadingTo;
      return [this.endPoint('out', winner, ts, 'OUT (verified)')];
    }
    // IN
    this.clearPrediction();
    if (this.phase === 'serve_flight') {
      this.phase = 'rally';
      this.bounceCountThisShot = 1;
    }
    this.updatedAtMs = ts;
    return [{ type: 'bounce_in', ts, detail: 'IN (verified)' }];
  }

  /** Periodic tick: no-return winner, rally timeout, cooldown expiry. */
  onTick(ts: number): PointEvent[] {
    const settled = this.flushPending(ts);
    if (settled.length > 0) return settled;
    if (this.pendingEnd || this.pendingFault) return [];

    // Ball-lost missed-bounce recovery: decisive prediction, bounce time
    // passed, and no ball sample since just after the predicted bounce
    // (occluded at the bounce / caught after it). Samples continuing past
    // the bounce mean the ball was volleyed or tracked through, so the
    // rising-ball path in onBall owns that case instead.
    if (
      (this.phase === 'serve_flight' || this.phase === 'rally') &&
      this.armedPrediction?.decisive &&
      this.armedPrediction.bounce &&
      ts - this.armedPrediction.bounce.ts >= PREDICTION_RECOVERY_MIN_DELAY_MS &&
      ts - this.armedPrediction.bounce.ts >= PREDICTION_LOST_RECOVERY_MS &&
      ts - this.armedPrediction.bounce.ts <= 2000 &&
      this.lastBallAtMs <= this.armedPrediction.bounce.ts + 60
    ) {
      return this.recoverPredictedBounce(ts, 'ball lost at predicted bounce');
    }
    if (this.phase === 'point_over' && ts - this.pointEndedAtMs >= POINT_OVER_COOLDOWN_MS) {
      this.phase = 'between_points';
      this.updatedAtMs = ts;
      return [];
    }
    // Sustained-dead bidirectional world-model rally end settlement (fixes missed_end)
    if (this.confirmDelayMs > 0 && this.phase === 'rally' && this.worldEvaluator) {
      const wp = this.worldEvaluator(ts - 1000);
      if (
        wp?.hasLookahead &&
        wp.probs.dead + wp.probs.pre_serve >= 0.78 &&
        wp.probs.in_play <= 0.18 &&
        ts - this.lastBounceAtMs >= 1600 &&
        ts - this.lastRacketHitAtMs >= 1600 &&
        ts - this.lastNetCrossAtMs >= 1800
      ) {
        if (this.deadWorldSinceMs === 0) this.deadWorldSinceMs = ts;
        if (ts - this.deadWorldSinceMs >= 1000) {
          this.deadWorldSinceMs = 0;
          const endTs = Math.max(this.lastBounceAtMs || ts - 1000, ts - 1000);
          return [this.endPoint('rally_timeout', null, endTs, 'Rally Ended')];
        }
      } else {
        this.deadWorldSinceMs = 0;
      }
    }
    if (this.phase === 'rally' && this.bounceCountThisShot >= 1 &&
        this.lastBounceAtMs > 0 && ts - this.lastBounceAtMs >= NO_RETURN_MS &&
        ts - this.lastBallAtMs >= 1200) {
      const winner = this.lastHitterSide;
      return [this.endPoint('winner_no_return', winner, ts, 'Winner — no return')];
    }
    // Silent expiry for phantom serve launches that never produced a bounce or decisive prediction
    if (
      this.phase === 'serve_flight' &&
      this.serveStartedAtMs > 0 &&
      ts - this.serveStartedAtMs >= SERVE_FLIGHT_MAX_MS &&
      this.lastBounceAtMs < this.serveStartedAtMs &&
      !this.armedPrediction?.decisive
    ) {
      this.phase = 'between_points';
      this.rallyShots = 0;
      this.ballHeadingTo = null;
      this.bounceCountThisShot = 0;
      this.netTouchedThisServe = false;
      this.clearPrediction();
      this.updatedAtMs = ts;
      return [];
    }
    if ((this.phase === 'rally' || this.phase === 'serve_flight') &&
        this.lastBallAtMs > 0 && ts - this.lastBallAtMs >= RALLY_TIMEOUT_MS) {
      return [this.endPoint('rally_timeout', null, ts, 'Rally Ended')];
    }
    return [];
  }

  private endPoint(
    reason: PointEndReason,
    winnerSide: CourtHalf | null,
    ts: number,
    detail: string,
    cls?: BounceClassification,
    alreadyScored = false
  ): PointEvent {
    this.phase = 'point_over';
    this.pointEndedAtMs = ts;
    this.lastPointReason = detail;
    this.lastPointWinnerSide = winnerSide;
    this.pointNumber += 1;
    this.serveNumber = 1;
    this.serveBox = this.serveBox === 'deuce' ? 'ad' : 'deuce';
    this.rallyShots = 0;
    this.ballHeadingTo = null;
    this.bounceCountThisShot = 0;
    this.netTouchedThisServe = false;
    this.candidateCrossings = 0;
    this.candidateBounceIn = false;
    this.pendingEnd = null;
    this.pendingFault = null;
    this.deadWorldSinceMs = 0;
    this.clearPrediction();
    this.updatedAtMs = ts;
    if (this.score && winnerSide && !alreadyScored) {
      // near = "me" (camera side player), far = opponent, matching the
      // existing scoreboard convention in TennisCoach.
      const winner: PlayerSide = winnerSide === 'near' ? 'me' : 'opp';
      this.score = awardPoint(this.score, winner,
        reason === 'winner_no_return' ? 'winner' : 'error');
      // Scoreboard is source of truth for serve box after a point.
      const pts = this.score.pointsMe + this.score.pointsOpp;
      if (!this.score.tiebreak) this.serveBox = pts % 2 === 0 ? 'deuce' : 'ad';
    }
    return {
      type: 'point_end', ts, detail, winnerSide, reason, classification: cls,
    };
  }
}

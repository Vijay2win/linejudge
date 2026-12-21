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
 */

import { classifyCourtBounce, uvToCourtM, type BounceClassification } from './physics.ts';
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
    | 'dead_ball_ignored';
  ts: number;
  detail: string;
  winnerSide?: CourtHalf | null;
  reason?: PointEndReason;
  classification?: BounceClassification;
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
}

const SERVE_MIN_SPEED_MPS = 11; // slowest real serve >> fastest ball pass
const PASS_MAX_SPEED_MPS = 9;
const RALLY_MIN_SPEED_MPS = 12;
const POINT_OVER_COOLDOWN_MS = 1600;
const NO_RETURN_MS = 2400;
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
  private candidateCrossings = 0;
  private candidateBounceIn = false;
  private candidateSinceMs = 0;
  private updatedAtMs = Date.now();
  readonly courtMode: 'singles' | 'doubles';
  score: TennisMatchScore | null;

  constructor(opts: {
    serverSide?: CourtHalf;
    courtMode?: 'singles' | 'doubles';
    score?: TennisMatchScore | null;
  } = {}) {
    this.serverSide = opts.serverSide ?? 'near';
    this.courtMode = opts.courtMode ?? 'singles';
    this.score = opts.score ?? null;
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
    };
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
    this.bounceCountThisShot = 0;
    this.pointNumber = 1;
    this.lastPointReason = '';
    this.lastPointWinnerSide = null;
    this.netTouchedThisServe = false;
    this.lastObs = null;
    this.lastSideConfirmed = null;
    this.candidateCrossings = 0;
    this.updatedAtMs = Date.now();
  }

  setServerSide(side: CourtHalf, nowMs = Date.now()): void {
    this.serverSide = side;
    this.serveNumber = 1;
    this.updatedAtMs = nowMs;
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
    const events: PointEvent[] = [];
    const speed = this.estimateSpeed(obs);
    const { y } = uvToCourtM(obs.u, obs.v);
    const prevY = this.lastObs ? uvToCourtM(this.lastObs.u, this.lastObs.v).y : y;
    const vySign = Math.sign(y - prevY); // + toward near, - toward far
    const side: CourtHalf = y >= 0 ? 'near' : 'far';
    this.lastBallAtMs = obs.ts;

    if (this.phase === 'point_over' && obs.ts - this.pointEndedAtMs >= POINT_OVER_COOLDOWN_MS) {
      this.phase = 'between_points';
    }

    if (this.phase === 'between_points') {
      // Serve launch pattern: near a baseline, moving toward the net,
      // fast and/or from serve-contact height. Passes are slow and low.
      const nearBaseline = Math.abs(y) > 9.5;
      const towardNet = (y > 0 && vySign < 0) || (y < 0 && vySign > 0);
      const highContact = (obs.zM ?? 0) >= 1.7;
      if (nearBaseline && towardNet && speed >= SERVE_MIN_SPEED_MPS && (highContact || speed >= 16)) {
        this.serverSide = side;
        this.phase = 'serve_flight';
        this.rallyShots = 1;
        this.lastHitterSide = side;
        this.ballHeadingTo = side === 'near' ? 'far' : 'near';
        this.bounceCountThisShot = 0;
        this.lastBounceSide = null;
        this.netTouchedThisServe = false;
        this.lastSideConfirmed = side;
        this.candidateCrossings = 0;
        events.push({
          type: 'serve_started', ts: obs.ts,
          detail: `${side} ${this.serveNumber === 1 ? '1st' : '2nd'} serve (${this.serveBox}) at ${speed.toFixed(0)} m/s`,
        });
      } else if (speed >= RALLY_MIN_SPEED_MPS) {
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
          if (this.candidateCrossings >= 2 && this.candidateBounceIn) {
            this.phase = 'rally';
            this.rallyShots = 3;
            this.lastHitterSide = side === 'near' ? 'far' : 'near';
            this.ballHeadingTo = side;
            this.bounceCountThisShot = 0;
            this.candidateCrossings = 0;
            events.push({
              type: 'rally_confirmed', ts: obs.ts,
              detail: 'Rally confirmed by two fast crossings + in bounce (serve launch missed)',
            });
          }
        }
      }
      // Slow / low / rolling / carried: dead ball. Explicitly nothing.
    } else if (this.phase === 'serve_flight' || this.phase === 'rally') {
      const clearSide: CourtHalf | null = y <= -1.9 ? 'far' : y >= 1.9 ? 'near' : null;
      if (clearSide && this.lastSideConfirmed && clearSide !== this.lastSideConfirmed) {
        // Clean net crossing: the receiver's turn. A new shot begins only
        // if the ball was actually struck back, which the next bounce /
        // crossing sequence confirms; crossing alone after a bounce means
        // the return was hit.
        this.lastSideConfirmed = clearSide;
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
    if (this.phase === 'between_points' || this.phase === 'point_over') {
      // Candidate-rally bookkeeping only; never a call.
      const cls = classifyCourtBounce(u, v, { courtMode: this.courtMode });
      if (cls.verdict === 'IN') this.candidateBounceIn = true;
      return [{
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
      uncertaintyM,
    });
    this.lastBounceSide = cls.side;
    this.lastBounceAtMs = ts;
    this.bounceCountThisShot += 1;

    if (isServe) return this.handleServeBounce(cls, ts);

    // Rally bounce
    if (cls.verdict === 'OUT') {
      const winner = cls.side; // hitter missed into this half
      return [this.endPoint('out', winner, ts,
        `OUT ${Math.abs(cls.marginM).toFixed(2)} m past ${cls.line} (${cls.side})`, cls)];
    }
    if (cls.verdict === 'OWN_SIDE') {
      const winner: CourtHalf = cls.side === 'near' ? 'far' : 'near';
      return [this.endPoint('own_side', winner, ts,
        `Ball bounced on hitter's own side (${cls.side})`, cls)];
    }
    if (this.bounceCountThisShot >= 2) {
      const winner: CourtHalf = cls.side === 'near' ? 'far' : 'near';
      return [this.endPoint('double_bounce', winner, ts,
        `Double bounce (${cls.side})`, cls)];
    }
    return [{
      type: 'bounce_in', ts,
      detail: `IN (${cls.side}), margin ${cls.marginM.toFixed(2)} m`,
      classification: cls,
    }];
  }

  private handleServeBounce(cls: BounceClassification, ts: number): PointEvent[] {
    if (cls.verdict === 'IN') {
      if (this.netTouchedThisServe) {
        // Net cord + lands in the correct box = LET, replay same serve.
        this.phase = 'between_points';
        this.rallyShots = 0;
        this.netTouchedThisServe = false;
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
    // Fault: wrong box / wide / long / own side / net-then-out.
    return [this.registerFault(ts,
      `Fault: ${Math.abs(cls.marginM).toFixed(2)} m out (${cls.line})`, cls)];
  }

  private registerFault(ts: number, detail: string, cls?: BounceClassification): PointEvent {
    this.netTouchedThisServe = false;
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
    if (this.phase === 'between_points' || this.phase === 'point_over') {
      return [{ type: 'dead_ball_ignored', ts, detail: 'Net contact ignored (dead ball)' }];
    }
    if (this.phase === 'serve_flight') {
      if (crossedNet) {
        this.netTouchedThisServe = true;
        return [{ type: 'net', ts, detail: 'Serve clipped net cord — awaiting bounce (let if in)' }];
      }
      return [this.registerFault(ts, 'Fault: serve into net')];
    }
    const winner = this.ballHeadingTo ?? (this.lastHitterSide === 'near' ? 'far' : 'near');
    return [this.endPoint('net', winner, ts, 'Into the net')];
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
    if (this.phase === 'serve_flight') {
      this.phase = 'rally';
      this.bounceCountThisShot = 1;
    }
    this.updatedAtMs = ts;
    return [{ type: 'bounce_in', ts, detail: 'IN (verified)' }];
  }

  /** Periodic tick: no-return winner, rally timeout, cooldown expiry. */
  onTick(ts: number): PointEvent[] {
    if (this.phase === 'point_over' && ts - this.pointEndedAtMs >= POINT_OVER_COOLDOWN_MS) {
      this.phase = 'between_points';
      this.updatedAtMs = ts;
      return [];
    }
    if (this.phase === 'rally' && this.bounceCountThisShot >= 1 &&
        this.lastBounceAtMs > 0 && ts - this.lastBounceAtMs >= NO_RETURN_MS &&
        ts - this.lastBallAtMs >= 1200) {
      const winner = this.lastHitterSide;
      return [this.endPoint('winner_no_return', winner, ts, 'Winner — no return')];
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

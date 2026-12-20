/**
 * Stateful Tennis Point, Turn, Rally & Serve Tracker.
 *
 * Tracks live match flow from on-device TrackNet ball flight, bounces, and verified Spark calls:
 * - Detects when a player starts serving (Near vs Far baseline) and 1st vs 2nd serve
 * - Tracks live turns / rally exchanges as the ball crosses the net (Near <-> Far)
 * - Detects when a point is over (OUT, Double Fault, Net Fault, Double Bounce, or Rally End)
 * - Tracks point numbers, Deuce/Ad service box alternation, and next-server readiness
 */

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

function buildStatusLine(st: Omit<MatchTurnState, 'statusLine'>): string {
  const srvLbl = st.serverSide === 'near' ? 'Near' : 'Far';
  const boxLbl = st.serveBox === 'deuce' ? 'Deuce' : 'Ad';
  if (st.phase === 'serving') {
    return `Serving: ${srvLbl} (${st.serveNumber === 1 ? '1st' : '2nd'} • ${boxLbl})`;
  }
  if (st.phase === 'in_rally') {
    const dir = st.ballHeadingTo ? ` • → ${st.ballHeadingTo === 'near' ? 'Near' : 'Far'}` : '';
    return `Rally: ${st.rallyShots} shot${st.rallyShots === 1 ? '' : 's'}${dir}`;
  }
  if (st.phase === 'point_over') {
    const win = st.lastPointWinnerSide ? ` • Pt ${st.lastPointWinnerSide === 'near' ? 'Near' : 'Far'}` : '';
    return `Point Over${st.lastPointReason ? ` (${st.lastPointReason})` : ''}${win}`;
  }
  return `Ready: ${srvLbl} ${st.serveNumber === 1 ? '1st' : '2nd'} Serve (${boxLbl})`;
}

export class MatchTurnTracker {
  private state: MatchTurnState;
  private lastBallAtMs = 0;
  private lastBallV: number | null = null;
  private lastSideConfirmed: CourtHalf | null = null;
  private lastBounceAtMs = 0;
  private sameSideBounceCount = 0;
  private sawOppositeMotionSinceBounce = false;
  private pointEndedAtMs = 0;
  private lastGamesCount = 0;

  constructor(initialServer: CourtHalf = 'near') {
    this.state = this.makeState({
      phase: 'ready_to_serve',
      serverSide: initialServer,
      serveNumber: 1,
      serveBox: 'deuce',
      rallyShots: 0,
      ballHeadingTo: null,
      lastBounceSide: null,
      pointNumber: 1,
      lastPointReason: '',
      lastPointWinnerSide: null,
      updatedAtMs: Date.now(),
    });
  }

  private makeState(base: Omit<MatchTurnState, 'statusLine'>): MatchTurnState {
    return {
      ...base,
      statusLine: buildStatusLine(base),
    };
  }

  getState(): MatchTurnState {
    return this.state;
  }

  reset(serverSide: CourtHalf = 'near'): MatchTurnState {
    this.lastBallAtMs = 0;
    this.lastBallV = null;
    this.lastSideConfirmed = null;
    this.lastBounceAtMs = 0;
    this.sameSideBounceCount = 0;
    this.sawOppositeMotionSinceBounce = false;
    this.pointEndedAtMs = 0;
    this.lastGamesCount = 0;
    this.state = this.makeState({
      phase: 'ready_to_serve',
      serverSide,
      serveNumber: 1,
      serveBox: 'deuce',
      rallyShots: 0,
      ballHeadingTo: null,
      lastBounceSide: null,
      pointNumber: 1,
      lastPointReason: '',
      lastPointWinnerSide: null,
      updatedAtMs: Date.now(),
    });
    return this.state;
  }

  /** Manually toggle which physical side is serving (e.g. after switching ends or new game). */
  setServerSide(side: CourtHalf, nowMs = Date.now()): MatchTurnState {
    this.state = this.makeState({
      ...this.state,
      serverSide: side,
      serveNumber: 1,
      updatedAtMs: nowMs,
    });
    return this.state;
  }

  /** Keep serveBox and server alternation in sync with the scoreboard when games advance. */
  syncFromScore(totalPointsInGame: number, totalGamesCompleted: number, nowMs = Date.now()): MatchTurnState {
    let serverSide = this.state.serverSide;
    if (totalGamesCompleted > this.lastGamesCount) {
      serverSide = serverSide === 'near' ? 'far' : 'near';
      this.lastGamesCount = totalGamesCompleted;
    }
    const serveBox: 'deuce' | 'ad' = totalPointsInGame % 2 === 0 ? 'deuce' : 'ad';
    if (serverSide !== this.state.serverSide || serveBox !== this.state.serveBox) {
      this.state = this.makeState({
        ...this.state,
        serverSide,
        serveBox,
        updatedAtMs: nowMs,
      });
    }
    return this.state;
  }

  /**
   * Ingest a confirmed live ball position in canonical court coordinates (u: 0..100, v: 0..100).
   * Returns updated state if phase/turn changed, else null.
   */
  onBallSample(_u: number, v: number, nowMs = Date.now()): MatchTurnState | null {
    const prevV = this.lastBallV;
    const prevAt = this.lastBallAtMs;
    const dv = prevV !== null && nowMs - prevAt < 650 ? v - prevV : 0;
    this.lastBallV = v;
    this.lastBallAtMs = nowMs;

    let changed = false;
    let next = { ...this.state };

    // Detect start of a new serve or point after idle / point_over cooldown
    if (next.phase === 'ready_to_serve' || (next.phase === 'point_over' && nowMs - this.pointEndedAtMs >= 1600)) {
      if (v <= 24 && dv > 3.5) {
        next.phase = 'serving';
        next.serverSide = 'far';
        next.rallyShots = 1;
        next.ballHeadingTo = 'near';
        next.lastBounceSide = null;
        this.lastSideConfirmed = 'far';
        this.sameSideBounceCount = 0;
        changed = true;
      } else if (v >= 76 && dv < -3.5) {
        next.phase = 'serving';
        next.serverSide = 'near';
        next.rallyShots = 1;
        next.ballHeadingTo = 'far';
        next.lastBounceSide = null;
        this.lastSideConfirmed = 'near';
        this.sameSideBounceCount = 0;
        changed = true;
      } else if (Math.abs(dv) >= 4.5 && v > 15 && v < 85) {
        next.phase = 'in_rally';
        next.rallyShots = 1;
        next.ballHeadingTo = dv > 0 ? 'near' : 'far';
        next.lastBounceSide = null;
        this.lastSideConfirmed = v < 50 ? 'far' : 'near';
        this.sameSideBounceCount = 0;
        changed = true;
      }
    } else if (next.phase === 'serving' || next.phase === 'in_rally') {
      // Detect clean net crossing (hysteresis band 42..58) -> turn switches to other side!
      const clearSide: CourtHalf | null = v <= 42 ? 'far' : v >= 58 ? 'near' : null;
      if (clearSide && this.lastSideConfirmed && clearSide !== this.lastSideConfirmed) {
        this.lastSideConfirmed = clearSide;
        this.sameSideBounceCount = 0;
        next.phase = 'in_rally';
        next.rallyShots += 1;
        next.ballHeadingTo = clearSide;
        changed = true;
      } else if (clearSide && !this.lastSideConfirmed) {
        this.lastSideConfirmed = clearSide;
      } else if (Math.abs(dv) >= 4) {
        const heading: CourtHalf = dv > 0 ? 'near' : 'far';
        // If ball strongly heads back toward the opposite half after a bounce, it was returned (not a double bounce!)
        if (next.lastBounceSide && heading !== next.lastBounceSide && Math.abs(dv) >= 6) {
          this.sawOppositeMotionSinceBounce = true;
        }
        if (heading !== next.ballHeadingTo) {
          next.ballHeadingTo = heading;
          changed = true;
        }
      }
    }

    if (!changed) return null;
    next.updatedAtMs = nowMs;
    this.state = this.makeState(next);
    return this.state;
  }

  /**
   * Ingest a detected ground bounce on either 'near' or 'far' half.
   * Detects double bounces (point over!) and transitions serving -> in_rally.
   */
  onGroundBounce(side: CourtHalf, nowMs = Date.now()): { state: MatchTurnState; pointJustEnded: boolean } {
    let pointJustEnded = false;
    let next = { ...this.state };

    if (next.phase === 'ready_to_serve' || (next.phase === 'point_over' && nowMs - this.pointEndedAtMs >= 1400)) {
      next.phase = 'in_rally';
      next.rallyShots = Math.max(1, next.rallyShots);
      next.ballHeadingTo = side;
      this.sameSideBounceCount = 1;
      next.lastBounceSide = side;
      this.lastSideConfirmed = side;
      this.lastBounceAtMs = nowMs;
    } else if (next.phase === 'serving' || next.phase === 'in_rally') {
      const dtBounce = nowMs - this.lastBounceAtMs;
      if (
        next.lastBounceSide === side &&
        !this.sawOppositeMotionSinceBounce &&
        dtBounce >= 520 &&
        dtBounce <= 1800
      ) {
        // Two consecutive ground bounces on the SAME half without return flight -> Double Bounce!
        this.sameSideBounceCount += 1;
        const winner: CourtHalf = side === 'near' ? 'far' : 'near';
        next = this.endPoint(next, `Double Bounce (${side === 'near' ? 'Near' : 'Far'})`, winner, nowMs);
        pointJustEnded = true;
      } else {
        if (next.phase === 'serving' && side !== next.serverSide) {
          next.phase = 'in_rally';
        }
        if (next.lastBounceSide && next.lastBounceSide !== side) {
          next.rallyShots = Math.max(next.rallyShots + 1, 2);
        }
        this.sameSideBounceCount = 1;
        this.sawOppositeMotionSinceBounce = false;
        next.lastBounceSide = side;
        next.ballHeadingTo = side === 'near' ? 'far' : 'near';
        this.lastSideConfirmed = side;
        this.lastBounceAtMs = nowMs;
      }
    }

    next.updatedAtMs = nowMs;
    this.state = this.makeState(next);
    return { state: this.state, pointJustEnded };
  }

  /**
   * Ingest a verified line call (from Spark Qwen4 or manual call).
   * Handles 1st-serve FAULT -> 2nd Serve, Double Fault, NET/LET replay, and OUT -> Point Over!
   */
  onVerifiedCall(
    label: 'IN' | 'OUT' | 'FAULT' | 'NET',
    side: CourtHalf | 'net' | 'unknown',
    nowMs = Date.now()
  ): { state: MatchTurnState; pointJustEnded: boolean } {
    let pointJustEnded = false;
    let next = { ...this.state };

    if (label === 'NET') {
      if (next.phase === 'serving' || next.rallyShots <= 1) {
        next.phase = 'ready_to_serve';
        next.lastPointReason = 'LET — Replay Serve';
        next.rallyShots = 0;
        next.ballHeadingTo = null;
      }
    } else if (label === 'FAULT') {
      const isServeContext = next.phase === 'serving' || next.phase === 'ready_to_serve' || next.rallyShots <= 1;
      if (isServeContext && next.serveNumber === 1) {
        // 1st serve fault -> 2nd serve (same server, point continues!)
        next.phase = 'ready_to_serve';
        next.serveNumber = 2;
        next.rallyShots = 0;
        next.ballHeadingTo = null;
        next.lastPointReason = '1st Serve Fault → 2nd Serve';
        this.sameSideBounceCount = 0;
      } else {
        // Double fault OR rally ball hit into the net -> Point Over!
        const winner: CourtHalf =
          isServeContext
            ? next.serverSide === 'near'
              ? 'far'
              : 'near'
            : next.ballHeadingTo === 'near'
              ? 'near'
              : 'far';
        const reason = isServeContext ? 'Double Fault' : 'Net Fault';
        next = this.endPoint(next, reason, winner, nowMs);
        pointJustEnded = true;
      }
    } else if (label === 'OUT') {
      // Ball landed OUT on `side` -> the OTHER side hit it long/wide, so `side` wins the point!
      const winner: CourtHalf | null = side === 'near' ? 'near' : side === 'far' ? 'far' : null;
      const hitter = side === 'near' ? 'Far' : side === 'far' ? 'Near' : '';
      const reason = hitter ? `OUT (${hitter} missed)` : 'OUT';
      next = this.endPoint(next, reason, winner, nowMs);
      pointJustEnded = true;
    } else if (label === 'IN') {
      if (next.phase === 'serving') {
        next.phase = 'in_rally';
      }
    }

    next.updatedAtMs = nowMs;
    this.state = this.makeState(next);
    return { state: this.state, pointJustEnded };
  }

  /** Periodic 1Hz tick to detect rally end after inactivity and transition point_over -> ready_to_serve. */
  onTick(nowMs = Date.now()): MatchTurnState | null {
    let next = { ...this.state };
    let changed = false;

    if (
      (next.phase === 'in_rally' || next.phase === 'serving') &&
      this.lastBallAtMs > 0 &&
      nowMs - this.lastBallAtMs >= 3200
    ) {
      next = this.endPoint(next, 'Rally Ended', null, nowMs);
      changed = true;
    } else if (next.phase === 'point_over' && nowMs - this.pointEndedAtMs >= 2600) {
      next.phase = 'ready_to_serve';
      next.ballHeadingTo = null;
      next.updatedAtMs = nowMs;
      changed = true;
    }

    if (!changed) return null;
    this.state = this.makeState(next);
    return this.state;
  }

  private endPoint(
    cur: Omit<MatchTurnState, 'statusLine'>,
    reason: string,
    winnerSide: CourtHalf | null,
    nowMs: number
  ): MatchTurnState {
    this.pointEndedAtMs = nowMs;
    this.sameSideBounceCount = 0;
    this.lastSideConfirmed = null;
    return this.makeState({
      ...cur,
      phase: 'point_over',
      serveNumber: 1,
      serveBox: cur.serveBox === 'deuce' ? 'ad' : 'deuce',
      rallyShots: 0,
      ballHeadingTo: null,
      lastBounceSide: null,
      pointNumber: cur.pointNumber + 1,
      lastPointReason: reason,
      lastPointWinnerSide: winnerSide,
      updatedAtMs: nowMs,
    });
  }
}

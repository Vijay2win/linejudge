export type PlayerSide = 'me' | 'opp';

export type MatchFormat = 'best_of_3' | 'single_set' | 'pro_set_8' | 'tiebreak_10' | 'practice';
export type CourtMode = 'singles' | 'doubles';

export interface CompletedSet {
  me: number;
  opp: number;
}

export interface LiveMatchStats {
  firstServesIn: number;
  firstServesTotal: number;
  secondServesIn: number;
  secondServesTotal: number;
  aces: number;
  doubleFaults: number;
  winnersMe: number;
  winnersOpp: number;
  unforcedErrorsMe: number;
  unforcedErrorsOpp: number;
  pointsPlayed: number;
}

export interface TennisMatchScore {
  meName: string;
  oppName: string;
  format: MatchFormat;
  courtMode: CourtMode;
  noAd: boolean;
  completedSets: CompletedSet[];
  gamesMe: number;
  gamesOpp: number;
  pointsMe: number;
  pointsOpp: number;
  tiebreak: boolean;
  tiebreakTarget: number;
  server: PlayerSide;
  serveNumber: 1 | 2;
  sidesSwapped: boolean;
  matchWinner: PlayerSide | null;
  stats: LiveMatchStats;
  lastAction: string;
}

export const MATCH_FORMAT_LABELS: Record<MatchFormat, string> = {
  best_of_3: 'Best of 3 Sets',
  single_set: '1 Set (to 6)',
  pro_set_8: 'Pro Set (to 8)',
  tiebreak_10: '10-Pt Tiebreak',
  practice: 'Practice Rally',
};

export function createEmptyStats(): LiveMatchStats {
  return {
    firstServesIn: 0,
    firstServesTotal: 0,
    secondServesIn: 0,
    secondServesTotal: 0,
    aces: 0,
    doubleFaults: 0,
    winnersMe: 0,
    winnersOpp: 0,
    unforcedErrorsMe: 0,
    unforcedErrorsOpp: 0,
    pointsPlayed: 0,
  };
}

export function createInitialScore(
  meName = 'ME',
  oppName = 'OPP',
  server: PlayerSide = 'me',
  format: MatchFormat = 'best_of_3',
  courtMode: CourtMode = 'singles',
  noAd = false
): TennisMatchScore {
  const isSuperTb = format === 'tiebreak_10';
  return {
    meName,
    oppName,
    format,
    courtMode,
    noAd,
    completedSets: [],
    gamesMe: 0,
    gamesOpp: 0,
    pointsMe: 0,
    pointsOpp: 0,
    tiebreak: isSuperTb,
    tiebreakTarget: isSuperTb ? 10 : 7,
    server,
    serveNumber: 1,
    sidesSwapped: false,
    matchWinner: null,
    stats: createEmptyStats(),
    lastAction: 'Match ready',
  };
}

export function formatPointDisplay(score: TennisMatchScore): {
  me: string;
  opp: string;
  badge: string | null;
} {
  if (score.matchWinner) {
    return {
      me: score.matchWinner === 'me' ? 'WIN' : '-',
      opp: score.matchWinner === 'opp' ? 'WIN' : '-',
      badge: `MATCH ${score.matchWinner === 'me' ? score.meName : score.oppName}`,
    };
  }
  if (score.tiebreak) {
    return {
      me: String(score.pointsMe),
      opp: String(score.pointsOpp),
      badge: score.tiebreakTarget === 10 ? '10-PT TIEBREAK' : 'TIEBREAK',
    };
  }
  const labels = ['0', '15', '30', '40'];
  const pMe = score.pointsMe;
  const pOpp = score.pointsOpp;

  if (pMe >= 3 && pOpp >= 3) {
    if (score.noAd) {
      return { me: '40', opp: '40', badge: 'DECIDING PT' };
    }
    if (pMe === pOpp) {
      return { me: '40', opp: '40', badge: 'DEUCE' };
    }
    if (pMe > pOpp) {
      return { me: 'AD', opp: '40', badge: `AD ${score.meName}` };
    }
    return { me: '40', opp: 'AD', badge: `AD ${score.oppName}` };
  }

  return {
    me: labels[Math.min(pMe, 3)] ?? '40',
    opp: labels[Math.min(pOpp, 3)] ?? '40',
    badge: score.serveNumber === 2 ? '2ND SERVE' : null,
  };
}

export function countSetsWon(score: TennisMatchScore): { me: number; opp: number } {
  let me = 0;
  let opp = 0;
  for (const s of score.completedSets) {
    if (s.me > s.opp) me += 1;
    else if (s.opp > s.me) opp += 1;
  }
  return { me, opp };
}

export function firstServePct(stats: LiveMatchStats): number | null {
  if (stats.firstServesTotal <= 0) return null;
  return Math.round((stats.firstServesIn / stats.firstServesTotal) * 100);
}

export type PointReason = 'normal' | 'ace' | 'winner' | 'error' | 'double_fault';

function checkMatchWinner(score: TennisMatchScore): PlayerSide | null {
  if (score.format === 'practice') return null;
  const sets = countSetsWon(score);
  if (score.format === 'best_of_3') {
    if (sets.me >= 2) return 'me';
    if (sets.opp >= 2) return 'opp';
  } else if (
    score.format === 'single_set' ||
    score.format === 'pro_set_8' ||
    score.format === 'tiebreak_10'
  ) {
    if (sets.me >= 1) return 'me';
    if (sets.opp >= 1) return 'opp';
  }
  return null;
}

export function awardPoint(
  score: TennisMatchScore,
  winner: PlayerSide,
  reason: PointReason = 'normal'
): TennisMatchScore {
  const next: TennisMatchScore = {
    ...score,
    completedSets: [...score.completedSets],
    stats: { ...score.stats },
  };

  // Track serve & shot stats when player ("me") is serving or wins/loses by tag
  next.stats.pointsPlayed += 1;
  if (reason === 'double_fault') {
    if (next.server === 'me') {
      next.stats.doubleFaults += 1;
      next.stats.secondServesTotal += 1;
    }
  } else {
    if (next.server === 'me') {
      if (next.serveNumber === 1) {
        next.stats.firstServesTotal += 1;
        next.stats.firstServesIn += 1;
      } else {
        next.stats.secondServesTotal += 1;
        next.stats.secondServesIn += 1;
      }
      if (reason === 'ace') {
        next.stats.aces += 1;
      }
    }
    if (reason === 'winner') {
      if (winner === 'me') next.stats.winnersMe += 1;
      else next.stats.winnersOpp += 1;
    } else if (reason === 'error') {
      // Unforced error by the loser of the point
      if (winner === 'me') next.stats.unforcedErrorsOpp += 1;
      else next.stats.unforcedErrorsMe += 1;
    }
  }

  // Reset serve counter to 1st serve for the next point
  next.serveNumber = 1;

  const wName = winner === 'me' ? next.meName : next.oppName;
  const tagPrefix =
    reason === 'ace'
      ? '⚡ ACE! '
      : reason === 'double_fault'
        ? '⚠️ Double Fault — '
        : reason === 'winner'
          ? '🏆 Winner! '
          : reason === 'error'
            ? '✖ Error — '
            : '';

  if (next.tiebreak) {
    if (winner === 'me') next.pointsMe += 1;
    else next.pointsOpp += 1;

    const totalTb = next.pointsMe + next.pointsOpp;
    if (totalTb % 2 === 1) {
      next.server = next.server === 'me' ? 'opp' : 'me';
    }

    const wPts = winner === 'me' ? next.pointsMe : next.pointsOpp;
    const lPts = winner === 'me' ? next.pointsOpp : next.pointsMe;
    const target = next.tiebreakTarget || 7;
    if (wPts >= target && wPts - lPts >= 2) {
      const finalMe =
        next.format === 'tiebreak_10' ? next.pointsMe : next.gamesMe + (winner === 'me' ? 1 : 0);
      const finalOpp =
        next.format === 'tiebreak_10' ? next.pointsOpp : next.gamesOpp + (winner === 'opp' ? 1 : 0);
      next.completedSets.push({ me: finalMe, opp: finalOpp });
      next.gamesMe = 0;
      next.gamesOpp = 0;
      next.pointsMe = 0;
      next.pointsOpp = 0;
      next.tiebreak = next.format === 'tiebreak_10';
      next.server = next.server === 'me' ? 'opp' : 'me';
      next.matchWinner = checkMatchWinner(next);
      next.lastAction = `${tagPrefix}Set to ${wName} (${finalMe}-${finalOpp})`;
    } else {
      next.lastAction = `${tagPrefix}TB ${next.pointsMe}-${next.pointsOpp}`;
    }
    return next;
  }

  // Standard game point
  if (winner === 'me') next.pointsMe += 1;
  else next.pointsOpp += 1;

  const wPts = winner === 'me' ? next.pointsMe : next.pointsOpp;
  const lPts = winner === 'me' ? next.pointsOpp : next.pointsMe;
  const gameWon = next.noAd ? wPts >= 4 : wPts >= 4 && wPts - lPts >= 2;

  if (gameWon) {
    if (winner === 'me') next.gamesMe += 1;
    else next.gamesOpp += 1;
    next.pointsMe = 0;
    next.pointsOpp = 0;
    next.server = next.server === 'me' ? 'opp' : 'me';

    const setTargetGames = next.format === 'pro_set_8' ? 8 : 6;
    const wGames = winner === 'me' ? next.gamesMe : next.gamesOpp;
    const lGames = winner === 'me' ? next.gamesOpp : next.gamesMe;

    if (wGames >= setTargetGames && wGames - lGames >= 2) {
      next.completedSets.push({ me: next.gamesMe, opp: next.gamesOpp });
      const label = `${next.gamesMe}-${next.gamesOpp}`;
      next.gamesMe = 0;
      next.gamesOpp = 0;
      next.tiebreak = false;
      next.tiebreakTarget = 7;
      next.matchWinner = checkMatchWinner(next);
      next.lastAction = `${tagPrefix}Set to ${wName} (${label})`;
    } else if (next.gamesMe === setTargetGames && next.gamesOpp === setTargetGames) {
      next.tiebreak = true;
      next.tiebreakTarget = 7;
      next.lastAction = `${tagPrefix}Tiebreak (${setTargetGames}-${setTargetGames})`;
    } else {
      next.lastAction = `${tagPrefix}Game ${wName} (${next.gamesMe}-${next.gamesOpp})`;
    }
  } else {
    const disp = formatPointDisplay(next);
    next.lastAction = `${tagPrefix}${disp.badge ? disp.badge : `${disp.me}-${disp.opp}`}`;
  }

  return next;
}

export function recordServeFault(score: TennisMatchScore): TennisMatchScore {
  if (score.serveNumber === 1) {
    const next: TennisMatchScore = {
      ...score,
      serveNumber: 2,
      stats: { ...score.stats },
      lastAction: 'Fault — 2nd Serve',
    };
    if (score.server === 'me') {
      next.stats.firstServesTotal += 1;
    }
    return next;
  }
  // 2nd serve fault -> Double Fault -> point to receiver!
  const receiver: PlayerSide = score.server === 'me' ? 'opp' : 'me';
  return awardPoint(score, receiver, 'double_fault');
}

export function recordAce(score: TennisMatchScore): TennisMatchScore {
  return awardPoint(score, score.server, 'ace');
}

export function resetCurrentGame(score: TennisMatchScore): TennisMatchScore {
  return {
    ...score,
    pointsMe: 0,
    pointsOpp: 0,
    serveNumber: 1,
    matchWinner: null,
    lastAction: 'Game reset to 0-0',
  };
}

export function resetCurrentSet(score: TennisMatchScore): TennisMatchScore {
  const isSuperTb = score.format === 'tiebreak_10';
  return {
    ...score,
    gamesMe: 0,
    gamesOpp: 0,
    pointsMe: 0,
    pointsOpp: 0,
    tiebreak: isSuperTb,
    tiebreakTarget: isSuperTb ? 10 : 7,
    serveNumber: 1,
    matchWinner: null,
    lastAction: 'Current set reset to 0-0',
  };
}

export function startNextSet(score: TennisMatchScore): TennisMatchScore {
  const completedSets =
    score.gamesMe > 0 || score.gamesOpp > 0
      ? [...score.completedSets, { me: score.gamesMe, opp: score.gamesOpp }]
      : [...score.completedSets];
  return {
    ...score,
    completedSets,
    gamesMe: 0,
    gamesOpp: 0,
    pointsMe: 0,
    pointsOpp: 0,
    tiebreak: score.format === 'tiebreak_10',
    tiebreakTarget: score.format === 'tiebreak_10' ? 10 : 7,
    serveNumber: 1,
    matchWinner: null,
    server: score.server === 'me' ? 'opp' : 'me',
    lastAction: `Started Set ${completedSets.length + 1}`,
  };
}

export function resetFullMatch(score: TennisMatchScore): TennisMatchScore {
  return createInitialScore(
    score.meName,
    score.oppName,
    'me',
    score.format,
    score.courtMode,
    score.noAd
  );
}

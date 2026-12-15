import type { CourtMode, MatchFormat } from './tennisScore';

export interface TennisPreferences {
  cameraFacing: 'user' | 'environment';
  courtMode: CourtMode;
  matchFormat: MatchFormat;
  noAd: boolean;
  autoCallEnabled: boolean;
  voiceEnabled: boolean;
  meName: string;
  oppName: string;
}

const STORAGE_KEY = 'linejudge.prefs.v1';

export const DEFAULT_TENNIS_PREFS: TennisPreferences = {
  cameraFacing: 'user',
  courtMode: 'singles',
  matchFormat: 'best_of_3',
  noAd: false,
  autoCallEnabled: true,
  voiceEnabled: true,
  meName: 'ME',
  oppName: 'OPP',
};

const VALID_FORMATS: MatchFormat[] = [
  'best_of_3',
  'single_set',
  'pro_set_8',
  'tiebreak_10',
  'practice',
];

export function loadTennisPrefs(): TennisPreferences {
  if (typeof window === 'undefined') return DEFAULT_TENNIS_PREFS;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_TENNIS_PREFS;
    const t = JSON.parse(raw) as Partial<TennisPreferences>;
    return {
      cameraFacing: t.cameraFacing === 'environment' ? 'environment' : 'user',
      courtMode: t.courtMode === 'doubles' ? 'doubles' : 'singles',
      matchFormat: VALID_FORMATS.includes(t.matchFormat as MatchFormat)
        ? (t.matchFormat as MatchFormat)
        : DEFAULT_TENNIS_PREFS.matchFormat,
      noAd: typeof t.noAd === 'boolean' ? t.noAd : DEFAULT_TENNIS_PREFS.noAd,
      autoCallEnabled:
        typeof t.autoCallEnabled === 'boolean'
          ? t.autoCallEnabled
          : DEFAULT_TENNIS_PREFS.autoCallEnabled,
      voiceEnabled:
        typeof t.voiceEnabled === 'boolean' ? t.voiceEnabled : DEFAULT_TENNIS_PREFS.voiceEnabled,
      meName:
        typeof t.meName === 'string' && t.meName.trim()
          ? t.meName.trim().slice(0, 12).toUpperCase()
          : DEFAULT_TENNIS_PREFS.meName,
      oppName:
        typeof t.oppName === 'string' && t.oppName.trim()
          ? t.oppName.trim().slice(0, 12).toUpperCase()
          : DEFAULT_TENNIS_PREFS.oppName,
    };
  } catch {
    return DEFAULT_TENNIS_PREFS;
  }
}

export function saveTennisPrefs(prefs: TennisPreferences): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // ignore storage limits
  }
}

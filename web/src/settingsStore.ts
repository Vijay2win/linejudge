import type { CourtMode, MatchFormat } from './tennisScore';

export type VideoSourceMode = 'camera' | 'stream_url' | 'upload_video';
export type RecordingQuality = 'high' | 'balanced';

export interface TennisPreferences {
  videoSource: VideoSourceMode;
  recordingQuality: RecordingQuality;
  cameraFacing: 'user' | 'environment';
  streamUrl: string;
  streamUsername: string;
  streamPassword: string;
  courtMode: CourtMode;
  matchFormat: MatchFormat;
  noAd: boolean;
  autoCallEnabled: boolean;
  voiceEnabled: boolean;
  advancedVideoTools: boolean;
  meName: string;
  oppName: string;
}

const STORAGE_KEY = 'linejudge.prefs.v1';

export const DEFAULT_TENNIS_PREFS: TennisPreferences = {
  videoSource: 'camera',
  recordingQuality: 'high',
  cameraFacing: 'user',
  streamUrl: '',
  streamUsername: '',
  streamPassword: '',
  courtMode: 'singles',
  matchFormat: 'best_of_3',
  noAd: false,
  autoCallEnabled: true,
  voiceEnabled: true,
  advancedVideoTools: true,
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
      videoSource:
        t.videoSource === 'stream_url'
          ? 'stream_url'
          : t.videoSource === 'upload_video'
            ? 'upload_video'
            : 'camera',
      recordingQuality: t.recordingQuality === 'balanced' ? 'balanced' : 'high',
      cameraFacing: t.cameraFacing === 'environment' ? 'environment' : 'user',
      streamUrl: typeof t.streamUrl === 'string' ? t.streamUrl.trim().slice(0, 2048) : '',
      streamUsername: typeof t.streamUsername === 'string' ? t.streamUsername.slice(0, 128) : '',
      streamPassword: typeof t.streamPassword === 'string' ? t.streamPassword.slice(0, 128) : '',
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
      advancedVideoTools:
        typeof t.advancedVideoTools === 'boolean'
          ? t.advancedVideoTools
          : DEFAULT_TENNIS_PREFS.advancedVideoTools,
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

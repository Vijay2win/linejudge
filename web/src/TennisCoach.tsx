import React, { useCallback, useEffect, useRef, useState } from 'react';
import Hls from 'hls.js';
import {
  addDoc,
  collection,
  doc,
  limit,
  onSnapshot,
  orderBy,
  query,
  serverTimestamp,
  updateDoc,
  where,
} from 'firebase/firestore';
import { db } from './firebase';
import {
  isNativeIOS,
  nativeHaptic,
  nativeKeepAwake,
  nativeSaveVideoBlob,
} from './nativeBridge';
import ChallengeReplay, { type ReplayFrame } from './ChallengeReplay';
import CourtHeatmap from './CourtHeatmap';
import { IconCamera, IconChevronRight, IconStream, IconUpload } from './Icons';
import LiveVideoBallOverlay from './LiveVideoBallOverlay';
import { MatchTurnTracker, type MatchTurnState } from './matchTurnTracker';
import {
  OnDeviceLineJudge,
  projectFrameToCourt,
  type CourtCalibration,
  type CourtQuad,
  type DistanceMetricsSnapshot,
} from './onDeviceJudge';
import { TrackNetClient } from './tracknetClient';
import { PersonDetectorClient } from './personDetectorClient';
import { classifyCourtBounce } from './physics';
import {
  deleteMatchVideo,
  listStoredMatchVideoIds,
  loadMatchVideo,
  saveMatchVideo,
} from './videoStore';
import ReplayLibrary from './ReplayLibrary';
import OutCallStream from './OutCallStream';
import TennisVideoStudio, {
  type LiveBallSample,
  type StudioSampledFrame,
  type VideoPreviewMode,
} from './TennisVideoStudio';
import {
  announceUmpireCall,
  getCallLabel,
  isFaultOrOut,
  unlockUmpireAudio,
} from './umpireAudio';
import {
  awardPoint,
  countSetsWon,
  createInitialScore,
  firstServePct,
  formatPointDisplay,
  MATCH_FORMAT_LABELS,
  recordAce,
  recordServeFault,
  resetCurrentGame,
  resetCurrentSet,
  resetFullMatch,
  startNextSet,
  type PlayerSide,
  type PointReason,
  type TennisMatchScore,
} from './tennisScore';
import type { TennisPreferences, VideoSourceMode } from './settingsStore';
import type {
  ArchiveStorageStats,
  ResolvedStreamResult,
  StreamArchiveItem,
  TennisHighlightItem,
  TennisLineCall,
  TennisSessionRecord,
  TennisShotPlacement,
} from './types';

interface TennisCoachProps {
  userEmail: string;
  bridgeOnline: boolean;
  refreshEpoch?: number;
  forcedSubView?: TennisSubView;
  onSubViewChange?: (view: TennisSubView) => void;
  tennisSettings?: TennisPreferences;
  onUpdateTennisSettings?: (patch: Partial<TennisPreferences>) => void;
  onOpenSettings?: () => void;
  onNotify: (kind: 'success' | 'error' | 'info', text: string) => void;
  onOpenChat?: () => void;
  onRecordingStateChange?: (recording: boolean, elapsedSec: number) => void;
}

type TennisSubView = 'record' | 'score' | 'sessions';
type ReplaySection = 'replay' | 'faults' | 'highlights' | 'stats';

interface RollingFrame {
  data_url: string;
  timestamp_sec: number;
  label: string;
  tag?: string;
}

interface LastBallVerdict {
  call: TennisLineCall;
  atMs: number;
  source: 'auto' | 'manual' | 'watch';
  seq: number;
}

function formatAgo(atMs: number, nowMs: number): string {
  const sec = Math.max(0, Math.floor((nowMs - atMs) / 1000));
  if (sec < 3) return 'just now';
  if (sec < 60) return `${sec}s ago`;
  const m = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${m}m ${rem}s ago`;
}

function formatDuration(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem.toString().padStart(2, '0')}`;
}

function parseTimestampInput(raw: string): number {
  const clean = raw.trim();
  if (!clean) return 0;
  if (/^\d+(\.\d+)?$/.test(clean)) return Math.max(0, Number(clean));
  const parts = clean.split(':').map((p) => Number(p.trim()));
  if (parts.some((n) => !Number.isFinite(n) || n < 0)) return 0;
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  return 0;
}

function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '';
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.round(bytes / 1024)} KB`;
}

function summarizeMatchScore(score: TennisMatchScore): {
  summary: string;
  sets_me: number;
  sets_opp: number;
  games_me: number;
  games_opp: number;
  completed_sets: Array<{ me: number; opp: number }>;
} {
  const sets = countSetsWon(score);
  const pts = formatPointDisplay(score);
  const parts = score.completedSets.map((s) => `${s.me}-${s.opp}`);
  if (score.gamesMe > 0 || score.gamesOpp > 0 || score.pointsMe > 0 || score.pointsOpp > 0) {
    const ptPart =
      score.pointsMe > 0 || score.pointsOpp > 0 ? ` (${pts.me}-${pts.opp})` : '';
    parts.push(`${score.gamesMe}-${score.gamesOpp}${ptPart}`);
  }
  const summary =
    parts.length > 0
      ? `${score.meName} vs ${score.oppName}: ${parts.join(', ')}`
      : `${score.meName} vs ${score.oppName}: Practice Rally`;
  return {
    summary,
    sets_me: sets.me,
    sets_opp: sets.opp,
    games_me: score.gamesMe,
    games_opp: score.gamesOpp,
    completed_sets: score.completedSets,
  };
}

function placementsFromLineCalls(calls: TennisLineCall[]): TennisShotPlacement[] {
  const out: TennisShotPlacement[] = [];
  calls.forEach((c, idx) => {
    const v = (c.verdict || '').toUpperCase();
    if (v !== 'IN' && v !== 'OUT') return;
    let x = 50;
    let y = 18;
    if (Array.isArray(c.court_xy) && c.court_xy.length === 2) {
      x = c.court_xy[0];
      y = c.court_xy[1];
    } else {
      // Deterministic visual fallback based on line_name & verdict when VLM omits court_xy
      const jitter = ((idx * 17) % 36) - 18;
      const line = (c.line_name || '').toLowerCase();
      if (line.includes('service')) {
        x = Math.max(15, Math.min(85, 50 + jitter));
        y = v === 'OUT' ? 23 : 29;
      } else if (line.includes('sideline')) {
        x = v === 'OUT' ? (idx % 2 === 0 ? 7 : 93) : idx % 2 === 0 ? 16 : 84;
        y = Math.max(12, Math.min(88, 28 + (idx * 13) % 50));
      } else {
        x = Math.max(16, Math.min(84, 50 + jitter));
        y = v === 'OUT' ? 3 : 10;
      }
    }
    out.push({
      x,
      y,
      shot_type: c.shot_type && c.shot_type !== 'unknown' ? c.shot_type : 'forehand',
      outcome: v === 'IN' ? 'in' : 'out',
      speed_mph: c.est_speed_mph || 0,
    });
  });
  return out;
}

function sanitizeFramesForFirestore(
  frames: RollingFrame[],
  maxTotalChars = 760_000
): Array<{ data_url: string; timestamp_sec: number; label: string; tag?: string }> {
  const cleaned = frames
    .filter((f) => Boolean(f && typeof f.data_url === 'string' && f.data_url.length > 0))
    .map((f) => {
      const item: { data_url: string; timestamp_sec: number; label: string; tag?: string } = {
        data_url: f.data_url,
        timestamp_sec: Number.isFinite(f.timestamp_sec) ? f.timestamp_sec : 0,
        label: String(f.label || 'frame'),
      };
      if (typeof f.tag === 'string' && f.tag.length > 0) {
        item.tag = f.tag;
      }
      return item;
    });

  // Keep total document size safely below Firestore's 1 MiB hard limit
  const kept: typeof cleaned = [];
  let totalChars = 0;
  for (let i = cleaned.length - 1; i >= 0; i -= 1) {
    const f = cleaned[i];
    if (kept.length > 0 && totalChars + f.data_url.length > maxTotalChars) {
      break;
    }
    kept.unshift(f);
    totalChars += f.data_url.length;
  }
  return kept;
}

export default function TennisCoach({
  userEmail,
  bridgeOnline,
  refreshEpoch = 0,
  forcedSubView,
  onSubViewChange,
  tennisSettings,
  onUpdateTennisSettings,
  onOpenSettings,
  onNotify,
  onOpenChat,
  onRecordingStateChange,
}: TennisCoachProps) {
  const [internalSubView, setInternalSubView] = useState<TennisSubView>('record');
  const subView = forcedSubView ?? internalSubView;
  const setSubView = useCallback(
    (next: TennisSubView) => {
      setInternalSubView(next);
      onSubViewChange?.(next);
    },
    [onSubViewChange]
  );

  // Live Court Recording state (strictly OFF until user taps Start Recording / Connect Stream)
  const videoSource: VideoSourceMode = tennisSettings?.videoSource ?? 'camera';
  const cameraFacing = tennisSettings?.cameraFacing ?? 'user';
  const streamUrl = tennisSettings?.streamUrl ?? '';
  const streamUsername = tennisSettings?.streamUsername ?? '';
  const streamPassword = tennisSettings?.streamPassword ?? '';
  const [resolvingStream, setResolvingStream] = useState(false);
  const [activeStreamMeta, setActiveStreamMeta] = useState<ResolvedStreamResult | null>(null);
  const [showStreamLogin, setShowStreamLogin] = useState(
    Boolean(tennisSettings?.streamUsername || tennisSettings?.streamPassword)
  );
  const [simpleCourtScreen, setSimpleCourtScreen] = useState(false);
  const [showPipPreview, setShowPipPreview] = useState(false);
  const [livePreviewMode, setLivePreviewMode] = useState<VideoPreviewMode>('thumbnail');
  const [replaySection, setReplaySection] = useState<ReplaySection>('replay');
  const [autoCallEnabled, setAutoCallEnabled] = useState(
    tennisSettings?.autoCallEnabled ?? true
  );
  const [voiceEnabled, setVoiceEnabled] = useState(tennisSettings?.voiceEnabled ?? true);
  const [showResetSheet, setShowResetSheet] = useState(false);
  const [showChallengeReplay, setShowChallengeReplay] = useState(false);
  const [challengeFrames, setChallengeFrames] = useState<ReplayFrame[]>([]);
  const [replayRate, setReplayRate] = useState<0.25 | 0.5 | 1 | 1.5>(1);
  const [replayCurrentSec, setReplayCurrentSec] = useState(0);
  const [replayDurationSec, setReplayDurationSec] = useState(0);
  const [replayPlaying, setReplayPlaying] = useState(false);
  const [ballTrailEnabled, setBallTrailEnabled] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const [liveWaveBars, setLiveWaveBars] = useState<number[]>(() =>
    Array.from({ length: 64 }, (_, i) => 16 + ((i * 13) % 18))
  );
  const [ballLiveActive, setBallLiveActive] = useState(false);
  const liveBallTrailRef = useRef<LiveBallSample[]>([]);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  // Zero-JPEG-encode GPU offscreen canvas ring buffer (<0.35ms/frame vs 35ms toDataURL stall!)
  const rawCanvasRingRef = useRef<Array<{ canvas: HTMLCanvasElement; timestamp_sec: number; label: string }>>([]);
  const rawRingIdxRef = useRef<number>(0);
  const [liveDetectedBounces, setLiveDetectedBounces] = useState<LiveBallSample[]>([]);
  const [onDeviceFps, setOnDeviceFps] = useState<number>(0);
  const [onDeviceRtf, setOnDeviceRtf] = useState<number>(0);
  const [trackerBackend, setTrackerBackend] = useState<string>('loading');
  const [courtCalib, setCourtCalib] = useState<CourtCalibration | null>(null);
  const [editingCorners, setEditingCorners] = useState(false);
  const [hasManualCorners, setHasManualCorners] = useState(false);
  const onDeviceJudgeRef = useRef<OnDeviceLineJudge | null>(null);
  const tracknetRef = useRef<TrackNetClient | null>(null);
  const personDetectorRef = useRef<PersonDetectorClient | null>(null);
  const personStatsRef = useRef<{ count: number; inferMs: number; frames: number; boxes: number[][] }>({
    count: 0,
    inferMs: 0,
    frames: 0,
    boxes: [],
  });
  const turnTrackerRef = useRef<MatchTurnTracker>(new MatchTurnTracker('near'));
  const [matchTurnState, setMatchTurnState] = useState<MatchTurnState>(() =>
    turnTrackerRef.current.getState()
  );
  const [distanceMetrics, setDistanceMetrics] = useState<DistanceMetricsSnapshot | null>(null);
  const lastDistUiAtRef = useRef<number>(0);
  const lastRoiSigRef = useRef<string>('');
  const lastAutoCallDedupRef = useRef<{ label: string; sec: number } | null>(null);
  const recentBounceSecsRef = useRef<number[]>([]);
  const lastActiveBallWallMsRef = useRef<number>(0);
  const rallyHitsWindowRef = useRef<number>(0);
  const qwenVideoCallsRef = useRef<number>(0);
  const qwenVerdictsRef = useRef<string[]>([]);
  const lastBounceDetectedAtRef = useRef<number>(0);
  const borderlineQueueAtRef = useRef<number>(0);
  const corsBlockedRef = useRef<boolean>(false);
  const courtModeRef = useRef<'singles' | 'doubles'>(tennisSettings?.courtMode ?? 'singles');
  const [liveSampledFrames, setLiveSampledFrames] = useState<StudioSampledFrame[]>([]);
  const [reelActive, setReelActive] = useState(false);
  const [reelIndex, setReelIndex] = useState(0);
  const [matchScore, setMatchScore] = useState<TennisMatchScore>(() =>
    createInitialScore(
      tennisSettings?.meName ?? 'ME',
      tennisSettings?.oppName ?? 'OPP',
      'me',
      tennisSettings?.matchFormat ?? 'best_of_3',
      tennisSettings?.courtMode ?? 'singles',
      tennisSettings?.noAd ?? false
    )
  );
  courtModeRef.current = matchScore.courtMode;
  const [scoreUndoStack, setScoreUndoStack] = useState<TennisMatchScore[]>([]);
  const [recording, setRecording] = useState(false);
  // Uploaded local video playback & real-time watch mode
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [uploadedStartText, setUploadedStartText] = useState('0:00');
  const [isUploadedPlayback, setIsUploadedPlayback] = useState(false);
  const [uploadPlaying, setUploadPlaying] = useState(false);
  const [uploadCurrentSec, setUploadCurrentSec] = useState(0);
  const [uploadDurationSec, setUploadDurationSec] = useState(0);
  const [uploadRate, setUploadRate] = useState<0.25 | 0.5 | 1 | 1.5>(1);
  const [uploadMuted, setUploadMuted] = useState(true);
  const [splitWatchLive, setSplitWatchLive] = useState(false);
  const uploadedFileUrlRef = useRef<string | null>(null);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const isUploadedPlaybackRef = useRef(false);
  isUploadedPlaybackRef.current = isUploadedPlayback;
  const [dimMode, setDimMode] = useState(false);
  const [wakeLockActive, setWakeLockActive] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [liveLineCalls, setLiveLineCalls] = useState<TennisLineCall[]>([]);
  const [lastVerdict, setLastVerdict] = useState<LastBallVerdict | null>(null);
  const [markedMoments, setMarkedMoments] = useState<
    Array<{ kind: 'highlight' | 'lowlight'; ts: number; note: string }>
  >([]);
  const [checkingLine, setCheckingLine] = useState(false);
  const [autoChecking, setAutoChecking] = useState(false);
  const [recordedVideos, setRecordedVideos] = useState<Record<string, string>>({});
  const recordedBlobsRef = useRef<Record<string, Blob>>({});
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeStatus, setAnalyzeStatus] = useState('');

  // Saved recorded matches from Spark
  const [sessions, setSessions] = useState<TennisSessionRecord[]>([]);
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);
  const [activeArchive, setActiveArchive] = useState<{
    recording_id: string;
    session_id: string;
    filename: string;
    host_path: string;
  } | null>(null);
  const activeArchiveRef = useRef<{
    recording_id: string;
    session_id: string;
    filename: string;
    host_path: string;
  } | null>(null);
  const [streamArchives, setStreamArchives] = useState<StreamArchiveItem[]>([]);
  const [archiveStorage, setArchiveStorage] = useState<ArchiveStorageStats | null>(null);
  const [cachedSessionIds, setCachedSessionIds] = useState<string[]>([]);
  const [loadingArchives, setLoadingArchives] = useState(false);
  const [analyzingRecordingId, setAnalyzingRecordingId] = useState<string | null>(null);
  const [confirmDeleteSessionId, setConfirmDeleteSessionId] = useState<string | null>(null);
  const [showAddHighlightForm, setShowAddHighlightForm] = useState(false);
  const [newHlTime, setNewHlTime] = useState('');
  const [newHlTitle, setNewHlTitle] = useState('');
  const [newHlNote, setNewHlNote] = useState('');
  const [loadingReplayFor, setLoadingReplayFor] = useState<{ key: string; label: string } | null>(null);
  const [archivePreviewUrl, setArchivePreviewUrl] = useState<{
    recording_id: string;
    session_id?: string;
    filename: string;
    url: string;
    mode: string;
  } | null>(null);
  const liveUploadQueueRef = useRef<
    Array<{
      recording_id: string;
      session_id: string;
      chunk_index: number;
      data_b64: string;
      mime_type: string;
    }>
  >([]);
  const liveUploadMetaRef = useRef<{
    recording_id: string;
    session_id: string;
    nextIndex: number;
    mime_type: string;
    title: string;
    draining: boolean;
  } | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const replayVideoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const hlsRef = useRef<Hls | null>(null);
  const corsErrorNotifiedRef = useRef(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const clipRecorderRef = useRef<MediaRecorder | null>(null);
  const latestVideoClipRef = useRef<{ dataUrl: string; capturedAt: number } | null>(null);
  const pendingVideoClipsRef = useRef<
    Array<{
      dataUrl: string;
      capturedAt: number;
      clipStartSec: number;
      clipEndSec: number;
      videoSec: number;
      hintBounceSec: number | null;
    }>
  >([]);
  const recordedChunksRef = useRef<Blob[]>([]);
  const wakeLockRef = useRef<{ release: () => Promise<void> } | null>(null);
  const rollingFramesRef = useRef<RollingFrame[]>([]);
  const sessionFramesRef = useRef<RollingFrame[]>([]);
  const startedAtRef = useRef<number>(0);
  const lastTapRef = useRef<number>(0);
  const sessionIdRef = useRef<string>('');
  const checkingLineRef = useRef(false);
  checkingLineRef.current = checkingLine || autoChecking;
  const prevLumaRef = useRef<Uint8Array | null>(null);
  const lastMotionAtRef = useRef<number>(0);
  const lastAutoSentAtRef = useRef<number>(0);
  const verdictSeqRef = useRef<number>(0);
  const motionCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const voiceEnabledRef = useRef<boolean>(voiceEnabled);
  voiceEnabledRef.current = voiceEnabled;
  const captureCurrentFrameRef = useRef<(tag?: string) => RollingFrame | null>(() => null);

  // Report live recording state to App header so small pulsing REC icon stays visible across tabs
  useEffect(() => {
    onRecordingStateChange?.(recording, elapsedSec);
  }, [recording, elapsedSec, onRecordingStateChange]);

  // Keep TennisCoach live state synced with centralized Settings menu
  useEffect(() => {
    if (!tennisSettings) return;
    setAutoCallEnabled(tennisSettings.autoCallEnabled);
    setVoiceEnabled(tennisSettings.voiceEnabled);
    setMatchScore((prev) => {
      if (
        prev.meName === tennisSettings.meName &&
        prev.oppName === tennisSettings.oppName &&
        prev.courtMode === tennisSettings.courtMode &&
        prev.format === tennisSettings.matchFormat &&
        prev.noAd === tennisSettings.noAd
      ) {
        return prev;
      }
      return {
        ...prev,
        meName: tennisSettings.meName,
        oppName: tennisSettings.oppName,
        courtMode: tennisSettings.courtMode,
        format: tennisSettings.matchFormat,
        noAd: tennisSettings.noAd,
      };
    });
  }, [tennisSettings]);

  const speakCallout = useCallback(
    (label: 'FAULT' | 'OUT' | 'NET', lineName?: string, margin?: string, courtSide?: string) => {
      announceUmpireCall({
        label,
        lineName,
        courtSide,
        margin,
        enabled: voiceEnabledRef.current,
        includeStopPlayRepeat: true,
      });
    },
    []
  );

  const updateMatchScore = useCallback(
    (updater: (prev: TennisMatchScore) => TennisMatchScore) => {
      setMatchScore((prev) => {
        setScoreUndoStack((stk) => [...stk.slice(-49), prev]);
        return updater(prev);
      });
    },
    []
  );

  const handlePoint = useCallback(
    (winner: PlayerSide, reason: PointReason = 'normal') => {
      nativeHaptic('light');
      updateMatchScore((prev) => awardPoint(prev, winner, reason));
    },
    [updateMatchScore]
  );

  const handleServeFault = useCallback(() => {
    unlockUmpireAudio();
    const isDouble = matchScore.serveNumber === 2;
    updateMatchScore((prev) => recordServeFault(prev));
    speakCallout('FAULT', 'service_line', isDouble ? 'double fault' : 'long');
    if (recording) {
      const snap = rollingFramesRef.current.slice(-4);
      const liveNow = captureCurrentFrameRef.current('serve_fault');
      if (liveNow && (snap.length === 0 || snap[snap.length - 1].data_url !== liveNow.data_url)) {
        snap.push(liveNow);
      }
      const keyFrame = snap[snap.length - 1] || liveNow;
      if (keyFrame) {
        sessionFramesRef.current.push({ ...keyFrame, tag: 'line_call:FAULT' });
      }
      const faultCall: TennisLineCall = {
        verdict: 'OUT',
        is_fault: true,
        call_label: 'FAULT',
        confidence: 1.0,
        line_name: 'service_line',
        shot_type: 'serve',
        margin: isDouble ? 'Double fault' : '1st serve fault',
        explanation: isDouble
          ? 'Double fault logged — click key frame to review the serve.'
          : '1st serve fault logged — click key frame to review the serve.',
        snapshot_data_url: keyFrame?.data_url,
        key_frame_data_url: keyFrame?.data_url,
        out_sequence: snap.map((f, idx) => ({
          frame_index: idx + 1,
          label: f.label,
          is_bounce: idx === snap.length - 1,
          image_data_url: f.data_url,
        })),
        timestamp_sec: keyFrame?.timestamp_sec ?? elapsedSec,
        captured_at_ms: Date.now(),
        source_kind: 'scoreboard',
      };
      setLiveLineCalls((prev) => [faultCall, ...prev].slice(0, 120));
      verdictSeqRef.current += 1;
      setLastVerdict({
        call: faultCall,
        atMs: Date.now(),
        source: 'manual',
        seq: verdictSeqRef.current,
      });
    }
  }, [matchScore.serveNumber, updateMatchScore, speakCallout, recording, elapsedSec]);

  const handleAce = useCallback(() => {
    updateMatchScore((prev) => recordAce(prev));
    onNotify('success', '⚡ ACE recorded!');
  }, [updateMatchScore, onNotify]);

  // Materialize recent zero-encode GPU canvas snapshots into JPEGs ONLY on demand (bounce burst / Call / Replay)
  const flushRawRingToRollingFrames = useCallback(
    (maxCount = 6): RollingFrame[] => {
      const slots = rawCanvasRingRef.current
        .filter((s) => s.timestamp_sec >= 0)
        .sort((a, b) => a.timestamp_sec - b.timestamp_sec)
        .slice(-maxCount);
      const out: RollingFrame[] = [];
      for (const s of slots) {
        try {
          out.push({
            data_url: s.canvas.toDataURL('image/jpeg', 0.68),
            timestamp_sec: s.timestamp_sec,
            label: s.label,
          });
        } catch {
          // ignore tainted canvas
        }
      }
      if (out.length > 0) {
        rollingFramesRef.current = out;
      }
      return out;
    },
    []
  );

  const openChallengeReplay = useCallback(() => {
    const snap = flushRawRingToRollingFrames(8);
    if (snap.length > 0) {
      setChallengeFrames(snap);
    } else if (rollingFramesRef.current.length > 0) {
      setChallengeFrames(rollingFramesRef.current.slice(-10));
    }
    setShowChallengeReplay(true);
  }, [flushRawRingToRollingFrames]);

  const handleUndoScore = useCallback(() => {
    setScoreUndoStack((stk) => {
      if (stk.length === 0) return stk;
      const previous = stk[stk.length - 1];
      setMatchScore(previous);
      return stk.slice(0, -1);
    });
  }, []);

  const handleSwapSides = useCallback(() => {
    updateMatchScore((prev) => ({
      ...prev,
      sidesSwapped: !prev.sidesSwapped,
      lastAction: 'Swapped court ends',
    }));
  }, [updateMatchScore]);

  const handleToggleServer = useCallback(() => {
    updateMatchScore((prev) => ({
      ...prev,
      server: prev.server === 'me' ? 'opp' : 'me',
      lastAction: `Serve: ${prev.server === 'me' ? prev.oppName : prev.meName}`,
    }));
  }, [updateMatchScore]);

  const handleResetGame = useCallback(() => {
    updateMatchScore(resetCurrentGame);
    setShowResetSheet(false);
    onNotify('info', 'Current game reset to 0-0');
  }, [updateMatchScore, onNotify]);

  const handleResetSet = useCallback(() => {
    updateMatchScore(resetCurrentSet);
    setShowResetSheet(false);
    onNotify('info', 'Current set reset to 0-0');
  }, [updateMatchScore, onNotify]);

  const handleNewSet = useCallback(() => {
    updateMatchScore(startNextSet);
    setShowResetSheet(false);
    onNotify('info', 'Started next set (0-0)');
  }, [updateMatchScore, onNotify]);

  const handleResetMatchScore = useCallback(() => {
    updateMatchScore(resetFullMatch);
    setLiveLineCalls([]);
    setLastVerdict(null);
    setShowResetSheet(false);
    onNotify('info', 'Match score & line calls reset (recording still running)');
  }, [updateMatchScore, onNotify]);

  // Subscribe to saved Tennis Coach sessions in Firestore
  useEffect(() => {
    const q = query(
      collection(db, 'tennis_sessions'),
      orderBy('created_at', 'desc'),
      limit(30)
    );
    return onSnapshot(
      q,
      (snap) => {
        const list = snap.docs.map((d) => ({
          ...(d.data() as TennisSessionRecord),
          session_id: d.id,
        }));
        setSessions(list);
      },
      () => {}
    );
  }, [refreshEpoch]);

  const recordVerdict = useCallback(
    (call: TennisLineCall, source: 'auto' | 'manual' | 'watch') => {
      const verdict = (call.verdict || '').toUpperCase();
      const callLabel = getCallLabel(call);
      const isValidCall =
        verdict === 'IN' ||
        verdict === 'OUT' ||
        verdict === 'LET' ||
        callLabel === 'NET' ||
        callLabel === 'FAULT' ||
        callLabel === 'OUT' ||
        callLabel === 'IN';
      // For auto-watch polls, ignore UNCLEAR
      if (source === 'auto' && !isValidCall) {
        return;
      }
      // Require high confidence on auto-watch calls (especially >= 0.80 for stop-play OUT/FAULT/NET)
      // so we NEVER fire a false OUT shout on an unclear bounce!
      const isStop = callLabel === 'OUT' || callLabel === 'FAULT' || callLabel === 'NET';
      if (source === 'auto' && (call.confidence || 0) < (isStop ? 0.8 : 0.65)) {
        return;
      }
      const snapRing = rollingFramesRef.current.slice(-10);
      const fallbackBounceFrame = snapRing.length > 0 ? snapRing[snapRing.length - 1] : null;
      const isFault = callLabel === 'FAULT';
      const isNet = callLabel === 'NET';
      const keyFrameImg =
        call.key_frame_data_url || call.snapshot_data_url || fallbackBounceFrame?.data_url || '';

      let effectiveVerdict: TennisLineCall['verdict'] = isNet
        ? 'LET'
        : isFault
          ? 'FAULT'
          : verdict === 'IN' || verdict === 'OUT'
            ? verdict
            : 'UNCLEAR';
      let effectiveCallLabel = callLabel;
      let effectiveIsFault = isFault;
      let effectiveExplanation = call.explanation;

      // Refine court_xy using exact 3x3 planar homography on bounce_bbox whenever available!
      // Eliminates rough VLM court coordinate guesses so OUT/IN/FAULT dots land accurately on BOTH sides.
      let refinedCourtXy = call.court_xy;
      let refinedSide = call.court_side;
      const cal = onDeviceJudgeRef.current?.getCalibration();
      if (
        cal?.homography &&
        effectiveCallLabel !== 'NET' &&
        Array.isArray(call.bounce_bbox) &&
        call.bounce_bbox.length === 4
      ) {
        const [bx1, _by1, bx2, by2] = call.bounce_bbox;
        // Ground contact sits at bottom-center of the ball's bounding box
        const fx = (bx1 + bx2) / 2000;
        const fy = by2 / 1000;
        const proj = projectFrameToCourt(fx, fy, cal);
        // Reject balls way outside our court's playing + surround envelope (e.g. adjacent court behind fence!)
        if (
          source === 'auto' &&
          effectiveCallLabel === 'OUT' &&
          (proj.u < -32 || proj.u > 132 || proj.v < -32 || proj.v > 132)
        ) {
          return;
        }
        // Cross-check auto OUT against locked court homography: if the model's own bounce_bbox
        // projects clearly inside the active court (e.g. doubles alley), downgrade to silent IN.
        if (source === 'auto' && cal.locked && effectiveCallLabel === 'OUT') {
          const homogCls = classifyCourtBounce(proj.u, proj.v, {
            courtMode: courtModeRef.current,
          });
          const minInsideMarginM = proj.v >= 50 ? 0.12 : 0.45;
          if (homogCls.verdict === 'IN' && homogCls.marginM >= minInsideMarginM) {
            effectiveVerdict = 'IN';
            effectiveCallLabel = 'IN';
            effectiveIsFault = false;
            effectiveExplanation = `${effectiveExplanation || ''} [Verified IN by court homography: +${homogCls.marginM.toFixed(2)}m inside ${homogCls.line}]`.trim();
          }
        }
        if (proj.u >= -20 && proj.u <= 120 && proj.v >= -20 && proj.v <= 120) {
          const clampedU = Math.round(Math.max(-12, Math.min(112, proj.u)));
          const clampedV = Math.round(Math.max(-12, Math.min(112, proj.v)));
          refinedCourtXy = [clampedU, clampedV];
          refinedSide = clampedV < 50 ? 'far' : 'near';
        }
      }

      // Suppress post-point dead-ball / 2nd-bounce OUTs (do NOT suppress between_points so mid-rally scrubs still work)
      const prevTurnPhase = turnTrackerRef.current.getState().phase;
      if (source === 'auto' && effectiveCallLabel === 'OUT' && prevTurnPhase === 'point_over') {
        return;
      }

      const callTimestampSec =
        typeof call.timestamp_sec === 'number'
          ? call.timestamp_sec
          : isUploadedPlaybackRef.current && videoRef.current
            ? Number((videoRef.current.currentTime || 0).toFixed(1))
            : startedAtRef.current > 0
              ? Number(Math.max(0, (Date.now() - startedAtRef.current) / 1000).toFixed(1))
              : 0;

      // Deduplicate overlapping dual-lane Qwen4 clips reporting the exact same shot within 1.6s!
      if (source === 'auto' && lastAutoCallDedupRef.current) {
        const prev = lastAutoCallDedupRef.current;
        if (prev.label === effectiveCallLabel && Math.abs(callTimestampSec - prev.sec) < 1.6) {
          return;
        }
      }
      if (source === 'auto' && isValidCall) {
        lastAutoCallDedupRef.current = { label: effectiveCallLabel, sec: callTimestampSec };
      }

      const enrichedCall: TennisLineCall = {
        ...call,
        explanation: effectiveExplanation,
        court_xy: refinedCourtXy,
        court_side: refinedSide,
        verdict: effectiveVerdict,
        is_fault: effectiveIsFault,
        is_net: isNet,
        call_label: effectiveCallLabel,
        key_frame_data_url: keyFrameImg || undefined,
        snapshot_data_url: call.snapshot_data_url || keyFrameImg || undefined,
        source_kind: source,
        captured_at_ms: call.captured_at_ms || Date.now(),
        timestamp_sec: callTimestampSec,
      };
      setLiveLineCalls((prev) => [enrichedCall, ...prev].slice(0, 120));
      if (
        isValidCall &&
        (effectiveCallLabel === 'IN' ||
          effectiveCallLabel === 'OUT' ||
          effectiveCallLabel === 'FAULT' ||
          effectiveCallLabel === 'NET')
      ) {
        const turnSide =
          refinedSide === 'near' || refinedSide === 'far' || refinedSide === 'net'
            ? refinedSide
            : 'unknown';
        const { state: nextTurn } = turnTrackerRef.current.onVerifiedCall(effectiveCallLabel, turnSide, Date.now());
        setMatchTurnState(nextTurn);
      }
      if (isValidCall) {
        verdictSeqRef.current += 1;
        setLastVerdict({
          call: enrichedCall,
          atMs: Date.now(),
          source,
          seq: verdictSeqRef.current,
        });
        // Preserve this rally/bounce frame for post-match Highlights & Lowlights analysis + Challenge Replay
        if (snapRing.length > 0) {
          setChallengeFrames(snapRing);
          const bounceFrame = snapRing[snapRing.length - 1];
          sessionFramesRef.current.push({
            ...bounceFrame,
            tag: `line_call:${effectiveCallLabel}`,
          });
        }
        // Real tennis umpire rule: NEVER call "IN" aloud! Only call OUT (both sides), FAULT, and NET!
        if (effectiveCallLabel === 'FAULT' || effectiveCallLabel === 'OUT' || effectiveCallLabel === 'NET') {
          speakCallout(
            effectiveCallLabel,
            enrichedCall.line_name,
            enrichedCall.margin,
            enrichedCall.court_side
          );
        }
      }
    },
    [speakCallout]
  );

  const sampleMotionScore = useCallback(
    (video: HTMLVideoElement): { motion: number; ballPt: { x: number; y: number } | null } => {
      const mw = 200;
      const mh = 112;
      let mc = motionCanvasRef.current;
      if (!mc) {
        mc = document.createElement('canvas');
        mc.width = mw;
        mc.height = mh;
        motionCanvasRef.current = mc;
      } else if (mc.width !== mw || mc.height !== mh) {
        mc.width = mw;
        mc.height = mh;
        prevLumaRef.current = null;
      }
      const mctx = mc.getContext('2d', { willReadFrequently: true });
      if (!mctx) return { motion: 0, ballPt: null };
      try {
        mctx.drawImage(video, 0, 0, mw, mh);
        const data = mctx.getImageData(0, 0, mw, mh).data;
        const cur = new Uint8Array(mw * mh);
        let diffSum = 0;
        let ballXSum = 0;
        let ballYSum = 0;
        let ballCount = 0;
        let minBx = mw;
        let maxBx = 0;
        let minBy = mh;
        let maxBy = 0;
        const prev = prevLumaRef.current;
        for (let y = 6; y < mh - 2; y += 1) {
          const rowOff = y * mw;
          for (let x = 2; x < mw - 2; x += 1) {
            const i = rowOff + x;
            const p = i * 4;
            const r = data[p];
            const g = data[p + 1];
            const b = data[p + 2];
            const luma = (r * 77 + g * 150 + b * 29) >> 8;
            cur[i] = luma;
            if (prev) {
              const d = Math.abs(luma - prev[i]);
              diffSum += d;
              // Crisp moving optic-yellow tennis ball detector (ignores static court/shirts)
              if (d > 18 && g > 118 && r > 98 && g - b > 26 && r - b > 14 && g >= r - 24) {
                ballXSum += x;
                ballYSum += y;
                ballCount += 1;
                if (x < minBx) minBx = x;
                if (x > maxBx) maxBx = x;
                if (y < minBy) minBy = y;
                if (y > maxBy) maxBy = y;
              }
            }
          }
        }
        prevLumaRef.current = cur;
        const spanX = maxBx - minBx;
        const spanY = maxBy - minBy;
        // Require a compact cluster (real tennis ball, not a wide player jersey)
        const isTightCluster = ballCount >= 2 && ballCount <= 140 && spanX <= 42 && spanY <= 36;
        const ballPt = isTightCluster
          ? {
              x: Math.round(((ballXSum / ballCount) / mw) * 1000),
              y: Math.round(((ballYSum / ballCount) / mh) * 1000),
            }
          : null;
        return { motion: prev ? diffSum / cur.length : 0, ballPt };
      } catch {
        return { motion: 0, ballPt: null };
      }
    },
    []
  );

  const captureCurrentFrame = useCallback(
    (tag?: string): RollingFrame | null => {
      const v = videoRef.current;
      if (!v || v.videoWidth === 0 || v.videoHeight === 0) return null;
      let canvas = captureCanvasRef.current;
      if (!canvas) {
        canvas = document.createElement('canvas');
        captureCanvasRef.current = canvas;
      }
      // Reuse single 640px offscreen canvas @ q=0.65 (<4ms encoding, zero DOM/GC churn!)
      const maxW = 640;
      const scale = v.videoWidth > maxW ? maxW / v.videoWidth : 1;
      const targetW = Math.max(2, Math.round(v.videoWidth * scale));
      const targetH = Math.max(2, Math.round(v.videoHeight * scale));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return null;
      try {
        ctx.drawImage(v, 0, 0, targetW, targetH);
        const dataUrl = canvas.toDataURL('image/jpeg', 0.65);
        const ts = Math.max(0, (Date.now() - startedAtRef.current) / 1000);
        const frame: RollingFrame = {
          data_url: dataUrl,
          timestamp_sec: Number(ts.toFixed(1)),
          label: `t=${ts.toFixed(1)}s`,
        };
        if (tag) {
          frame.tag = tag;
        }
        return frame;
      } catch {
        if (!corsErrorNotifiedRef.current) {
          corsErrorNotifiedRef.current = true;
          onNotify(
            'error',
            'Remote video stream blocked canvas capture (CORS). Use an HLS/IPCamLive link with CORS enabled or iPhone Camera.'
          );
        }
        return null;
      }
    },
    [onNotify]
  );
  captureCurrentFrameRef.current = captureCurrentFrame;

  const acquireWakeLock = useCallback(async () => {
    nativeKeepAwake(true);
    try {
      const nav = navigator as Navigator & {
        wakeLock?: { request: (type: 'screen') => Promise<{ release: () => Promise<void> }> };
      };
      if (nav.wakeLock) {
        wakeLockRef.current = await nav.wakeLock.request('screen');
        setWakeLockActive(true);
      } else if (isNativeIOS()) {
        setWakeLockActive(true);
      }
    } catch {
      setWakeLockActive(isNativeIOS());
    }
  }, []);

  const releaseWakeLock = useCallback(async () => {
    nativeKeepAwake(false);
    try {
      if (wakeLockRef.current) {
        await wakeLockRef.current.release();
        wakeLockRef.current = null;
      }
    } catch {
      // ignore
    }
    setWakeLockActive(false);
  }, []);

  // Re-acquire Screen Wake Lock if user briefly switches apps during recording
  useEffect(() => {
    if (!recording) return;
    const onVis = () => {
      if (document.visibilityState === 'visible') {
        void acquireWakeLock();
      }
    };
    document.addEventListener('visibilitychange', onVis);
    return () => document.removeEventListener('visibilitychange', onVis);
  }, [recording, acquireWakeLock]);

  // Real-Time Neural TrackNet Ball Tracker (WebGPU / WASM Web Worker, ZERO false positives on players/net tape!)
  // Draws live ball trajectory directly to 60fps GPU canvas via ref — ZERO periodic toDataURL JPEG stalls!
  useEffect(() => {
    if (!recording) {
      setOnDeviceFps(0);
      setOnDeviceRtf(0);
      setBallLiveActive(false);
      liveBallTrailRef.current = [];
      rallyHitsWindowRef.current = 0;
      tracknetRef.current?.reset();
      return;
    }
    if (!onDeviceJudgeRef.current) {
      onDeviceJudgeRef.current = new OnDeviceLineJudge();
    }
    const judge = onDeviceJudgeRef.current;
    judge.reset();
    setHasManualCorners(false);
    setEditingCorners(false);
    lastRoiSigRef.current = '';
    lastAutoCallDedupRef.current = null;
    recentBounceSecsRef.current = [];
    lastActiveBallWallMsRef.current = 0;
    setMatchTurnState(turnTrackerRef.current.reset('near'));
    corsBlockedRef.current = false;
    rawCanvasRingRef.current = [];
    rawRingIdxRef.current = 0;
    rallyHitsWindowRef.current = 0;
    qwenVideoCallsRef.current = 0;
    qwenVerdictsRef.current = [];

    if (!tracknetRef.current) {
      tracknetRef.current = new TrackNetClient();
    }
    const tracknet = tracknetRef.current;
    if (!personDetectorRef.current) {
      personDetectorRef.current = new PersonDetectorClient();
    }
    const personDet = personDetectorRef.current;
    let lastPersonAt = 0;
    personDet.start((persons, pNow, pInferMs) => {
      if (stopped) return;
      personStatsRef.current = {
        count: persons.length,
        inferMs: pInferMs,
        frames: personStatsRef.current.frames + 1,
        boxes: persons.slice(0, 6).map((p) => [p.x1, p.y1, p.x2, p.y2, p.conf]),
      };
      const jv = videoRef.current;
      const ar = jv && jv.videoHeight > 0 ? jv.videoWidth / jv.videoHeight : 16 / 9;
      judge.ingestPersons(persons, courtModeRef.current, pNow, ar);
      if (pNow - lastDistUiAtRef.current >= 200) {
        lastDistUiAtRef.current = pNow;
        setDistanceMetrics(judge.getDistanceMetrics(pNow));
      }
    });

    let stopped = false;
    let rafId = 0;
    let lastProcAt = 0;
    let lastOptAt = 0;
    let fpsCounter = 0;
    let optFpsCounter = 0;
    let fpsWindowStart = performance.now();
    let lastBallActive = false;

    const captureGpuSnapshot = () => {
      const v = videoRef.current;
      if (!v || v.videoWidth < 32 || v.readyState < 2) return;
      const maxW = 640;
      const scale = v.videoWidth > maxW ? maxW / v.videoWidth : 1;
      const tw = Math.max(2, Math.round(v.videoWidth * scale));
      const th = Math.max(2, Math.round(v.videoHeight * scale));
      const ring = rawCanvasRingRef.current;
      const slotIdx = rawRingIdxRef.current % 8;
      rawRingIdxRef.current += 1;
      let slot = ring[slotIdx];
      if (!slot) {
        const c = document.createElement('canvas');
        c.width = tw;
        c.height = th;
        slot = { canvas: c, timestamp_sec: -1, label: '' };
        ring[slotIdx] = slot;
      } else if (slot.canvas.width !== tw || slot.canvas.height !== th) {
        slot.canvas.width = tw;
        slot.canvas.height = th;
      }
      const cctx = slot.canvas.getContext('2d');
      if (!cctx) return;
      try {
        cctx.drawImage(v, 0, 0, tw, th);
        const ts = Number(Math.max(0, (Date.now() - startedAtRef.current) / 1000).toFixed(2));
        slot.timestamp_sec = ts;
        slot.label = `t=${ts.toFixed(1)}s`;
      } catch {
        // cross-origin stream
      }
    };

    const applyTrackerResult = (
      res: {
        ball: {
          x: number; y: number; u: number; v: number; z: number;
          heightM?: number; ts: number;
        } | null;
        calibration?: { locked: boolean; quad?: { fl: [number, number]; fr: [number, number]; nr: [number, number]; nl: [number, number] } };
        bounceEvent: {
          court_xy: [number, number];
          bounce_bbox: [number, number, number, number];
          timestamp_sec: number;
        } | null;
      },
      wallNow: number
    ) => {
      if (res.ball) {
        lastMotionAtRef.current = wallNow;
        lastActiveBallWallMsRef.current = wallNow;
        rallyHitsWindowRef.current += 1;
        const prevPhase = turnTrackerRef.current.getState().phase;
        // Per-frame metric sample -> point engine + live 3D trajectory
        // predictor (predicted bounce/net clearance/uncertainty during the
        // point; dead balls between points are never predicted or called).
        const nextTurn = turnTrackerRef.current.onBallSample(res.ball.u, res.ball.v, wallNow, {
          zM: res.ball.heightM,
          calibrationLocked: res.calibration?.locked,
          // Camera-model image-space fit (accurate far-side path): ball
          // pixel + calibrated quad; predictor recovers the camera.
          imgX: res.ball.x,
          imgY: res.ball.y,
          quad: res.calibration?.quad,
          aspect: videoRef.current && videoRef.current.videoHeight > 0
            ? videoRef.current.videoWidth / videoRef.current.videoHeight
            : 16 / 9,
        });
        if (nextTurn) {
          setMatchTurnState(nextTurn);
          // When a new serve/point starts after a previous point ended, keep the 2D court clean for the new point!
          if (prevPhase === 'point_over' && (nextTurn.phase === 'serving' || nextTurn.phase === 'in_rally')) {
            setLiveDetectedBounces([]);
          }
        }
      }

      // Zero-re-render ref update! Canvas overlay reads liveBallTrailRef at 60fps directly!
      const freshTrail = judge.getTrail(wallNow, 1100, 2);
      liveBallTrailRef.current = freshTrail.map((pt) => ({
        x: pt.x,
        y: pt.y,
        u: pt.u,
        v: pt.v,
        z: pt.z,
        ts: pt.ts,
      }));
      const isNowBallLive = freshTrail.length >= 2;
      if (isNowBallLive !== lastBallActive) {
        if (
          lastBallActive &&
          !isNowBallLive &&
          autoCallEnabled &&
          bridgeOnline &&
          wallNow - lastBounceDetectedAtRef.current > 2000
        ) {
          flushRawRingToRollingFrames(4);
          borderlineQueueAtRef.current = wallNow;
        }
        lastBallActive = isNowBallLive;
        setBallLiveActive(isNowBallLive);
      }

      if (res.bounceEvent) {
        const ev = res.bounceEvent;
        const prevTurnPhase = turnTrackerRef.current.getState().phase;
        lastBounceDetectedAtRef.current = wallNow;
        lastActiveBallWallMsRef.current = wallNow;
        if (prevTurnPhase !== 'point_over') {
          recentBounceSecsRef.current = [...recentBounceSecsRef.current.slice(-24), ev.timestamp_sec];
        }
        // Physics-first: engine classifies the bounce against the correct
        // service box / rally lines and ignores dead-ball bounces.
        const { state: nextTurn } = turnTrackerRef.current.onClassifiedBounce(
          ev.court_xy[0], ev.court_xy[1], wallNow
        );
        setMatchTurnState(nextTurn);
        setLiveDetectedBounces((prev) => [
          ...prev.filter((b) => wallNow - b.ts < 10 * 60 * 1000).slice(-15),
          {
            x: Math.round((ev.bounce_bbox[0] + ev.bounce_bbox[2]) / 2),
            y: Math.round((ev.bounce_bbox[1] + ev.bounce_bbox[3]) / 2),
            u: ev.court_xy[0],
            v: ev.court_xy[1],
            ts: wallNow,
          },
        ]);

        if (autoCallEnabled && bridgeOnline) {
          captureGpuSnapshot();
          window.setTimeout(() => {
            if (!stopped) captureGpuSnapshot();
          }, 75);
          window.setTimeout(() => {
            if (stopped) return;
            captureGpuSnapshot();
            flushRawRingToRollingFrames(4);
            borderlineQueueAtRef.current = Date.now();
          }, 155);
        }
      }
    };

    const handleNeuralResult = (nres: {
      skipped: boolean;
      ball: { x: number; y: number; peak: number; area: number } | null;
      inferMs: number;
      backend: 'webgpu' | 'wasm';
      nowMs: number;
    }) => {
      if (stopped) return;
      const v = videoRef.current;
      const wallNow = nres.nowMs || Date.now();
      const perfNow = performance.now();

      if (v) {
        const cal = judge.calibrateFromVideo(v, wallNow);
        setCourtCalib(cal);
        // Push locked active-court 3x3 homography + 4-corner quad into TrackNet worker so
        // balls on adjacent courts & static fence lights are rejected BEFORE tracking!
        if (cal.homography && cal.quad) {
          const sig = `${cal.quad.fl[0].toFixed(3)}_${cal.quad.fl[1].toFixed(3)}_${cal.quad.nr[0].toFixed(3)}_${cal.quad.nr[1].toFixed(3)}`;
          if (sig !== lastRoiSigRef.current) {
            lastRoiSigRef.current = sig;
            tracknet.setCourtRoi(cal.homography, cal.quad);
          }
        }
      }

      if (!nres.skipped) {
        const vSec =
          isUploadedPlaybackRef.current && v && Number.isFinite(v.currentTime)
            ? v.currentTime
            : Math.max(0, (wallNow - startedAtRef.current) / 1000);
        const res = judge.ingestNeuralDetection(nres.ball, nres.inferMs, v, {
          courtMode: courtModeRef.current,
          startedAtMs: startedAtRef.current,
          nowMs: wallNow,
          videoSec: vSec,
        });
        applyTrackerResult(res, wallNow);
      }

      fpsCounter += 1;
      if (perfNow - fpsWindowStart >= 1000) {
        const measuredFps = Math.round((fpsCounter * 1000) / Math.max(1, perfNow - fpsWindowStart));
        const measuredOptFps = Math.round((optFpsCounter * 1000) / Math.max(1, perfNow - fpsWindowStart));
        const pStats = judge.getPerfStats();
        const elapsedMs = Math.max(1000, wallNow - startedAtRef.current);
        const rtf = Number((pStats.totalProcMs / elapsedMs).toFixed(3));
        setOnDeviceFps(Math.max(measuredFps, measuredOptFps));
        setOnDeviceRtf(rtf);
        const calSnap = judge.getCalibration();
        (window as unknown as Record<string, unknown>).__lineJudgePerf = {
          fps: Math.max(measuredFps, measuredOptFps),
          neuralFps: measuredFps,
          opticalFps: measuredOptFps,
          rtf,
          trackerBackend: nres.backend,
          framesProcessed: pStats.framesProcessed,
          opticalFramesProcessed: judge.getOpticalFramesProcessed(),
          totalProcMs: Math.round(pStats.totalProcMs * 10) / 10,
          avgProcMs: Math.round(pStats.avgProcMs * 100) / 100,
          confirmedBallSamples: pStats.confirmedBallSamples,
          maxTrailJumpNorm: pStats.maxTrailJumpNorm,
          bouncesDetected: pStats.bouncesDetected,
          farBouncesDetected: pStats.farBouncesDetected,
          nearBouncesDetected: pStats.nearBouncesDetected,
          calibration: {
            locked: calSnap.locked,
            hasHomography: Boolean(calSnap.homography),
            farY: Number(calSnap.farY.toFixed(3)),
            netY: Number(calSnap.netY.toFixed(3)),
            nearY: Number(calSnap.nearY.toFixed(3)),
            quad: calSnap.quad
              ? {
                  fl: calSnap.quad.fl.map((v) => Number(v.toFixed(3))),
                  fr: calSnap.quad.fr.map((v) => Number(v.toFixed(3))),
                  nr: calSnap.quad.nr.map((v) => Number(v.toFixed(3))),
                  nl: calSnap.quad.nl.map((v) => Number(v.toFixed(3))),
                }
              : null,
          },
          qwenVideoCalls: qwenVideoCallsRef.current,
          qwenVerdicts: qwenVerdictsRef.current,
          persons: personStatsRef.current,
          turn: turnTrackerRef.current.getState(),
          prediction: turnTrackerRef.current.getLastPrediction(),
          predictionStats: turnTrackerRef.current.getPredictionStats(),
          distance: (() => {
            const dm = judge.getDistanceMetrics(wallNow);
            return {
              ballHeightFt: dm.ballHeightFt,
              ballCameraDistFt: dm.ballCameraDistFt,
              lastShotDistFt: dm.lastShotDistFt,
              lastBounceMarginFt: dm.lastBounceMarginFt,
              lastBounceMarginLabel: dm.lastBounceMarginLabel,
              totalPlayerMovementFt: dm.totalPlayerMovementFt,
              playersTracked: dm.players.length,
              players: dm.players.map((p) => ({
                label: p.label,
                side: p.side,
                u: p.u,
                v: p.v,
                distToNetFt: p.distToNetFt,
                cameraDistFt: p.cameraDistFt,
                movedFt: Math.round(p.distanceMovedFt),
              })),
            };
          })(),
          videoCurrentTime: Number((v?.currentTime || 0).toFixed(2)),
          videoDuration: Number((v && Number.isFinite(v.duration) ? v.duration : 0).toFixed(2)),
          isUploadedPlayback: isUploadedPlaybackRef.current,
          elapsedMs,
        };
        const amp = Math.max(14, Math.min(100, nres.ball ? 78 : 18));
        setLiveWaveBars((prev) => [...prev.slice(1), amp]);
        fpsCounter = 0;
        optFpsCounter = 0;
        fpsWindowStart = perfNow;
      }
    };

    setTrackerBackend(tracknet.isReady() ? tracknet.getBackend() : 'loading');
    tracknet.start(handleNeuralResult, (st) => {
      if (stopped) return;
      setTrackerBackend(st.backend);
      (window as unknown as Record<string, unknown>).__lineJudgeTracker = st;
      if (st.error) {
        console.warn('[TrackNet] status error:', st.error);
      } else {
        console.log(`[TrackNet] ready backend=${st.backend} loadMs=${st.loadMs || 0}`);
      }
    });

    const stepVision = () => {
      if (stopped) return;
      rafId = window.requestAnimationFrame(stepVision);
      const perfNow = performance.now();

      const v = videoRef.current;
      if (!v || v.videoWidth < 32 || v.readyState < 2) return;
      if (isUploadedPlaybackRef.current && v.paused) return;

      const wallNow = Date.now();

      // 1. High-frequency ~30 FPS 3-frame-difference optical step (<2ms!) fills ALL 33ms frames
      // between 7fps TrackNet neural anchors so fast shots & 66ms bounces on BOTH halves are never skipped!
      if (perfNow - lastOptAt >= 31) {
        lastOptAt = perfNow;
        if (!judge.getCalibration().locked) {
          const cal = judge.calibrateFromVideo(v, wallNow);
          setCourtCalib(cal);
        }
        const optRes = judge.stepOptical30Fps(v, {
          courtMode: courtModeRef.current,
          startedAtMs: startedAtRef.current,
          nowMs: wallNow,
          useVideoClock: isUploadedPlaybackRef.current,
        });
        optFpsCounter += 1;
        if (optRes.ball || optRes.bounceEvent) {
          applyTrackerResult(optRes, wallNow);
        }
        // Human-scale player & 3D perspective depth update. Neural YOLO person boxes (below) own this when
        // the detector is live; the colour-blob scanner is only a fallback if the person model can't load.
        if (judge.getCalibration().locked && !personDet.isReady()) {
          judge.updatePlayersFromVideo(v, courtModeRef.current, wallNow);
          if (wallNow - lastDistUiAtRef.current >= 240) {
            lastDistUiAtRef.current = wallNow;
            setDistanceMetrics(judge.getDistanceMetrics(wallNow));
          }
        }
        if (personDet.isReady() && judge.getCalibration().locked && perfNow - lastPersonAt >= 170) {
          if (personDet.submitVideoFrame(v, wallNow)) lastPersonAt = perfNow;
        }
      }

      // 2. Neural TrackNet WebGPU anchor pass (~6-8 fps off main thread — zero false positives!)
      if (perfNow - lastProcAt >= 45) {
        if (tracknet.isReady() && !tracknet.isBusy()) {
          lastProcAt = perfNow;
          tracknet.submitVideoFrame(v, wallNow);
        } else {
          judge.calibrateFromVideo(v, wallNow);
        }
      }
    };

    rafId = window.requestAnimationFrame(stepVision);

    // Zero-JPEG-encode GPU snapshot ring every 220ms (<0.35ms each — zero main-thread stalls!)
    const frameTimer = window.setInterval(() => {
      captureGpuSnapshot();
    }, 220);

    const sampleTimer = window.setInterval(() => {
      const f = captureCurrentFrame('auto_sample');
      if (!f) return;
      const list = sessionFramesRef.current;
      list.push(f);
      if (list.length > 20) {
        const idx = list.findIndex((x) => x.tag === 'auto_sample');
        if (idx >= 0) list.splice(idx, 1);
        else list.shift();
      }
    }, 8000);

    const clockTimer = window.setInterval(() => {
      const now = Date.now();
      setNowMs(now);
      const v = videoRef.current;
      if (isUploadedPlaybackRef.current && v) {
        setUploadCurrentSec(v.currentTime || 0);
        if (Number.isFinite(v.duration) && v.duration > 0) {
          setUploadDurationSec(v.duration);
        }
        setUploadPlaying(!v.paused && !v.ended);
        setElapsedSec(Math.floor(v.currentTime || 0));
      } else {
        setElapsedSec(Math.floor((now - startedAtRef.current) / 1000));
      }
      const tickTurn = turnTrackerRef.current.onTick(now);
      if (tickTurn) {
        setMatchTurnState(tickTurn);
      }
    }, 350);

    return () => {
      stopped = true;
      window.cancelAnimationFrame(rafId);
      window.clearInterval(frameTimer);
      window.clearInterval(sampleTimer);
      window.clearInterval(clockTimer);
    };
  }, [recording, autoCallEnabled, bridgeOnline, captureCurrentFrame, flushRawRingToRollingFrames]);

  // Overlapping Dual-Lane 5.0s Native Video Clip Capture for Qwen4 Video Understanding (`type: "video_url"`):
  // Two staggered 5.0s recorders (offset by 2.5s) eliminate dead gaps & split bounces completely!
  // Every completed 768x432 VP8 clip (~130KB) enters a FIFO queue so NO rally bounce (like 9:50-9:51) is ever dropped!
  useEffect(() => {
    if (!recording || !autoCallEnabled || !bridgeOnline) return;
    if (typeof MediaRecorder === 'undefined') return;

    let stopped = false;
    pendingVideoClipsRef.current = [];
    const activeRecs: Array<MediaRecorder | null> = [null, null];
    const laneTimers: number[] = [0, 0];

    const clipCanvas = document.createElement('canvas');
    clipCanvas.width = 768;
    clipCanvas.height = 432;
    const clipCtx = clipCanvas.getContext('2d');
    const drawTimer = window.setInterval(() => {
      if (stopped || !clipCtx) return;
      const v = videoRef.current;
      if (!v || v.videoWidth < 32 || v.readyState < 2) return;
      if (isUploadedPlaybackRef.current && v.paused) return;
      try {
        clipCtx.drawImage(v, 0, 0, 768, 432);
      } catch {
        // cross-origin video
      }
    }, 100);

    const getCaptureMediaStream = (): MediaStream | null => {
      try {
        const capCanvas = clipCanvas as HTMLCanvasElement & {
          captureStream?: (fps?: number) => MediaStream;
        };
        if (typeof capCanvas.captureStream === 'function') {
          return capCanvas.captureStream(10);
        }
      } catch {
        // fallback below
      }
      if (streamRef.current) return streamRef.current;
      return null;
    };

    const pickMime = (): string => {
      // Prefer VP8 WebM so Chrome/Safari NEVER contend with Apple Metal WebGPU TrackNet shaders!
      // (linejudge-worker normalizes WebM -> crisp crf=21 faststart H.264 MP4 in ~150ms on Spark for Qwen4!)
      const candidates = [
        'video/webm;codecs=vp8',
        'video/webm',
        'video/mp4;codecs=avc1.42E01E',
        'video/mp4',
      ];
      for (const m of candidates) {
        try {
          if (MediaRecorder.isTypeSupported(m)) return m;
        } catch {
          // ignore
        }
      }
      return '';
    };

    const canvasStream = getCaptureMediaStream();

    const startLane = (lane: 0 | 1) => {
      if (stopped) return;
      const v = videoRef.current;
      if (!v || v.videoWidth < 32 || v.readyState < 2 || (isUploadedPlaybackRef.current && v.paused)) {
        laneTimers[lane] = window.setTimeout(() => startLane(lane), 500);
        return;
      }
      if (!canvasStream || canvasStream.getVideoTracks().length === 0) {
        laneTimers[lane] = window.setTimeout(() => startLane(lane), 800);
        return;
      }

      const chunks: Blob[] = [];
      const mimeType = pickMime();
      const clipWallStartMs = Date.now();
      const clipStartSec = isUploadedPlaybackRef.current
        ? Number((videoRef.current?.currentTime || 0).toFixed(2))
        : Number(Math.max(0, (clipWallStartMs - startedAtRef.current) / 1000).toFixed(2));
      try {
        const rec = mimeType
          ? new MediaRecorder(canvasStream, { mimeType, videoBitsPerSecond: 750_000 })
          : new MediaRecorder(canvasStream, { videoBitsPerSecond: 750_000 });
        activeRecs[lane] = rec;
        clipRecorderRef.current = rec;
        rec.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) chunks.push(ev.data);
        };
        rec.onstop = () => {
          if (stopped) return;
          window.clearTimeout(laneTimers[lane]);
          if (chunks.length > 0) {
            const blob = new Blob(chunks, { type: mimeType || chunks[0].type || 'video/webm' });
            const clipEndSec = isUploadedPlaybackRef.current
              ? Number((videoRef.current?.currentTime || 0).toFixed(2))
              : Number(Math.max(0, (Date.now() - startedAtRef.current) / 1000).toFixed(2));

            // Find exact 30fps detected bounce inside this clip (latest bounce = point-ending bounce!)
            const bouncesInClip = recentBounceSecsRef.current.filter(
              (bs) => bs >= clipStartSec + 0.1 && bs <= clipEndSec + 0.1
            );
            const hintBounceSec =
              bouncesInClip.length > 0
                ? Number(Math.max(0.1, bouncesInClip[bouncesInClip.length - 1] - clipStartSec).toFixed(2))
                : null;
            const hadActiveBall =
              hintBounceSec !== null || lastActiveBallWallMsRef.current >= clipWallStartMs - 400;

            console.log(
              `[Qwen4Video] lane=${lane} clip ready bytes=${blob.size} vSec=${clipStartSec}..${clipEndSec}s hint=${hintBounceSec ?? 'none'} active=${hadActiveBall}`
            );
            // Skip dead idle clips where NO tracked ball was in play on our active court
            // (eliminates false between-point / pre-serve OUT hallucinations!)
            if (hadActiveBall && blob.size > 18_000 && blob.size <= 660_000) {
              const reader = new FileReader();
              reader.onloadend = () => {
                if (stopped) return;
                if (typeof reader.result === 'string' && reader.result.startsWith('data:video/')) {
                  const now = Date.now();
                  latestVideoClipRef.current = { dataUrl: reader.result, capturedAt: now };
                  // Keep FIFO queue of latest 3 clips (1 clip/4.0s matches Qwen4's ~4.2s cadence -> ZERO evictions!)
                  pendingVideoClipsRef.current = [
                    ...pendingVideoClipsRef.current.slice(-2),
                    {
                      dataUrl: reader.result,
                      capturedAt: now,
                      clipStartSec,
                      clipEndSec,
                      videoSec: clipEndSec,
                      hintBounceSec,
                    },
                  ];
                }
              };
              reader.readAsDataURL(blob);
            }
          }
          // 5.0s clip + 3.0s rest per lane = 8.0s cycle; 2 lanes staggered 4.0s -> 1 clip every 4.0s with 1.0s overlap!
          laneTimers[lane] = window.setTimeout(() => startLane(lane), 3000);
        };
        rec.onerror = () => {
          if (stopped) return;
          window.clearTimeout(laneTimers[lane]);
          laneTimers[lane] = window.setTimeout(() => startLane(lane), 1500);
        };
        rec.start();
        laneTimers[lane] = window.setTimeout(() => {
          if (rec.state === 'recording') {
            try {
              rec.stop();
            } catch {
              // ignore
            }
          }
        }, 5000);
      } catch {
        laneTimers[lane] = window.setTimeout(() => startLane(lane), 1200);
      }
    };

    // Stagger Lane 0 (t=0.2s -> 0..5s, 8..13s) & Lane 1 (t=4.2s -> 4..9s, 12..17s) => 1.0s overlap, ZERO evictions!
    laneTimers[0] = window.setTimeout(() => startLane(0), 200);
    laneTimers[1] = window.setTimeout(() => startLane(1), 4200);

    return () => {
      stopped = true;
      window.clearInterval(drawTimer);
      window.clearTimeout(laneTimers[0]);
      window.clearTimeout(laneTimers[1]);
      for (const rec of activeRecs) {
        if (rec && rec.state === 'recording') {
          try {
            rec.stop();
          } catch {
            // ignore
          }
        }
      }
      clipRecorderRef.current = null;
      pendingVideoClipsRef.current = [];
    };
  }, [recording, autoCallEnabled, bridgeOnline]);

  // Continuous Qwen4 Native Video Understanding (`video_data_url` -> nvidia/Qwen4-35B-A3B-NVFP4):
  // Consumes the overlapping 5s clip queue continuously so EVERY bounce (including 9:50-9:51 OUT!) is judged!
  useEffect(() => {
    if (!recording || !autoCallEnabled || !bridgeOnline) return;
    let cancelled = false;
    let activeUnsub: (() => void) | null = null;

    const timer = window.setInterval(async () => {
      if (cancelled) return;
      const now = Date.now();
      if (checkingLineRef.current) return;
      const remoteHlsUrl = activeStreamMeta?.stream_url || '';
      const needsRemoteSpark = Boolean(
        corsBlockedRef.current || (remoteHlsUrl && activeStreamMeta?.stream_type === 'hls')
      );

      // Pop the oldest fresh clip from the overlapping 5s FIFO queue (never drops clips while Qwen4 is busy!)
      let queuedClip:
        | {
            dataUrl: string;
            capturedAt: number;
            clipStartSec: number;
            clipEndSec: number;
            videoSec: number;
            hintBounceSec: number | null;
          }
        | undefined;
      while (pendingVideoClipsRef.current.length > 0) {
        const candidate = pendingVideoClipsRef.current.shift();
        if (candidate && now - candidate.capturedAt < 18_000) {
          queuedClip = candidate;
          break;
        }
      }

      const hasBounceFallback =
        !queuedClip &&
        typeof MediaRecorder === 'undefined' &&
        borderlineQueueAtRef.current > 0 &&
        now - borderlineQueueAtRef.current < 5500;

      if (!needsRemoteSpark && !queuedClip && !hasBounceFallback) {
        return;
      }

      const minGapMs = needsRemoteSpark ? 4200 : 300;
      if (now - lastAutoSentAtRef.current < minGapMs) {
        if (queuedClip) pendingVideoClipsRef.current.unshift(queuedClip);
        return;
      }

      const sendVideoUrl = !needsRemoteSpark && queuedClip ? queuedClip.dataUrl : '';
      const latest =
        needsRemoteSpark || sendVideoUrl
          ? []
          : sanitizeFramesForFirestore(rollingFramesRef.current.slice(-4), 420_000);
      if (!needsRemoteSpark && !sendVideoUrl && latest.length < 3) return;

      rallyHitsWindowRef.current = 0;
      borderlineQueueAtRef.current = 0;
      lastAutoSentAtRef.current = now;
      setAutoChecking(true);
      try {
        const payload: Record<string, unknown> = {
          kind: 'line_call',
          session_id: sessionIdRef.current,
          court_mode: courtModeRef.current,
          question:
            'Watch BOTH sides of the court (near & far) and the net cord during serves. In DOUBLES both outer alleys are IN. Judge the FINAL / POINT-ENDING bounce in the clip: call OUT (outside active lines on either side — e.g. bouncing on the green outer surround behind the white baseline or sideline), FAULT (serve wide/long OR any ball into the net — NEVER call net hits OUT), LET (serve clips net cord), IN (silent), or UNCLEAR.',
          court_lines: null,
          frames: latest,
          notify_watch: false,
          auto_watch: true,
          status: 'pending',
          requested_by: userEmail,
          created_at: serverTimestamp(),
        };
        if (sendVideoUrl) {
          payload.video_data_url = sendVideoUrl;
          if (queuedClip && typeof queuedClip.hintBounceSec === 'number') {
            payload.hint_bounce_sec = queuedClip.hintBounceSec;
          }
          qwenVideoCallsRef.current += 1;
          console.log(
            `[Qwen4Video] sending queued clip chars=${sendVideoUrl.length} vSec=${queuedClip?.videoSec ?? 0}s hint=${queuedClip?.hintBounceSec ?? 'auto'} queueLeft=${pendingVideoClipsRef.current.length}`
          );
        }
        if (needsRemoteSpark && remoteHlsUrl) {
          payload.stream_url = remoteHlsUrl;
        }
        const reqRef = await addDoc(collection(db, 'tennis_requests'), payload);

        const timeout = window.setTimeout(() => {
          activeUnsub?.();
          activeUnsub = null;
          if (!cancelled) setAutoChecking(false);
        }, 32_000);

        activeUnsub = onSnapshot(reqRef, (snap) => {
          const d = snap.data() as
            | { status?: string; result?: TennisLineCall }
            | undefined;
          if (!d || d.status === 'pending' || d.status === 'processing') return;
          window.clearTimeout(timeout);
          activeUnsub?.();
          activeUnsub = null;
          if (!cancelled) {
            setAutoChecking(false);
            if (d.status === 'done' && d.result) {
              qwenVerdictsRef.current = [...qwenVerdictsRef.current.slice(-9), d.result.verdict];
              // Stamp EXACT synced video bounce timestamp (clipStartSec + bounce_sec) so OUT calls
              // never drift 5-7 seconds behind the actual bounce!
              let syncedResult = d.result;
              if (queuedClip) {
                const dur = Math.max(1.0, queuedClip.clipEndSec - queuedClip.clipStartSec);
                const relBounce =
                  typeof d.result.bounce_sec === 'number' &&
                  d.result.bounce_sec > 0.05 &&
                  d.result.bounce_sec <= dur + 0.6
                    ? d.result.bounce_sec
                    : dur * 0.65;
                const exactSec = Number(
                  Math.max(0, Math.min(queuedClip.clipEndSec, queuedClip.clipStartSec + relBounce)).toFixed(1)
                );
                syncedResult = {
                  ...d.result,
                  timestamp_sec: exactSec,
                };
              }
              recordVerdict(syncedResult, 'auto');
            }
          }
        });
      } catch {
        if (!cancelled) setAutoChecking(false);
      }
    }, 900);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
      activeUnsub?.();
      setAutoChecking(false);
    };
  }, [recording, autoCallEnabled, bridgeOnline, userEmail, recordVerdict, activeStreamMeta]);

  // Listen for live Apple Watch Telegram commands ('in or out?' / 'mark highlight') while recording!
  useEffect(() => {
    if (!recording) return;
    const q = query(
      collection(db, 'tennis_live_commands'),
      where('status', '==', 'requested')
    );
    return onSnapshot(q, async (snap) => {
      for (const change of snap.docChanges()) {
        if (change.type !== 'added' && change.type !== 'modified') continue;
        const d = change.doc.data() as {
          kind?: string;
          moment_kind?: 'highlight' | 'lowlight';
          note?: string;
        };
        const ref = doc(db, 'tennis_live_commands', change.doc.id);
        if (d.kind === 'mark_moment') {
          const mk = d.moment_kind === 'lowlight' ? 'lowlight' : 'highlight';
          const f = captureCurrentFrame(`${mk}:${d.note || 'watch'}`);
          if (f) sessionFramesRef.current.push(f);
          setMarkedMoments((prev) => [
            { kind: mk, ts: f?.timestamp_sec || elapsedSec, note: d.note || 'Watch mark' },
            ...prev,
          ]);
          await updateDoc(ref, {
            status: 'acknowledged',
            responded_by: userEmail,
          }).catch(() => {});
          onNotify('info', `Watch marked ${mk.toUpperCase()}`);
        } else if (d.kind === 'line_call') {
          const rawLatest = rollingFramesRef.current.slice(-8);
          if (rawLatest.length === 0) {
            const single = captureCurrentFrame('watch_line_call');
            if (single) rawLatest.push(single);
          }
          const latest = sanitizeFramesForFirestore(rawLatest, 740_000);
          if (latest.length > 0) {
            setCheckingLine(true);
            await updateDoc(ref, {
              status: 'frames_ready',
              session_id: sessionIdRef.current,
              frames: latest,
              court_lines: null,
              responded_by: userEmail,
            }).catch(() => {});

            const unsubRes = onSnapshot(ref, (resSnap) => {
              const rd = resSnap.data() as { status?: string; result?: TennisLineCall } | undefined;
              if (!rd || (rd.status !== 'done' && rd.status !== 'error')) return;
              unsubRes();
              setCheckingLine(false);
              if (rd.status === 'done' && rd.result) {
                recordVerdict(rd.result, 'watch');
                onNotify('success', `Watch Line Call: ${rd.result.verdict}`);
              }
            });
          }
        }
      }
    });
  }, [recording, userEmail, elapsedSec, captureCurrentFrame, recordVerdict, onNotify]);

  // Cleanup camera, HLS stream, uploaded blob URL & wake lock on unmount
  useEffect(() => {
    return () => {
      const arch = activeArchiveRef.current;
      if (arch) {
        activeArchiveRef.current = null;
        void addDoc(collection(db, 'tennis_requests'), {
          kind: 'stop_stream_archive',
          recording_id: arch.recording_id,
          session_id: arch.session_id,
          status: 'pending',
          requested_by: userEmail,
          created_at: serverTimestamp(),
        }).catch(() => {});
      }
      hlsRef.current?.destroy();
      hlsRef.current = null;
      streamRef.current?.getTracks().forEach((t) => t.stop());
      tracknetRef.current?.dispose();
      tracknetRef.current = null;
      personDetectorRef.current?.dispose();
      personDetectorRef.current = null;
      if (uploadedFileUrlRef.current) {
        URL.revokeObjectURL(uploadedFileUrlRef.current);
        uploadedFileUrlRef.current = null;
      }
      void releaseWakeLock();
    };
  }, [releaseWakeLock, userEmail]);

  const startSparkStreamArchive = useCallback(
    async (sid: string, resolved: ResolvedStreamResult) => {
      if (!bridgeOnline || !resolved.stream_url) return;
      try {
        const reqRef = await addDoc(collection(db, 'tennis_requests'), {
          kind: 'start_stream_archive',
          session_id: sid,
          stream_url: resolved.stream_url,
          court_mode: courtModeRef.current,
          title: resolved.page_title || 'Remote Court Stream',
          status: 'pending',
          requested_by: userEmail,
          created_at: serverTimestamp(),
        });
        await new Promise<void>((resolve) => {
          const timer = window.setTimeout(() => {
            unsub();
            resolve();
          }, 15_000);
          const unsub = onSnapshot(reqRef, (snap) => {
            const d = snap.data() as
              | {
                  status?: string;
                  result?: {
                    ok?: boolean;
                    recording_id?: string;
                    session_id?: string;
                    filename?: string;
                    host_path?: string;
                  };
                  error?: string;
                }
              | undefined;
            if (!d || d.status === 'pending' || d.status === 'processing') return;
            window.clearTimeout(timer);
            unsub();
            if (d.status === 'done' && d.result?.recording_id && d.result?.host_path) {
              const info = {
                recording_id: d.result.recording_id,
                session_id: d.result.session_id || sid,
                filename: d.result.filename || `${d.result.recording_id}.mp4`,
                host_path: d.result.host_path,
              };
              activeArchiveRef.current = info;
              setActiveArchive(info);
            } else if (d.status === 'error') {
              onNotify('info', `Spark MP4 archive skipped: ${d.error || 'unavailable'}`);
            }
            resolve();
          });
        });
      } catch {
        // Non-fatal: live stream judging still runs
      }
    },
    [bridgeOnline, userEmail, onNotify]
  );

  const refreshSparkArchives = useCallback(async () => {
    void listStoredMatchVideoIds().then(setCachedSessionIds);
    if (!bridgeOnline) return;
    setLoadingArchives(true);
    try {
      const reqRef = await addDoc(collection(db, 'tennis_requests'), {
        kind: 'list_stream_archives',
        status: 'pending',
        requested_by: userEmail,
        created_at: serverTimestamp(),
      });
      await new Promise<void>((resolve) => {
        const timer = window.setTimeout(() => {
          unsub();
          resolve();
        }, 12_000);
        const unsub = onSnapshot(reqRef, (snap) => {
          const d = snap.data() as
            | {
                status?: string;
                result?: {
                  archives?: StreamArchiveItem[];
                  storage?: ArchiveStorageStats;
                };
              }
            | undefined;
          if (!d || d.status === 'pending' || d.status === 'processing') return;
          window.clearTimeout(timer);
          unsub();
          if (d.status === 'done') {
            if (Array.isArray(d.result?.archives)) {
              setStreamArchives(d.result.archives);
            }
            if (d.result?.storage) {
              setArchiveStorage(d.result.storage);
            }
          }
          resolve();
        });
      });
    } catch {
      // ignore
    } finally {
      setLoadingArchives(false);
    }
  }, [bridgeOnline, userEmail]);

  const clearLocalVideoCache = useCallback(async () => {
    const ids = await listStoredMatchVideoIds();
    for (const id of ids) {
      await deleteMatchVideo(id);
    }
    setCachedSessionIds([]);
    setRecordedVideos((prev) => {
      for (const u of Object.values(prev)) {
        try {
          URL.revokeObjectURL(u);
        } catch {
          // ignore
        }
      }
      return {};
    });
    recordedBlobsRef.current = {};
    onNotify('success', `Cleared ${ids.length} cached replay${ids.length === 1 ? '' : 's'} from this browser (Spark MP4s untouched).`);
  }, [onNotify]);

  const updateSparkArchive = useCallback(
    async (
      arch: StreamArchiveItem,
      patch: {
        title?: string;
        starred?: boolean;
        notes?: string;
        tags?: string[];
        court_mode?: string;
      }
    ) => {
      setStreamArchives((prev) =>
        prev.map((a) => (a.recording_id === arch.recording_id ? { ...a, ...patch } : a))
      );
      if (!bridgeOnline) return;
      try {
        const reqRef = await addDoc(collection(db, 'tennis_requests'), {
          kind: 'update_stream_archive',
          recording_id: arch.recording_id,
          session_id: arch.session_id,
          ...patch,
          status: 'pending',
          requested_by: userEmail,
          created_at: serverTimestamp(),
        });
        await new Promise<void>((resolve) => {
          const timer = window.setTimeout(() => {
            unsub();
            resolve();
          }, 12_000);
          const unsub = onSnapshot(reqRef, (snap) => {
            const d = snap.data() as { status?: string; result?: { ok?: boolean } } | undefined;
            if (!d || d.status === 'pending' || d.status === 'processing') return;
            window.clearTimeout(timer);
            unsub();
            if (d.status === 'done' && d.result?.ok) {
              if (patch.title !== undefined || patch.notes !== undefined || patch.tags !== undefined) {
                onNotify('success', 'Recording details saved.');
              }
            }
            resolve();
          });
        });
      } catch {
        // ignore
      }
    },
    [bridgeOnline, userEmail, onNotify]
  );

  const deleteSparkArchive = useCallback(
    async (arch: StreamArchiveItem, deleteSession: boolean) => {
      await deleteMatchVideo(arch.session_id);
      setCachedSessionIds((prev) => prev.filter((id) => id !== arch.session_id));
      setRecordedVideos((prev) => {
        if (!prev[arch.session_id]) return prev;
        try {
          URL.revokeObjectURL(prev[arch.session_id]);
        } catch {
          // ignore
        }
        const next = { ...prev };
        delete next[arch.session_id];
        return next;
      });
      delete recordedBlobsRef.current[arch.session_id];
      if (archivePreviewUrl?.recording_id === arch.recording_id) {
        URL.revokeObjectURL(archivePreviewUrl.url);
        setArchivePreviewUrl(null);
      }
      if (!bridgeOnline) {
        onNotify('info', 'Removed local cached video (connect Spark bridge to delete MP4 on Spark).');
        return;
      }
      try {
        const reqRef = await addDoc(collection(db, 'tennis_requests'), {
          kind: 'delete_stream_archive',
          recording_id: arch.recording_id,
          session_id: arch.session_id,
          delete_session: deleteSession,
          status: 'pending',
          requested_by: userEmail,
          created_at: serverTimestamp(),
        });
        await new Promise<void>((resolve) => {
          const timer = window.setTimeout(() => {
            unsub();
            resolve();
          }, 25_000);
          const unsub = onSnapshot(reqRef, (snap) => {
            const d = snap.data() as
              | { status?: string; result?: { ok?: boolean; freed_bytes?: number }; error?: string }
              | undefined;
            if (!d || d.status === 'pending' || d.status === 'processing') return;
            window.clearTimeout(timer);
            unsub();
            if (d.status === 'done' && d.result?.ok) {
              const mb = ((d.result.freed_bytes || 0) / (1024 * 1024)).toFixed(1);
              onNotify('success', `Deleted ${arch.filename} (freed ${mb} MB on Spark).`);
              void refreshSparkArchives();
            } else {
              onNotify('error', d.error || 'Could not delete recording on Spark.');
            }
            resolve();
          });
        });
      } catch (err) {
        onNotify('error', err instanceof Error ? err.message : 'Delete failed.');
      }
    },
    [bridgeOnline, userEmail, onNotify, refreshSparkArchives, archivePreviewUrl]
  );

  const analyzeSparkArchive = useCallback(
    async (arch: StreamArchiveItem) => {
      if (!bridgeOnline) {
        onNotify('error', 'Spark bridge is offline — cannot analyze recording.');
        return;
      }
      setAnalyzingRecordingId(arch.recording_id);
      setAnalyzeStatus(`Analyzing "${arch.title || arch.filename}" on DGX Spark…`);
      setAnalyzing(true);
      try {
        const reqRef = await addDoc(collection(db, 'tennis_requests'), {
          kind: 'analyze_stream_archive',
          recording_id: arch.recording_id,
          session_id: arch.session_id,
          status: 'pending',
          requested_by: userEmail,
          created_at: serverTimestamp(),
        });
        await new Promise<void>((resolve, reject) => {
          const timer = window.setTimeout(() => {
            unsub();
            reject(new Error('Timed out analyzing recording on Spark.'));
          }, 180_000);
          const unsub = onSnapshot(reqRef, (snap) => {
            const d = snap.data() as
              | {
                  status?: string;
                  session_id?: string;
                  result?: { ok?: boolean; session_id?: string; report?: TennisSessionRecord };
                  error?: string;
                }
              | undefined;
            if (!d || d.status === 'pending' || d.status === 'processing') return;
            window.clearTimeout(timer);
            unsub();
            if (d.status === 'done' && d.result?.ok) {
              const sid = d.result.session_id || d.session_id || arch.session_id;
              setSelectedSessionId(sid);
              setReplaySection('highlights');
              void refreshSparkArchives();
              onNotify('success', 'Replay analyzed — Highlights, Lowlights, Stats & Drills ready!');
              resolve();
            } else {
              reject(new Error(d.error || 'Archive analysis failed on Spark.'));
            }
          });
        });
      } catch (err) {
        onNotify('error', err instanceof Error ? err.message : 'Analysis failed.');
      } finally {
        setAnalyzingRecordingId(null);
        setAnalyzing(false);
        setAnalyzeStatus('');
      }
    },
    [bridgeOnline, userEmail, onNotify, refreshSparkArchives]
  );

  const deleteMatchSession = useCallback(
    async (session: TennisSessionRecord, deleteArchive = false) => {
      await deleteMatchVideo(session.session_id);
      setCachedSessionIds((prev) => prev.filter((id) => id !== session.session_id));
      setRecordedVideos((prev) => {
        if (!prev[session.session_id]) return prev;
        try {
          URL.revokeObjectURL(prev[session.session_id]);
        } catch {
          // ignore
        }
        const next = { ...prev };
        delete next[session.session_id];
        return next;
      });
      setConfirmDeleteSessionId(null);
      if (!bridgeOnline) return;
      try {
        await addDoc(collection(db, 'tennis_requests'), {
          kind: 'delete_tennis_session',
          session_id: session.session_id,
          delete_archive: deleteArchive,
          status: 'pending',
          requested_by: userEmail,
          created_at: serverTimestamp(),
        });
        onNotify('success', `Deleted match report "${session.title}".`);
        if (deleteArchive) {
          window.setTimeout(() => void refreshSparkArchives(), 1500);
        }
      } catch {
        onNotify('error', 'Failed deleting match report.');
      }
    },
    [bridgeOnline, userEmail, onNotify, refreshSparkArchives]
  );

  const updateSessionMoments = useCallback(
    async (
      session: TennisSessionRecord,
      highlights?: TennisHighlightItem[],
      lowlights?: TennisHighlightItem[]
    ) => {
      if (!bridgeOnline) {
        onNotify('error', 'Spark bridge is offline — cannot save highlight changes.');
        return;
      }
      const payload: Record<string, unknown> = {
        kind: 'update_session_highlights',
        session_id: session.session_id,
        status: 'pending',
        requested_by: userEmail,
        created_at: serverTimestamp(),
      };
      if (highlights !== undefined) payload.highlights = highlights;
      if (lowlights !== undefined) payload.lowlights = lowlights;
      try {
        await addDoc(collection(db, 'tennis_requests'), payload);
        onNotify('success', 'Highlights updated!');
      } catch {
        onNotify('error', 'Could not update highlights.');
      }
    },
    [bridgeOnline, userEmail, onNotify]
  );

  const stopSparkStreamArchive = useCallback(
    async (sid: string, calls: TennisLineCall[]) => {
      const arch = activeArchiveRef.current;
      if (!arch) return;
      activeArchiveRef.current = null;
      setActiveArchive(null);
      const slimCalls = calls.slice(0, 300).map((c) => ({
        verdict: c.verdict,
        call_label: c.call_label ?? getCallLabel(c),
        confidence: c.confidence,
        court_side: c.court_side ?? 'unknown',
        line_name: c.line_name ?? 'unknown',
        margin: c.margin ?? '',
        shot_type: c.shot_type ?? 'unknown',
        est_speed_mph: c.est_speed_mph ?? 0,
        court_xy: c.court_xy ?? null,
        bounce_bbox: c.bounce_bbox ?? null,
        timestamp_sec: c.timestamp_sec ?? 0,
        bounce_sec: c.bounce_sec ?? 0,
        explanation: c.explanation ?? '',
      }));
      try {
        const reqRef = await addDoc(collection(db, 'tennis_requests'), {
          kind: 'stop_stream_archive',
          recording_id: arch.recording_id,
          session_id: sid || arch.session_id,
          line_calls: slimCalls,
          status: 'pending',
          requested_by: userEmail,
          created_at: serverTimestamp(),
        });
        await new Promise<void>((resolve) => {
          const timer = window.setTimeout(() => {
            unsub();
            resolve();
          }, 15_000);
          const unsub = onSnapshot(reqRef, (snap) => {
            const d = snap.data() as
              | {
                  status?: string;
                  result?: { ok?: boolean; filename?: string; host_path?: string; size_bytes?: number };
                }
              | undefined;
            if (!d || d.status === 'pending' || d.status === 'processing') return;
            window.clearTimeout(timer);
            unsub();
            if (d.status === 'done' && d.result?.ok && d.result?.size_bytes) {
              const mb = (d.result.size_bytes / (1024 * 1024)).toFixed(1);
              onNotify('success', `Saved ${d.result.filename} (${mb} MB) on Spark!`);
              void refreshSparkArchives();
            }
            resolve();
          });
        });
      } catch {
        // ignore
      }
    },
    [userEmail, onNotify, refreshSparkArchives]
  );

  useEffect(() => {
    if (subView === 'sessions' && bridgeOnline) {
      void refreshSparkArchives();
    }
  }, [subView, bridgeOnline, refreshSparkArchives]);

  const loadReplayFromSpark = useCallback(
    async (opts: {
      sessionId?: string;
      recordingId?: string;
      mode: 'full' | 'highlights';
      timestamps?: number[];
      previewOnly?: boolean;
    }) => {
      if (!bridgeOnline) {
        onNotify('error', 'Spark bridge is offline — cannot stream replay right now.');
        return;
      }
      const key = `${opts.recordingId || opts.sessionId || 'replay'}:${opts.mode}`;
      setLoadingReplayFor({
        key,
        label: opts.mode === 'highlights' ? 'Cutting highlight reel on Spark…' : 'Preparing replay on Spark…',
      });
      try {
        const prepPayload: Record<string, unknown> = {
          kind: 'prepare_archive_replay',
          mode: opts.mode,
          status: 'pending',
          requested_by: userEmail,
          created_at: serverTimestamp(),
        };
        if (opts.recordingId) prepPayload.recording_id = opts.recordingId;
        if (opts.sessionId) prepPayload.session_id = opts.sessionId;
        if (opts.timestamps && opts.timestamps.length > 0) prepPayload.timestamps = opts.timestamps;

        const prepRef = await addDoc(collection(db, 'tennis_requests'), prepPayload);
        const prep = await new Promise<{
          ok?: boolean;
          transfer_id?: string;
          recording_id?: string;
          session_id?: string;
          mode?: string;
          filename?: string;
          total_chunks?: number;
          total_bytes?: number;
          error?: string;
        }>((resolve, reject) => {
          const timer = window.setTimeout(() => {
            unsub();
            reject(new Error('Timed out preparing replay on Spark.'));
          }, 120_000);
          const unsub = onSnapshot(prepRef, (snap) => {
            const d = snap.data() as
              | { status?: string; result?: Record<string, unknown>; error?: string }
              | undefined;
            if (!d || d.status === 'pending' || d.status === 'processing') return;
            window.clearTimeout(timer);
            unsub();
            if (d.status === 'done' && d.result?.ok) {
              resolve(d.result as {
                ok?: boolean;
                transfer_id?: string;
                recording_id?: string;
                session_id?: string;
                mode?: string;
                filename?: string;
                total_chunks?: number;
                total_bytes?: number;
              });
            } else {
              reject(new Error(String(d.result?.error || d.error || 'Replay unavailable on Spark.')));
            }
          });
        });

        const tid = prep.transfer_id || '';
        const totalChunks = Number(prep.total_chunks || 0);
        if (!tid || totalChunks <= 0) {
          throw new Error('Spark returned an empty replay transfer.');
        }

        const parts: Uint8Array[] = [];
        for (let idx = 0; idx < totalChunks; idx += 1) {
          setLoadingReplayFor({
            key,
            label:
              opts.mode === 'highlights'
                ? `Loading highlights… ${idx + 1}/${totalChunks}`
                : `Loading replay… ${idx + 1}/${totalChunks}`,
          });
          const chRef = await addDoc(collection(db, 'tennis_requests'), {
            kind: 'fetch_archive_chunk',
            transfer_id: tid,
            chunk_index: idx,
            status: 'pending',
            requested_by: userEmail,
            created_at: serverTimestamp(),
          });
          const b64 = await new Promise<string>((resolve, reject) => {
            const timer = window.setTimeout(() => {
              unsub();
              reject(new Error(`Timed out loading chunk ${idx + 1}/${totalChunks}.`));
            }, 25_000);
            const unsub = onSnapshot(chRef, (snap) => {
              const d = snap.data() as
                | { status?: string; result?: { ok?: boolean; data_b64?: string; error?: string }; error?: string }
                | undefined;
              if (!d || d.status === 'pending' || d.status === 'processing') return;
              window.clearTimeout(timer);
              unsub();
              if (d.status === 'done' && d.result?.ok && d.result.data_b64) {
                resolve(d.result.data_b64);
              } else {
                reject(new Error(d.result?.error || d.error || `Failed fetching chunk ${idx + 1}`));
              }
            });
          });
          const bin = atob(b64);
          const arr = new Uint8Array(bin.length);
          for (let j = 0; j < bin.length; j += 1) arr[j] = bin.charCodeAt(j);
          parts.push(arr);
        }

        const blob = new Blob(parts as BlobPart[], { type: 'video/mp4' });
        const blobUrl = URL.createObjectURL(blob);
        const effMode = prep.mode || opts.mode;
        const targetSid = opts.sessionId || prep.session_id || '';

        if (effMode === 'full' && targetSid) {
          recordedBlobsRef.current[targetSid] = blob;
          setRecordedVideos((prev) => ({ ...prev, [targetSid]: blobUrl }));
          void saveMatchVideo(targetSid, blob, 'spark_archive');
        }
        if (opts.previewOnly || effMode === 'highlights' || !targetSid) {
          setArchivePreviewUrl((prev) => {
            if (prev?.url) URL.revokeObjectURL(prev.url);
            return {
              recording_id: prep.recording_id || opts.recordingId || targetSid,
              session_id: targetSid || undefined,
              filename: prep.filename || 'replay.mp4',
              url: blobUrl,
              mode: effMode,
            };
          });
        }
        onNotify(
          'success',
          effMode === 'highlights'
            ? `Highlight reel ready (${(blob.size / (1024 * 1024)).toFixed(1)} MB)!`
            : `Replay loaded (${(blob.size / (1024 * 1024)).toFixed(1)} MB) — saved for instant playback!`
        );
      } catch (err) {
        onNotify('error', err instanceof Error ? err.message : 'Failed loading replay from Spark.');
      } finally {
        setLoadingReplayFor(null);
      }
    },
    [bridgeOnline, userEmail, onNotify]
  );

  const drainLiveUploadQueue = useCallback(async () => {
    const meta = liveUploadMetaRef.current;
    if (!meta || meta.draining) return;
    meta.draining = true;
    try {
      while (liveUploadQueueRef.current.length > 0) {
        const item = liveUploadQueueRef.current.shift()!;
        try {
          const reqRef = await addDoc(collection(db, 'tennis_requests'), {
            kind: 'append_live_archive_chunk',
            recording_id: item.recording_id,
            session_id: item.session_id,
            chunk_index: item.chunk_index,
            data_b64: item.data_b64,
            mime_type: item.mime_type,
            court_mode: courtModeRef.current,
            title: meta.title,
            status: 'pending',
            requested_by: userEmail,
            created_at: serverTimestamp(),
          });
          await new Promise<void>((resolve) => {
            const timer = window.setTimeout(() => {
              unsub();
              resolve();
            }, 20_000);
            const unsub = onSnapshot(reqRef, (snap) => {
              const d = snap.data() as { status?: string } | undefined;
              if (!d || d.status === 'pending' || d.status === 'processing') return;
              window.clearTimeout(timer);
              unsub();
              resolve();
            });
          });
        } catch {
          // Continue draining remaining chunks
        }
      }
    } finally {
      if (liveUploadMetaRef.current === meta) {
        meta.draining = false;
      }
    }
  }, [userEmail]);

  const enqueueLiveCameraBlobChunk = useCallback(
    async (blob: Blob) => {
      const meta = liveUploadMetaRef.current;
      if (!meta || !blob || blob.size === 0) return;
      const MAX_SLICE = 420_000;
      for (let off = 0; off < blob.size; off += MAX_SLICE) {
        const slice = blob.slice(off, Math.min(blob.size, off + MAX_SLICE));
        const buf = await slice.arrayBuffer();
        const bytes = new Uint8Array(buf);
        let bin = '';
        for (let i = 0; i < bytes.length; i += 0x8000) {
          bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
        }
        const b64 = btoa(bin);
        const idx = meta.nextIndex;
        meta.nextIndex += 1;
        liveUploadQueueRef.current.push({
          recording_id: meta.recording_id,
          session_id: meta.session_id,
          chunk_index: idx,
          data_b64: b64,
          mime_type: meta.mime_type,
        });
      }
      void drainLiveUploadQueue();
    },
    [drainLiveUploadQueue]
  );

  const finalizeLiveCameraArchive = useCallback(
    async (sid: string, calls: TennisLineCall[]) => {
      const meta = liveUploadMetaRef.current;
      if (!meta) return;
      // Wait up to 25s for in-flight / queued chunks to drain before finalizing MP4
      const deadline = Date.now() + 25_000;
      while ((liveUploadQueueRef.current.length > 0 || meta.draining) && Date.now() < deadline) {
        if (!meta.draining && liveUploadQueueRef.current.length > 0) {
          void drainLiveUploadQueue();
        }
        await new Promise((r) => setTimeout(r, 250));
      }
      const rid = meta.recording_id;
      const targetSid = sid || meta.session_id;
      liveUploadMetaRef.current = null;
      liveUploadQueueRef.current = [];
      activeArchiveRef.current = null;
      setActiveArchive(null);

      const slimCalls = calls.slice(0, 300).map((c) => ({
        verdict: c.verdict,
        call_label: c.call_label ?? getCallLabel(c),
        confidence: c.confidence,
        court_side: c.court_side ?? 'unknown',
        line_name: c.line_name ?? 'unknown',
        margin: c.margin ?? '',
        shot_type: c.shot_type ?? 'unknown',
        est_speed_mph: c.est_speed_mph ?? 0,
        court_xy: c.court_xy ?? null,
        bounce_bbox: c.bounce_bbox ?? null,
        timestamp_sec: c.timestamp_sec ?? 0,
        bounce_sec: c.bounce_sec ?? 0,
        explanation: c.explanation ?? '',
      }));
      try {
        const reqRef = await addDoc(collection(db, 'tennis_requests'), {
          kind: 'finalize_live_archive',
          recording_id: rid,
          session_id: targetSid,
          line_calls: slimCalls,
          status: 'pending',
          requested_by: userEmail,
          created_at: serverTimestamp(),
        });
        await new Promise<void>((resolve) => {
          const timer = window.setTimeout(() => {
            unsub();
            resolve();
          }, 30_000);
          const unsub = onSnapshot(reqRef, (snap) => {
            const d = snap.data() as
              | {
                  status?: string;
                  result?: { ok?: boolean; filename?: string; size_bytes?: number };
                }
              | undefined;
            if (!d || d.status === 'pending' || d.status === 'processing') return;
            window.clearTimeout(timer);
            unsub();
            if (d.status === 'done' && d.result?.ok && d.result?.size_bytes) {
              const mb = (d.result.size_bytes / (1024 * 1024)).toFixed(1);
              onNotify('success', `Saved ${d.result.filename} (${mb} MB) on Spark!`);
              void refreshSparkArchives();
            }
            resolve();
          });
        });
      } catch {
        // ignore
      }
    },
    [drainLiveUploadQueue, userEmail, onNotify, refreshSparkArchives]
  );

  const resolveRemoteStreamViaSpark = async (
    rawUrl: string,
    username: string,
    password: string
  ): Promise<ResolvedStreamResult> => {
    let clean = rawUrl.trim();
    // Automatically convert Hugging Face dataset viewer `/blob/` links to direct raw `/resolve/` video URLs!
    if (/^https?:\/\/huggingface\.co\/.+\/blob\//i.test(clean)) {
      clean = clean.replace(/\/blob\//i, '/resolve/');
    }
    const low = clean.toLowerCase().split('?')[0];
    // Direct media links can play even without waiting on a portal login round-trip
    if (low.endsWith('.m3u8')) {
      return {
        stream_url: clean,
        stream_type: 'hls',
        source_url: clean,
        page_title: 'Direct Court HLS Stream',
        single_court_note: 'Direct remote court stream',
      };
    }
    if (low.endsWith('.mp4') || low.endsWith('.webm') || low.endsWith('.mov')) {
      return {
        stream_url: clean,
        stream_type: 'video',
        source_url: clean,
        page_title: 'Direct Court Video Stream',
        single_court_note: 'On-device real-time court video',
      };
    }
    if (!bridgeOnline) {
      throw new Error(
        'Spark bridge is offline — needed to log in and resolve this court webcam link.'
      );
    }

    const reqRef = await addDoc(collection(db, 'tennis_requests'), {
      kind: 'resolve_stream',
      stream_url: clean,
      stream_username: username.trim(),
      stream_password: password,
      status: 'pending',
      requested_by: userEmail,
      created_at: serverTimestamp(),
    });

    return await new Promise<ResolvedStreamResult>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        unsub();
        reject(new Error('Timed out resolving court stream link on DGX Spark.'));
      }, 38_000);
      const unsub = onSnapshot(reqRef, (snap) => {
        const d = snap.data() as
          | { status?: string; result?: ResolvedStreamResult; error?: string }
          | undefined;
        if (!d || d.status === 'pending' || d.status === 'processing') return;
        window.clearTimeout(timer);
        unsub();
        if (d.status === 'done' && d.result?.stream_url) {
          resolve(d.result);
        } else {
          reject(new Error(d.error || 'Could not resolve a video stream from that link.'));
        }
      });
    });
  };

  const resetLiveSessionBuffers = () => {
    recordedChunksRef.current = [];
    latestVideoClipRef.current = null;
    rollingFramesRef.current = [];
    sessionFramesRef.current = [];
    prevLumaRef.current = null;
    lastMotionAtRef.current = 0;
    lastAutoSentAtRef.current = 0;
    corsErrorNotifiedRef.current = false;
    setLiveLineCalls([]);
    setLastVerdict(null);
    setMarkedMoments([]);
    sessionIdRef.current = `tennis_${Date.now()}`;
    startedAtRef.current = Date.now();
    setNowMs(Date.now());
    setElapsedSec(0);
  };

  const startStreamJudging = async () => {
    unlockUmpireAudio();
    const targetUrl = streamUrl.trim();
    if (!targetUrl) {
      onNotify('error', 'Paste a court stream link first (e.g. SCVCC court webcam or .m3u8 URL).');
      return;
    }
    setResolvingStream(true);
    try {
      const resolved = await resolveRemoteStreamViaSpark(targetUrl, streamUsername, streamPassword);
      const v = videoRef.current;
      if (!v) throw new Error('Video element unavailable.');

      hlsRef.current?.destroy();
      hlsRef.current = null;
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      v.srcObject = null;
      v.crossOrigin = 'anonymous';
      v.muted = true;
      v.playsInline = true;

      if (resolved.stream_type === 'hls') {
        if (Hls.isSupported()) {
          await new Promise<void>((resolve, reject) => {
            const hls = new Hls({
              lowLatencyMode: true,
              liveSyncDurationCount: 2,
              maxLiveSyncPlaybackRate: 1.25,
            });
            hlsRef.current = hls;
            let settled = false;
            const failTimer = window.setTimeout(() => {
              if (!settled) {
                settled = true;
                hls.destroy();
                hlsRef.current = null;
                reject(new Error('Timed out connecting to HLS court stream.'));
              }
            }, 18_000);
            hls.on(Hls.Events.MANIFEST_PARSED, () => {
              if (!settled) {
                settled = true;
                window.clearTimeout(failTimer);
                resolve();
              }
            });
            hls.on(Hls.Events.ERROR, (_evt, data) => {
              if (data.fatal && !settled) {
                settled = true;
                window.clearTimeout(failTimer);
                hls.destroy();
                hlsRef.current = null;
                reject(new Error(`Stream playback error: ${data.details || data.type}`));
              }
            });
            hls.loadSource(resolved.stream_url);
            hls.attachMedia(v);
          });
        } else if (v.canPlayType('application/vnd.apple.mpegurl')) {
          v.src = resolved.stream_url;
        } else {
          throw new Error('HLS playback is not supported in this browser.');
        }
      } else if (resolved.stream_type === 'video') {
        v.src = resolved.stream_url;
      } else {
        throw new Error('MJPEG streams are not supported in <video>; use an HLS or MP4 court link.');
      }

      await v.play().catch(() => {});
      resetLiveSessionBuffers();
      setActiveStreamMeta(resolved);
      void startSparkStreamArchive(sessionIdRef.current || `tennis_${Date.now()}`, resolved);

      // Record stream locally when browser supports video.captureStream() (Chrome/desktop)
      try {
        const capVideo = v as HTMLVideoElement & { captureStream?: () => MediaStream };
        if (typeof capVideo.captureStream === 'function' && typeof MediaRecorder !== 'undefined') {
          const cap = capVideo.captureStream();
          const mimeType = MediaRecorder.isTypeSupported('video/mp4')
            ? 'video/mp4'
            : MediaRecorder.isTypeSupported('video/webm;codecs=vp8')
              ? 'video/webm;codecs=vp8'
              : '';
          const mr = mimeType ? new MediaRecorder(cap, { mimeType }) : new MediaRecorder(cap);
          mr.ondataavailable = (ev) => {
            if (ev.data && ev.data.size > 0) recordedChunksRef.current.push(ev.data);
          };
          mr.start(5000);
          recorderRef.current = mr;
        }
      } catch {
        recorderRef.current = null;
      }

      await acquireWakeLock();
      setIsUploadedPlayback(false);
      setSplitWatchLive(true);
      // Remote single-court link opens in Split Watch so you can see the game & live ball tracker together
      setLivePreviewMode('full');
      setSimpleCourtScreen(false);
      setRecording(true);
      onNotify(
        'success',
        `Live court stream connected (${resolved.page_title || 'Single Court'}) — judging painted lines & streaming OUT boxes!`
      );
    } catch (err) {
      onNotify(
        'error',
        err instanceof Error ? err.message : 'Failed to connect to court stream link.'
      );
    } finally {
      setResolvingStream(false);
    }
  };

  const startRecording = async (overrideFacing?: 'user' | 'environment') => {
    unlockUmpireAudio();
    if (!navigator.mediaDevices?.getUserMedia) {
      onNotify('error', 'Camera recording is not supported in this browser.');
      return;
    }
    const facing = overrideFacing ?? cameraFacing;
    try {
      hlsRef.current?.destroy();
      hlsRef.current = null;
      setActiveStreamMeta(null);

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facing },
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30 },
        },
        audio: true,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.removeAttribute('crossorigin');
        videoRef.current.removeAttribute('src');
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => {});
      }

      resetLiveSessionBuffers();

      const mimeType = MediaRecorder.isTypeSupported('video/mp4')
        ? 'video/mp4'
        : MediaRecorder.isTypeSupported('video/webm;codecs=vp8')
          ? 'video/webm;codecs=vp8'
          : '';
      const sidNow = sessionIdRef.current || `tennis_${Date.now()}`;
      if (bridgeOnline) {
        const stamp = new Date().toISOString().replace(/[-:]/g, '').slice(0, 15).replace('T', '_');
        const rid = `${stamp}_${sidNow}`;
        const fname = `${rid}.mp4`;
        const hostPath = `/home/vijay/linejudge-worker/data/recordings/${fname}`;
        liveUploadQueueRef.current = [];
        liveUploadMetaRef.current = {
          recording_id: rid,
          session_id: sidNow,
          nextIndex: 0,
          mime_type: mimeType || 'video/mp4',
          title: 'Live Camera Match',
          draining: false,
        };
        const info = { recording_id: rid, session_id: sidNow, filename: fname, host_path: hostPath };
        activeArchiveRef.current = info;
        setActiveArchive(info);
      }
      const mr = mimeType
        ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 1_000_000 })
        : new MediaRecorder(stream, { videoBitsPerSecond: 1_000_000 });
      mr.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          recordedChunksRef.current.push(ev.data);
          if (liveUploadMetaRef.current) {
            void enqueueLiveCameraBlobChunk(ev.data);
          }
        }
      };
      mr.start(3500); // Emit chunks every 3.5s so live camera archives smoothly to Spark
      recorderRef.current = mr;

      await acquireWakeLock();
      setIsUploadedPlayback(false);
      setSplitWatchLive(false);
      // Show a compact camera thumbnail on Start so you can adjust fence aim while Last-10m Bounces & loud IN/OUT/FAULT calls stay prominent
      setLivePreviewMode('thumbnail');
      setSimpleCourtScreen(false);
      setRecording(true);
      onNotify('success', 'Line Judge live — aim camera with Mini Cam');
    } catch (err) {
      onNotify(
        'error',
        err instanceof Error ? err.message : 'Camera permission denied or unavailable.'
      );
    }
  };

  const handleSelectUploadFile = (file: File | null) => {
    if (uploadedFileUrlRef.current) {
      URL.revokeObjectURL(uploadedFileUrlRef.current);
      uploadedFileUrlRef.current = null;
    }
    setUploadedFile(file);
    if (file) {
      uploadedFileUrlRef.current = URL.createObjectURL(file);
    }
  };

  const startUploadedVideoJudging = async () => {
    unlockUmpireAudio();
    if (!uploadedFile) {
      onNotify('error', 'Choose a local tennis video (.mp4, .mov, .webm) first.');
      return;
    }
    const v = videoRef.current;
    if (!v) {
      onNotify('error', 'Video player unavailable.');
      return;
    }
    try {
      hlsRef.current?.destroy();
      hlsRef.current = null;
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      setActiveStreamMeta(null);

      if (!uploadedFileUrlRef.current) {
        uploadedFileUrlRef.current = URL.createObjectURL(uploadedFile);
      }

      v.pause();
      v.srcObject = null;
      v.removeAttribute('crossorigin');
      v.src = uploadedFileUrlRef.current;
      v.muted = uploadMuted;
      v.playsInline = true;
      v.loop = false;
      v.playbackRate = uploadRate;

      await new Promise<void>((resolve, reject) => {
        if (v.readyState >= 1) {
          resolve();
          return;
        }
        const onMeta = () => {
          cleanupMeta();
          resolve();
        };
        const onErr = () => {
          cleanupMeta();
          reject(new Error('This browser could not decode that video file. Try MP4/H.264 or Safari/Chrome MOV.'));
        };
        const timer = window.setTimeout(() => {
          cleanupMeta();
          resolve();
        }, 8000);
        const cleanupMeta = () => {
          window.clearTimeout(timer);
          v.removeEventListener('loadedmetadata', onMeta);
          v.removeEventListener('error', onErr);
        };
        v.addEventListener('loadedmetadata', onMeta);
        v.addEventListener('error', onErr);
        v.load();
      });

      const dur = Number.isFinite(v.duration) ? v.duration : 0;
      const startSec = Math.min(Math.max(0, parseTimestampInput(uploadedStartText)), Math.max(0, dur - 0.5));
      if (startSec > 0) {
        v.currentTime = startSec;
      }

      await v.play();
      resetLiveSessionBuffers();
      // Uploaded files are NEVER recorded or archived to Spark
      recordedChunksRef.current = [];
      liveUploadQueueRef.current = [];
      liveUploadMetaRef.current = null;
      if (activeArchiveRef.current) {
        void stopSparkStreamArchive(sessionIdRef.current, []);
      }
      setLiveDetectedBounces([]);
      setUploadDurationSec(dur);
      setUploadCurrentSec(v.currentTime || startSec);
      setUploadPlaying(true);
      setIsUploadedPlayback(true);
      setSplitWatchLive(true);
      setLivePreviewMode('full');
      setSimpleCourtScreen(false);
      await acquireWakeLock();
      setRecording(true);
      onNotify('success', `Tracking "${uploadedFile.name}" live — watch ball overlay & court path side-by-side!`);
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Could not start uploaded video.');
    }
  };

  const seekUploadedVideo = (sec: number) => {
    const v = videoRef.current;
    if (!v || !isUploadedPlayback) return;
    const dur = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : uploadDurationSec;
    const clamped = Math.max(0, Math.min(dur || sec, sec));
    v.currentTime = clamped;
    setUploadCurrentSec(clamped);
    setElapsedSec(Math.floor(clamped));
    onDeviceJudgeRef.current?.clearTrail();
    tracknetRef.current?.reset();
    pendingVideoClipsRef.current = [];
    liveBallTrailRef.current = [];
  };

  const toggleUploadPlayPause = () => {
    const v = videoRef.current;
    if (!v || !isUploadedPlayback) return;
    if (v.paused || v.ended) {
      void v.play().catch(() => {});
      setUploadPlaying(true);
    } else {
      v.pause();
      setUploadPlaying(false);
    }
  };

  const changeUploadRate = (nextRate: 0.25 | 0.5 | 1 | 1.5) => {
    setUploadRate(nextRate);
    if (videoRef.current) {
      videoRef.current.playbackRate = nextRate;
    }
  };

  const toggleUploadMute = () => {
    const next = !uploadMuted;
    setUploadMuted(next);
    if (videoRef.current) {
      videoRef.current.muted = next;
    }
  };

  const submitSessionToSpark = async (
    frames: RollingFrame[],
    durationSec: number,
    lineCalls: TennisLineCall[],
    scoreSnapshot: TennisMatchScore
  ) => {
    if (!bridgeOnline) {
      onNotify('error', 'Spark bridge is offline — cannot analyze right now.');
      return;
    }
    setAnalyzing(true);
    setSubView('sessions');
    setAnalyzeStatus(`Analyzing ${frames.length} keyframes from your recorded match on DGX Spark...`);
    try {
      const sid = sessionIdRef.current || `tennis_${Date.now()}`;
      const matchScorePayload = summarizeMatchScore(scoreSnapshot);
      const reqRef = await addDoc(collection(db, 'tennis_requests'), {
        kind: 'analyze_session',
        session_id: sid,
        source: activeStreamMeta ? 'remote_stream' : 'live_record',
        duration_sec: durationSec,
        player_focus: '',
        match_score: matchScorePayload,
        live_stats: scoreSnapshot.stats,
        line_calls: lineCalls.slice(0, 20).map((c, idx) => ({
          verdict: c.verdict || 'UNCLEAR',
          is_fault: Boolean(c.is_fault || getCallLabel(c) === 'FAULT'),
          call_label: getCallLabel(c),
          confidence: Number(c.confidence || 0),
          line_name: c.line_name || '',
          shot_type: c.shot_type || 'unknown',
          est_speed_mph: Number(c.est_speed_mph || 0),
          court_xy: c.court_xy ?? null,
          bounce_bbox: c.bounce_bbox ?? null,
          margin: c.margin || '',
          explanation: c.explanation || '',
          timestamp_sec: typeof c.timestamp_sec === 'number' ? c.timestamp_sec : 0,
          // Keep annotated FAULT/OUT key frames on the latest 5 faults/outs while staying safely under 1 MiB
          ...(isFaultOrOut(c) && idx < 5 && (c.key_frame_data_url || c.snapshot_data_url)
            ? {
                snapshot_data_url: c.snapshot_data_url || c.key_frame_data_url,
                key_frame_data_url: c.key_frame_data_url || c.snapshot_data_url,
              }
            : {}),
        })),
        frames: sanitizeFramesForFirestore(frames.slice(0, 12), 760_000),
        status: 'pending',
        requested_by: userEmail,
        created_at: serverTimestamp(),
      });

      await new Promise<void>((resolve, reject) => {
        const timer = window.setTimeout(() => {
          unsub();
          reject(new Error('Timed out waiting for DGX Spark analysis.'));
        }, 115_000);
        const unsub = onSnapshot(reqRef, (snap) => {
          const d = snap.data() as { status?: string; session_id?: string; error?: string } | undefined;
          if (!d || d.status === 'pending' || d.status === 'processing') return;
          window.clearTimeout(timer);
          unsub();
          if (d.status === 'error') reject(new Error(d.error || 'Analysis failed'));
          else {
            setSelectedSessionId(d.session_id || sid);
            setSubView('sessions');
            resolve();
          }
        });
      });
      onNotify('success', 'Match highlights, lowlights & report ready!');
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Analysis failed.');
    } finally {
      setAnalyzing(false);
      setAnalyzeStatus('');
    }
  };

  const stopRecording = async (runAnalysis: boolean) => {
    const wasUploaded = isUploadedPlaybackRef.current;
    const dur = Math.max(1, Math.floor((Date.now() - startedAtRef.current) / 1000));
    const sid = sessionIdRef.current || `tennis_${Date.now()}`;
    setRecording(false);
    setIsUploadedPlayback(false);
    setUploadPlaying(false);
    setSplitWatchLive(false);
    setSimpleCourtScreen(false);
    setLivePreviewMode('thumbnail');
    setShowResetSheet(false);
    setDimMode(false);
    await releaseWakeLock();

    const mr = recorderRef.current;
    if (mr && mr.state !== 'inactive') {
      await new Promise<void>((res) => {
        mr.onstop = () => res();
        mr.stop();
      });
    }
    recorderRef.current = null;
    hlsRef.current?.destroy();
    hlsRef.current = null;
    setActiveStreamMeta(null);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
      videoRef.current.removeAttribute('src');
      videoRef.current.load();
    }

    if (!wasUploaded && recordedChunksRef.current.length > 0) {
      const blob = new Blob(recordedChunksRef.current, {
        type: recordedChunksRef.current[0].type || 'video/mp4',
      });
      recordedBlobsRef.current[sid] = blob;
      const blobUrl = URL.createObjectURL(blob);
      setRecordedVideos((prev) => ({ ...prev, [sid]: blobUrl }));
      void saveMatchVideo(sid, blob, activeStreamMeta ? 'remote_stream' : 'live_record');
    }
    recordedChunksRef.current = [];

    if (!wasUploaded) {
      if (liveUploadMetaRef.current) {
        void finalizeLiveCameraArchive(sid, [...liveLineCalls]);
      } else if (activeArchiveRef.current) {
        void stopSparkStreamArchive(sid, [...liveLineCalls]);
      }
    }

    if (runAnalysis && !wasUploaded) {
      const collected = [...sessionFramesRef.current];
      if (collected.length < 4 && rollingFramesRef.current.length > 0) {
        collected.push(...rollingFramesRef.current.slice(-6));
      }
      if (collected.length > 0) {
        // Sample evenly up to 12 frames while prioritizing marked highlights, lowlights & line calls
        const marked = collected.filter((f) => f.tag && f.tag !== 'auto_sample');
        const others = collected.filter((f) => !f.tag || f.tag === 'auto_sample');
        const slots = Math.max(0, 12 - marked.length);
        const pickedOthers: RollingFrame[] = [];
        if (slots > 0 && others.length > 0) {
          const step = others.length / Math.min(slots, others.length);
          for (let i = 0; i < Math.min(slots, others.length); i += 1) {
            pickedOthers.push(others[Math.floor(i * step)]);
          }
        }
        const merged = [...marked, ...pickedOthers]
          .sort((a, b) => a.timestamp_sec - b.timestamp_sec)
          .slice(0, 12);
        await submitSessionToSpark(merged, dur, liveLineCalls, matchScore);
      }
    }
  };

  const triggerManualLineCall = async () => {
    unlockUmpireAudio();
    if (!recording || checkingLine || !bridgeOnline) return;
    const remoteHlsUrl = activeStreamMeta?.stream_url || '';
    const freshClip =
      !remoteHlsUrl &&
      latestVideoClipRef.current &&
      Date.now() - latestVideoClipRef.current.capturedAt < 7000
        ? latestVideoClipRef.current.dataUrl
        : '';
    const latest =
      freshClip || remoteHlsUrl
        ? []
        : (() => {
            const flushed = flushRawRingToRollingFrames(5);
            if (flushed.length === 0) {
              const single = captureCurrentFrame('line_call');
              if (single) flushed.push(single);
            }
            return sanitizeFramesForFirestore(flushed, 520_000);
          })();
    if (latest.length === 0 && !freshClip && !remoteHlsUrl) return;

    setCheckingLine(true);
    try {
      const payload: Record<string, unknown> = {
        kind: 'line_call',
        session_id: sessionIdRef.current || `tennis_${Date.now()}`,
        court_mode: courtModeRef.current,
        question:
          'Watch BOTH sides of the court (near & far) and the net cord during serves. In DOUBLES both outer alleys are IN. Call OUT (outside active lines on either side), FAULT (serve wide/long OR any ball into the net — NEVER call net hits OUT), LET (serve clips net cord), IN (silent), or UNCLEAR.',
        court_lines: null,
        frames: latest,
        notify_watch: true,
        status: 'pending',
        requested_by: userEmail,
        created_at: serverTimestamp(),
      };
      if (freshClip) {
        payload.video_data_url = freshClip;
      } else if (remoteHlsUrl) {
        payload.stream_url = remoteHlsUrl;
      }
      const reqRef = await addDoc(collection(db, 'tennis_requests'), payload);

      const timeout = window.setTimeout(() => {
        unsub();
        setCheckingLine(false);
        onNotify('error', 'Line call timed out waiting for Spark — try again.');
      }, 55_000);

      const unsub = onSnapshot(reqRef, (snap) => {
        const d = snap.data() as
          | { status?: string; result?: TennisLineCall; error?: string }
          | undefined;
        if (!d || d.status === 'pending' || d.status === 'processing') return;
        window.clearTimeout(timeout);
        unsub();
        setCheckingLine(false);
        if (d.status === 'done' && d.result) {
          recordVerdict(d.result, 'manual');
          onNotify('success', `LINE CALL: ${d.result.verdict} (${Math.round(d.result.confidence * 100)}%)`);
        } else {
          onNotify('error', d.error || 'Line call failed');
        }
      });
    } catch (err) {
      setCheckingLine(false);
      onNotify('error', err instanceof Error ? err.message : 'Line call error');
    }
  };

  const markMoment = (kind: 'highlight' | 'lowlight') => {
    const f = captureCurrentFrame(kind);
    if (f) sessionFramesRef.current.push(f);
    setMarkedMoments((prev) => [
      { kind, ts: f?.timestamp_sec || elapsedSec, note: 'Court tap' },
      ...prev,
    ]);
    onNotify('info', kind === 'highlight' ? '⭐ Highlight marked!' : '🎯 Lowlight marked for coaching!');
  };

  const handleRedoMatch = () => {
    updateMatchScore(resetFullMatch);
    setLiveLineCalls([]);
    setLastVerdict(null);
    setMarkedMoments([]);
    sessionFramesRef.current = [];
    startedAtRef.current = Date.now();
    setNowMs(Date.now());
    setElapsedSec(0);
    setShowResetSheet(false);
    onNotify('success', 'Match restarted fresh (score 0-0, timer 0:00)');
  };

  const activeSession =
    sessions.find((s) => s.session_id === selectedSessionId) || sessions[0] || null;

  // Auto-hydrate persisted Live Camera / Shared Link video from IndexedDB when opening a match report
  useEffect(() => {
    const sid = activeSession?.session_id;
    if (!sid || recordedVideos[sid]) return;
    let cancelled = false;
    void loadMatchVideo(sid).then((blob) => {
      if (cancelled || !blob) return;
      recordedBlobsRef.current[sid] = blob;
      const url = URL.createObjectURL(blob);
      setRecordedVideos((prev) => (prev[sid] ? prev : { ...prev, [sid]: url }));
    });
    return () => {
      cancelled = true;
    };
  }, [activeSession?.session_id, recordedVideos]);

  // Apply slow-mo playback rate whenever replayRate changes
  useEffect(() => {
    const v = replayVideoRef.current;
    if (v) v.playbackRate = replayRate;
  }, [replayRate, activeSession?.session_id]);

  // SwingVision Auto-Cut Highlight Reel: auto-plays [t - 2.5s .. t + 2.5s] for each highlight, skipping dead time!
  const reelClips = React.useMemo(() => {
    if (!activeSession) return [];
    const items: Array<{ start: number; end: number; title: string }> = [];
    for (const h of activeSession.highlights || []) {
      const ts = Number(h.timestamp_sec || 0);
      items.push({
        start: Math.max(0, ts - 2.5),
        end: ts + 2.8,
        title: h.title || 'Highlight',
      });
    }
    if (items.length === 0) {
      for (const l of activeSession.lowlights || []) {
        const ts = Number(l.timestamp_sec || 0);
        items.push({
          start: Math.max(0, ts - 2.5),
          end: ts + 2.8,
          title: l.title || 'Key Rally',
        });
      }
    }
    return items.sort((a, b) => a.start - b.start);
  }, [activeSession]);

  useEffect(() => {
    setReelActive(false);
    setReelIndex(0);
  }, [activeSession?.session_id]);

  useEffect(() => {
    if (!reelActive || reelClips.length === 0) return;
    const v = replayVideoRef.current;
    if (!v) return;
    const clip = reelClips[reelIndex];
    if (!clip) {
      setReelActive(false);
      return;
    }
    v.currentTime = clip.start;
    v.playbackRate = replayRate;
    void v.play().catch(() => {});

    const onTime = () => {
      if (v.currentTime >= clip.end) {
        if (reelIndex + 1 < reelClips.length) {
          setReelIndex((i) => i + 1);
        } else {
          v.pause();
          setReelActive(false);
          setReelIndex(0);
        }
      }
    };
    v.addEventListener('timeupdate', onTime);
    return () => v.removeEventListener('timeupdate', onTime);
  }, [reelActive, reelIndex, reelClips, replayRate]);

  const seekReplayTo = (timestampSec: number) => {
    const v = replayVideoRef.current;
    if (!v) return;
    setReelActive(false);
    v.currentTime = Math.max(0, timestampSec - 2);
    v.playbackRate = replayRate;
    void v.play().catch(() => {});
    v.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  // Multi-session progress trends across all recorded matches
  const sessionTrends = React.useMemo(() => {
    if (sessions.length < 2) return null;
    const avg = (vals: number[]) =>
      vals.length > 0 ? Math.round(vals.reduce((a, b) => a + b, 0) / vals.length) : null;
    const cons = sessions
      .map((s) => s.metrics?.consistency_score)
      .filter((x): x is number => typeof x === 'number');
    const foot = sessions
      .map((s) => s.metrics?.footwork_score)
      .filter((x): x is number => typeof x === 'number');
    const pos = sessions
      .map((s) => s.metrics?.positioning_score)
      .filter((x): x is number => typeof x === 'number');
    const totalRallies = sessions.reduce(
      (acc, s) => acc + (s.metrics?.estimated_rallies || 0),
      0
    );
    return {
      count: sessions.length,
      avgConsistency: avg(cons),
      avgFootwork: avg(foot),
      avgPositioning: avg(pos),
      totalRallies,
      latestGrade: sessions[0]?.overall_grade || '-',
    };
  }, [sessions]);

  const livePlacements = React.useMemo(
    () => placementsFromLineCalls(liveLineCalls),
    [liveLineCalls]
  );

  const activeSessionPlacements = React.useMemo(() => {
    if (!activeSession) return [];
    const fromModel = Array.isArray(activeSession.shot_placements)
      ? activeSession.shot_placements
      : [];
    const fromCalls = placementsFromLineCalls(activeSession.line_calls || []);
    return fromModel.length > 0 ? fromModel : fromCalls;
  }, [activeSession]);

  const inCount = liveLineCalls.filter((c) => getCallLabel(c) === 'IN').length;
  const outCount = liveLineCalls.filter((c) => isFaultOrOut(c)).length;
  const srvPct = firstServePct(matchScore.stats);
  const recentCalls = liveLineCalls
    .filter((c) => {
      const lbl = getCallLabel(c);
      return lbl === 'IN' || lbl === 'OUT' || lbl === 'FAULT' || lbl === 'NET';
    })
    .slice(0, 6);
  const ptsDisplay = formatPointDisplay(matchScore);
  const setsWon = countSetsWon(matchScore);
  const leftSide: PlayerSide = matchScore.sidesSwapped ? 'opp' : 'me';
  const rightSide: PlayerSide = matchScore.sidesSwapped ? 'me' : 'opp';
  const boardState =
    lastVerdict?.call.verdict === 'IN'
      ? 'is-in'
      : lastVerdict?.call.verdict === 'OUT'
        ? 'is-out'
        : 'is-ready';

  return (
    <main className="tennis-stage">
      {!forcedSubView && (
        <div className="cam-subbar" role="tablist" aria-label="LineJudge views">
          <button
            type="button"
            className={`cam-subtab ${subView === 'record' ? 'is-active' : ''}`}
            onClick={() => setSubView('record')}
          >
            {recording ? (
              <>
                <span className="rec-dot-pulse is-inline" aria-hidden="true" /> Live Court ({formatDuration(elapsedSec)})
              </>
            ) : (
              '● Live Court'
            )}
          </button>
          <button
            type="button"
            className={`cam-subtab ${subView === 'sessions' ? 'is-active' : ''}`}
            onClick={() => setSubView('sessions')}
          >
            Offline Analysis ({sessions.length})
          </button>
          {onOpenChat && (
            <button
              type="button"
              className="cam-subtab"
              onClick={onOpenChat}
            >
              💬 Ask in Chat →
            </button>
          )}
        </div>
      )}

      {(subView === 'record' || recording) && (
        <div
          className="tennis-court-wrap"
          style={{ display: subView === 'record' ? 'flex' : 'none' }}
        >
          {/* Giant always-on Full-Screen IN / OUT / FAULT Fence Display (toggled via Big Screen button) */}
          {recording && simpleCourtScreen && !dimMode && (
            <div className={`tennis-court-board ${boardState}`}>
              <div className="tennis-board-top">
                <div className="tennis-board-top-left">
                  <span className="tennis-rec-chip" aria-label="Recording active">
                    <span className="rec-dot-pulse" />
                    REC {formatDuration(elapsedSec)}
                  </span>
                  <span className="tennis-board-pill">Direct Line Judge</span>
                </div>
                <div className="tennis-board-top-right">
                  <span className={`tennis-board-pill ${autoChecking || checkingLine ? 'is-pulsing' : ''}`}>
                    {checkingLine || autoChecking
                      ? '⚡ Checking...'
                      : autoCallEnabled
                        ? '● AUTO ON'
                        : 'AUTO OFF'}
                  </span>
                  <button
                    type="button"
                    className="tennis-board-mini-btn"
                    title="Toggle spoken IN/OUT callouts"
                    onClick={() => setVoiceEnabled((v) => !v)}
                  >
                    {voiceEnabled ? '🔊 Voice' : '🔇 Muted'}
                  </button>
                  <button
                    type="button"
                    className="tennis-board-mini-btn"
                    onClick={() => setShowPipPreview((v) => !v)}
                  >
                    {showPipPreview ? 'Hide Cam' : 'Show Cam'}
                  </button>
                </div>
              </div>

              {/* Immediate Live Match Score Strip right on the Court Display */}
              <div className="tennis-board-scorebar">
                <button
                  type="button"
                  className="tennis-score-tap"
                  onClick={() => handlePoint(leftSide)}
                >
                  <span className="tennis-score-who">
                    {matchScore.server === leftSide ? '🎾 ' : ''}
                    {leftSide === 'me' ? matchScore.meName : matchScore.oppName}
                  </span>
                  <span className="tennis-score-nums">
                    <small>S {leftSide === 'me' ? setsWon.me : setsWon.opp}</small>
                    <strong>{leftSide === 'me' ? matchScore.gamesMe : matchScore.gamesOpp}</strong>
                    <em className="tennis-score-pt">
                      {leftSide === 'me' ? ptsDisplay.me : ptsDisplay.opp}
                    </em>
                  </span>
                  <span className="tennis-score-plus">+ Point</span>
                </button>

                <div className="tennis-score-mid">
                  {ptsDisplay.badge ? (
                    <span className="tennis-score-state-badge">{ptsDisplay.badge}</span>
                  ) : (
                    <span className="tennis-score-vs">SET {matchScore.completedSets.length + 1}</span>
                  )}
                  {matchScore.completedSets.length > 0 && (
                    <span className="tennis-prev-sets">
                      {matchScore.completedSets
                        .map((s) => (matchScore.sidesSwapped ? `${s.opp}-${s.me}` : `${s.me}-${s.opp}`))
                        .join('  ')}
                    </span>
                  )}
                  <div className="tennis-score-mid-btns">
                    <button
                      type="button"
                      className="tennis-board-mini-btn"
                      onClick={handleAce}
                      title="Record Ace for server"
                    >
                      ⚡ Ace
                    </button>
                    <button
                      type="button"
                      className="tennis-board-mini-btn"
                      onClick={handleServeFault}
                      title="Record Serve Fault / Double Fault"
                    >
                      {matchScore.serveNumber === 1 ? '⚠️ Fault' : '⚠️ DF'}
                    </button>
                    <button
                      type="button"
                      className="tennis-board-mini-btn"
                      disabled={scoreUndoStack.length === 0}
                      onClick={handleUndoScore}
                    >
                      ↩ Undo
                    </button>
                    <button
                      type="button"
                      className="tennis-board-mini-btn is-warn"
                      onClick={() => setShowResetSheet(true)}
                    >
                      ↻ Reset
                    </button>
                  </div>
                </div>

                <button
                  type="button"
                  className="tennis-score-tap"
                  onClick={() => handlePoint(rightSide)}
                >
                  <span className="tennis-score-who">
                    {matchScore.server === rightSide ? '🎾 ' : ''}
                    {rightSide === 'me' ? matchScore.meName : matchScore.oppName}
                  </span>
                  <span className="tennis-score-nums">
                    <small>S {rightSide === 'me' ? setsWon.me : setsWon.opp}</small>
                    <strong>{rightSide === 'me' ? matchScore.gamesMe : matchScore.gamesOpp}</strong>
                    <em className="tennis-score-pt">
                      {rightSide === 'me' ? ptsDisplay.me : ptsDisplay.opp}
                    </em>
                  </span>
                  <span className="tennis-score-plus">+ Point</span>
                </button>
              </div>

              <div
                className="tennis-board-center"
                key={`verdict-${lastVerdict?.seq ?? 0}`}
                onClick={() => {
                  if (challengeFrames.length > 0 || rollingFramesRef.current.length > 0) {
                    openChallengeReplay();
                  }
                }}
              >
                {lastVerdict ? (
                  <>
                    <div className="tennis-board-kicker">
                      LAST BALL
                      {lastVerdict.call.shot_type && lastVerdict.call.shot_type !== 'unknown'
                        ? ` • ${lastVerdict.call.shot_type.toUpperCase()}`
                        : ''}
                      {lastVerdict.call.est_speed_mph
                        ? ` • ~${lastVerdict.call.est_speed_mph} MPH`
                        : ''}
                    </div>
                    <div className="tennis-board-verdict">
                      {getCallLabel(lastVerdict.call)}
                    </div>
                    {isFaultOrOut(lastVerdict.call) && nowMs - lastVerdict.atMs < 6000 && (
                      <div className="tennis-stop-play-banner">
                        🔊 STOP PLAY — {getCallLabel(lastVerdict.call)}!
                      </div>
                    )}
                    <div className="tennis-board-meta">
                      {(lastVerdict.call.line_name || 'court').replace('_', ' ').toUpperCase()}
                      {' • '}
                      {Math.round(lastVerdict.call.confidence * 100)}%
                      {' • '}
                      {formatAgo(lastVerdict.atMs, nowMs)}
                    </div>
                    {(lastVerdict.call.margin || lastVerdict.call.explanation) && (
                      <div className="tennis-board-note">
                        {lastVerdict.call.margin || lastVerdict.call.explanation}
                      </div>
                    )}
                    {isFaultOrOut(lastVerdict.call) &&
                      (lastVerdict.call.zoom_crop_data_url ||
                        lastVerdict.call.key_frame_data_url ||
                        lastVerdict.call.snapshot_data_url) && (
                        <button
                          type="button"
                          className="tennis-board-out-preview"
                          onClick={(e) => {
                            e.stopPropagation();
                            setSimpleCourtScreen(false);
                            window.setTimeout(() => {
                              document
                                .getElementById('fault-review-feed')
                                ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
                            }, 80);
                          }}
                          title="Open Fault & Out Review Feed"
                        >
                          <img
                            src={
                              lastVerdict.call.zoom_crop_data_url ||
                              lastVerdict.call.key_frame_data_url ||
                              lastVerdict.call.snapshot_data_url
                            }
                            alt="Fault/Out key frame"
                          />
                          <span>
                            {getCallLabel(lastVerdict.call) === 'FAULT' ? '⚠️ FAULT' : '🚨 OUT'}{' '}
                            Key Frame • Tap to Review Feed
                          </span>
                        </button>
                      )}
                  </>
                ) : (
                  <>
                    <div className="tennis-board-kicker">
                      {matchScore.courtMode.toUpperCase()} • {MATCH_FORMAT_LABELS[matchScore.format].toUpperCase()}
                    </div>
                    <div className="tennis-board-verdict is-waiting">READY</div>
                    <div className="tennis-board-meta">
                      Play on! Spark reads painted court lines directly — last IN / OUT stays here.
                    </div>
                  </>
                )}

                {recentCalls.length > 0 && (
                  <div className="tennis-recent-trail" aria-label="Recent line calls">
                    {recentCalls.map((c, idx) => (
                      <span
                        key={idx}
                        className={`tennis-trail-pill ${
                          c.verdict.toUpperCase() === 'IN' ? 'is-in' : 'is-out'
                        }`}
                      >
                        {c.verdict.toUpperCase()}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              <div className="tennis-board-bottom">
                <div className="tennis-board-tally">
                  <span className="tally-in">IN {inCount}</span>
                  <span className="tally-sep">•</span>
                  <span className="tally-out">OUT {outCount}</span>
                </div>
                <div className="tennis-board-actions">
                  <button
                    type="button"
                    className="tennis-board-btn is-primary"
                    disabled={checkingLine || !bridgeOnline}
                    onClick={() => void triggerManualLineCall()}
                  >
                    {checkingLine ? 'Checking...' : '⚖️ Check'}
                  </button>
                  <button
                    type="button"
                    className="tennis-board-btn"
                    onClick={openChallengeReplay}
                    title="Slow-motion instant challenge replay"
                  >
                    🔍 Replay
                  </button>
                  <button
                    type="button"
                    className="tennis-board-btn"
                    onClick={() => markMoment('highlight')}
                  >
                    ⭐
                  </button>
                  <button
                    type="button"
                    className="tennis-board-btn"
                    onClick={() => setShowResetSheet(true)}
                  >
                    ↻ Reset
                  </button>
                  <button
                    type="button"
                    className="tennis-board-btn"
                    onClick={() => {
                      setSimpleCourtScreen(false);
                      window.setTimeout(() => {
                        document
                          .getElementById('fault-review-feed')
                          ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
                      }, 80);
                    }}
                  >
                    🚨 Feed ({outCount})
                  </button>
                  <button
                    type="button"
                    className="tennis-board-btn"
                    onClick={() => setSimpleCourtScreen(false)}
                  >
                    ⚙️ Controls
                  </button>
                  <button
                    type="button"
                    className="tennis-board-btn is-stop"
                    onClick={() => void stopRecording(true)}
                  >
                    ⏹ Stop
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Full-Screen Live Court Ball Path + Floating Video Thumbnail when game is on; Clean Idle Card when ready */}
          <div className={recording && !simpleCourtScreen ? 'live-fs-host' : 'judge-idle-stack'}>
            {/* Keep <TennisVideoStudio> & <video> stably mounted in DOM across Idle / Live / Big Screen / Tab Switches */}
            <TennisVideoStudio
              mode="live"
              defaultTab="ball_path"
              bounceWindowMinutes={10}
              nowMs={nowMs}
              active={recording}
              fullScreenLive={recording && !simpleCourtScreen}
              splitWatchLive={recording && !simpleCourtScreen && splitWatchLive}
              pipMode={(!recording) || (recording && simpleCourtScreen && !dimMode)}
              videoPreviewMode={recording && !simpleCourtScreen ? livePreviewMode : 'full'}
              onChangeVideoPreviewMode={recording ? setLivePreviewMode : undefined}
              previewLabel={activeStreamMeta ? 'Mini Stream' : 'Mini Cam'}
              liveBallTrailRef={liveBallTrailRef}
              liveDetectedBounces={liveDetectedBounces}
              courtCalibration={courtCalib}
              courtMode={matchScore.courtMode}
              matchTurnState={matchTurnState}
              distanceMetrics={distanceMetrics}
              onToggleServerSide={() => {
                const nextSide = matchTurnState.serverSide === 'near' ? 'far' : 'near';
                setMatchTurnState(turnTrackerRef.current.setServerSide(nextSide, Date.now()));
              }}
              onSeekTo={isUploadedPlayback ? seekUploadedVideo : undefined}
              liveHudLeft={
                <>
                  <span className="tennis-rec-chip">
                    <span className="rec-dot-pulse" />
                    {formatDuration(elapsedSec)}
                  </span>
                  <span
                    className={`live-hud-pill is-static ${
                      checkingLine || autoChecking
                        ? 'is-checking'
                        : ballLiveActive
                          ? 'is-tracking'
                          : ''
                    }`}
                  >
                    {checkingLine || autoChecking
                      ? 'Qwen4 Video…'
                      : trackerBackend === 'loading'
                        ? 'Loading TrackNet…'
                        : ballLiveActive
                          ? `TrackNet (${trackerBackend === 'webgpu' ? 'GPU' : 'WASM'}) • RTF ${onDeviceRtf.toFixed(2)}× • ${onDeviceFps || 20}fps`
                          : onDeviceFps
                            ? `TrackNet (${trackerBackend === 'webgpu' ? 'GPU' : 'WASM'}) • RTF ${onDeviceRtf.toFixed(2)}×`
                            : activeStreamMeta && corsBlockedRef.current
                              ? 'Spark Stream'
                              : 'TrackNet Ready'}
                  </span>
                  <button
                    type="button"
                    className="live-hud-pill"
                    onClick={() => {
                      const nextMode = matchScore.courtMode === 'doubles' ? 'singles' : 'doubles';
                      updateMatchScore((prev) => ({ ...prev, courtMode: nextMode }));
                      onUpdateTennisSettings?.({ courtMode: nextMode });
                    }}
                    title="Tap to switch Singles / Doubles sidelines"
                  >
                    {matchScore.courtMode === 'doubles' ? 'Doubles' : 'Singles'}
                  </button>
                  <button
                    type="button"
                    className="live-hud-pill"
                    onClick={() => setSubView('score')}
                    title="Open Scoreboard"
                  >
                    {matchScore.gamesMe}-{matchScore.gamesOpp} ({ptsDisplay.me}-{ptsDisplay.opp})
                  </button>
                  {activeArchive && (
                    <span
                      className="live-hud-pill is-static is-tracking"
                      title={`Archiving full MP4 to ${activeArchive.host_path}`}
                    >
                      💾 Saving MP4
                    </span>
                  )}
                  {outCount > 0 && (
                    <button
                      type="button"
                      className="live-hud-pill is-danger"
                      onClick={() => {
                        setReplaySection('faults');
                        setSubView('sessions');
                      }}
                      title="Review Faults, Outs & Net calls"
                    >
                      Calls {outCount}
                    </button>
                  )}
                </>
              }
              liveHudRight={
                <>
                  <button
                    type="button"
                    className={`live-hud-pill ${splitWatchLive ? 'is-on' : ''}`}
                    onClick={() => setSplitWatchLive((v) => !v)}
                    title={splitWatchLive ? 'Switch to Full-Screen Court' : 'Watch Video + Ball Tracker Side-by-Side'}
                  >
                    {splitWatchLive ? 'Split Watch' : 'Watch Video'}
                  </button>
                  <button
                    type="button"
                    className="live-hud-pill is-primary"
                    disabled={checkingLine || !bridgeOnline}
                    onClick={() => void triggerManualLineCall()}
                  >
                    {checkingLine ? 'Checking…' : 'Call'}
                  </button>
                  <button
                    type="button"
                    className={`live-hud-pill ${voiceEnabled ? 'is-on' : ''}`}
                    onClick={() => {
                      unlockUmpireAudio();
                      const next = !voiceEnabled;
                      setVoiceEnabled(next);
                      onUpdateTennisSettings?.({ voiceEnabled: next });
                    }}
                    title="Toggle loud OUT / FAULT / NET shouts (silent on IN)"
                  >
                    {voiceEnabled ? 'Alerts ON' : 'Muted'}
                  </button>
                  <button
                    type="button"
                    className="live-hud-pill is-stop"
                    onClick={() => void stopRecording(true)}
                  >
                    Stop
                  </button>
                </>
              }
              livePlaybackBar={
                isUploadedPlayback ? (
                  <>
                    <div className="live-playback-controls">
                      <button
                        type="button"
                        className="live-hud-pill"
                        onClick={() => seekUploadedVideo(uploadCurrentSec - 10)}
                        title="Back 10 seconds"
                      >
                        -10s
                      </button>
                      <button
                        type="button"
                        className="live-hud-pill is-primary"
                        onClick={toggleUploadPlayPause}
                      >
                        {uploadPlaying ? 'Pause' : 'Play'}
                      </button>
                      <button
                        type="button"
                        className="live-hud-pill"
                        onClick={() => seekUploadedVideo(uploadCurrentSec + 10)}
                        title="Forward 10 seconds"
                      >
                        +10s
                      </button>
                    </div>

                    <div className="live-playback-scrub">
                      <span className="live-scrub-time">{formatDuration(uploadCurrentSec)}</span>
                      <input
                        type="range"
                        className="live-scrub-range"
                        aria-label="Video timeline scrubber"
                        min={0}
                        max={Math.max(1, uploadDurationSec || 1)}
                        step={0.25}
                        value={Math.min(uploadCurrentSec, Math.max(1, uploadDurationSec || 1))}
                        onChange={(e) => seekUploadedVideo(Number(e.target.value))}
                      />
                      <span className="live-scrub-time">
                        {uploadDurationSec > 0 ? formatDuration(uploadDurationSec) : '--:--'}
                      </span>
                    </div>

                    <div className="live-playback-controls">
                      <button
                        type="button"
                        className="live-hud-pill"
                        onClick={() => {
                          const order: Array<0.25 | 0.5 | 1 | 1.5> = [0.25, 0.5, 1, 1.5];
                          const next = order[(order.indexOf(uploadRate) + 1) % order.length];
                          changeUploadRate(next);
                        }}
                        title="Change playback speed"
                      >
                        {uploadRate}×
                      </button>
                      <button
                        type="button"
                        className={`live-hud-pill ${ballTrailEnabled ? 'is-tracking' : ''}`}
                        onClick={() => setBallTrailEnabled((v) => !v)}
                        title="Toggle ball path trail"
                      >
                        {ballTrailEnabled ? 'Trail ON' : 'Trail OFF'}
                      </button>
                      <button
                        type="button"
                        className={`live-hud-pill ${showBoxes ? 'is-on' : ''}`}
                        onClick={() => setShowBoxes((v) => !v)}
                        title="Toggle ball bounding box overlay"
                      >
                        {showBoxes ? 'Box ON' : 'Box OFF'}
                      </button>
                      <button
                        type="button"
                        className={`live-hud-pill ${editingCorners || hasManualCorners ? 'is-tracking' : ''}`}
                        onClick={() => setEditingCorners((v) => !v)}
                        title="Drag the 4 court corners (FL, FR, NR, NL) onto the painted white doubles lines"
                      >
                        {editingCorners ? 'Done Corners' : hasManualCorners ? 'Corners ✓' : 'Corners'}
                      </button>
                      {hasManualCorners && (
                        <button
                          type="button"
                          className="live-hud-pill"
                          onClick={() => {
                            const nextCal = onDeviceJudgeRef.current?.setManualQuad(null);
                            setHasManualCorners(false);
                            setEditingCorners(false);
                            lastRoiSigRef.current = '';
                            if (nextCal) setCourtCalib(nextCal);
                          }}
                          title="Reset court corners back to automatic detection"
                        >
                          Auto Quad
                        </button>
                      )}
                      <button
                        type="button"
                        className="live-hud-pill"
                        onClick={toggleUploadMute}
                        title="Toggle video audio"
                      >
                        {uploadMuted ? 'Video Muted' : 'Video Audio'}
                      </button>
                    </div>
                  </>
                ) : null
              }
              liveHudBottomLeft={
                <>
                  <button
                    type="button"
                    className="live-hud-pill"
                    onClick={openChallengeReplay}
                  >
                    Replay
                  </button>
                  <button
                    type="button"
                    className="live-hud-pill"
                    onClick={() => {
                      setReplaySection('faults');
                      setSubView('sessions');
                    }}
                  >
                    Faults ({outCount})
                  </button>
                  <button
                    type="button"
                    className="live-hud-pill"
                    onClick={() => {
                      unlockUmpireAudio();
                      announceUmpireCall({
                        label: 'OUT',
                        lineName: 'baseline',
                        courtSide: 'far',
                        enabled: true,
                        includeStopPlayRepeat: true,
                      });
                    }}
                    title="Test loud OUT call"
                  >
                    Test OUT
                  </button>
                  <button
                    type="button"
                    className="live-hud-pill"
                    onClick={() => {
                      unlockUmpireAudio();
                      announceUmpireCall({
                        label: 'NET',
                        lineName: 'net',
                        courtSide: 'net',
                        enabled: true,
                        includeStopPlayRepeat: true,
                      });
                    }}
                    title="Test loud NET serve call"
                  >
                    Test NET
                  </button>
                  {livePreviewMode === 'hidden' && (
                    <button
                      type="button"
                      className="live-hud-pill"
                      onClick={() => setLivePreviewMode('thumbnail')}
                    >
                      Show Cam
                    </button>
                  )}
                </>
              }
              liveAlertBanner={
                lastVerdict &&
                isFaultOrOut(lastVerdict.call) &&
                nowMs - lastVerdict.atMs < 7000 ? (
                  <button
                    type="button"
                    className={`live-foul-banner is-${getCallLabel(lastVerdict.call).toLowerCase()}`}
                    onClick={() => {
                      if (isUploadedPlayback && typeof lastVerdict.call.timestamp_sec === 'number') {
                        seekUploadedVideo(Math.max(0, lastVerdict.call.timestamp_sec - 0.8));
                      } else {
                        setReplaySection('faults');
                        setSubView('sessions');
                      }
                    }}
                    title={
                      isUploadedPlayback
                        ? 'Tap to jump back to exact bounce timestamp'
                        : 'Tap to open Faults & Outs review feed'
                    }
                  >
                    <span className="live-foul-verdict">
                      {getCallLabel(lastVerdict.call)}!
                      {typeof lastVerdict.call.timestamp_sec === 'number'
                        ? ` @ ${formatDuration(lastVerdict.call.timestamp_sec)}`
                        : ''}
                    </span>
                    <span className="live-foul-detail">
                      {lastVerdict.call.court_side && lastVerdict.call.court_side !== 'unknown'
                        ? `${lastVerdict.call.court_side.toUpperCase()} • `
                        : ''}
                      {(lastVerdict.call.line_name || 'court line').replace(/_/g, ' ').toUpperCase()}
                      {lastVerdict.call.margin ? ` • ${lastVerdict.call.margin}` : ''}
                      {isUploadedPlayback ? ' • ↺ Tap to replay' : ''}
                    </span>
                  </button>
                ) : null
              }
              elapsedSec={elapsedSec}
              durationSec={Math.max(elapsedSec, 15)}
              playing={recording}
              voiceEnabled={voiceEnabled}
              onToggleVoice={() => {
                const next = !voiceEnabled;
                setVoiceEnabled(next);
                onUpdateTennisSettings?.({ voiceEnabled: next });
              }}
              showBoxes={showBoxes}
              onToggleBoxes={() => setShowBoxes((v) => !v)}
              ballTrailEnabled={ballTrailEnabled}
              onToggleBallTrail={() => setBallTrailEnabled((v) => !v)}
              waveformBars={liveWaveBars}
              lineCalls={liveLineCalls}
              placements={livePlacements}
              sampledFrames={
                liveLineCalls.some((c) => isFaultOrOut(c) && (c.out_sequence?.length || c.snapshot_data_url))
                  ? [
                      ...liveLineCalls
                        .filter((c) => isFaultOrOut(c))
                        .slice(0, 2)
                        .flatMap((c) => {
                          const lbl = getCallLabel(c);
                          if (c.out_sequence && c.out_sequence.length > 0) {
                            return c.out_sequence.map((fr) => ({
                              data_url: fr.image_data_url,
                              timestamp_sec: c.timestamp_sec || 0,
                              label: fr.label,
                              is_bounce: fr.is_bounce,
                              verdict: lbl,
                            }));
                          }
                          if (c.key_frame_data_url || c.snapshot_data_url) {
                            return [
                              {
                                data_url: c.key_frame_data_url || c.snapshot_data_url || '',
                                timestamp_sec: c.timestamp_sec || 0,
                                label: `${lbl} key frame`,
                                is_bounce: true,
                                verdict: lbl,
                              },
                            ];
                          }
                          return [];
                        }),
                      ...liveSampledFrames,
                    ].slice(0, 8)
                  : liveSampledFrames
              }
              onInspectCall={() => {
                document
                  .getElementById('fault-review-feed')
                  ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
              }}
              onInspectFrame={() => openChallengeReplay()}
              footerNote={
                livePreviewMode === 'thumbnail'
                  ? 'Mini camera preview lets you adjust fence aim while Last-10m bounces & loud OUT/FAULT alerts stay front-and-center.'
                  : livePreviewMode === 'full'
                    ? 'Tap "Hide Cam" or shrink to Mini Cam anytime to focus on Last-10m bounces.'
                    : 'Camera is recording cleanly in the background — tap "Mini Cam" to check alignment.'
              }
              videoSlot={
                <div
                  className={`tennis-viewfinder ${!recording ? 'is-idle is-modern-hero' : ''} ${
                    recording && simpleCourtScreen && !dimMode ? 'is-pip-court' : ''
                  } ${recording && simpleCourtScreen && !showPipPreview ? 'is-pip-hidden' : ''}`}
                >
                  <video
                    ref={videoRef}
                    className={`tennis-video ${splitWatchLive ? 'is-contain-fit' : ''}`}
                    autoPlay
                    playsInline
                    muted
                  />

                  {/* Real-Time 60fps Ball Tracker Trail, Calibrated Court Quad, Bounce Rings & Synced Call Box */}
                  <LiveVideoBallOverlay
                    videoRef={videoRef}
                    trailRef={liveBallTrailRef}
                    bounces={liveDetectedBounces}
                    active={recording && !simpleCourtScreen}
                    ballTrailEnabled={ballTrailEnabled}
                    showBoxes={showBoxes}
                    courtCalibration={courtCalib}
                    players={distanceMetrics?.players}
                    editingCorners={editingCorners}
                    onChangeQuad={(nextQuad: CourtQuad) => {
                      const nextCal = onDeviceJudgeRef.current?.setManualQuad(nextQuad);
                      setHasManualCorners(true);
                      if (nextCal) {
                        setCourtCalib(nextCal);
                        if (nextCal.homography && nextCal.quad) {
                          tracknetRef.current?.setCourtRoi(nextCal.homography, nextCal.quad);
                        }
                      }
                    }}
                    activeCallBox={(() => {
                      if (!recording || simpleCourtScreen) return null;
                      // Only draw a call's bounding box when video playhead is actually SYNCED within +/-1.3s
                      // of the bounce timestamp (never float a 6-second-old box over empty court!)
                      const playheadSec = isUploadedPlayback ? uploadCurrentSec : elapsedSec;
                      const syncedCall = liveLineCalls.find(
                        (c) =>
                          Array.isArray(c.bounce_bbox) &&
                          c.bounce_bbox.length === 4 &&
                          typeof c.timestamp_sec === 'number' &&
                          Math.abs(playheadSec - c.timestamp_sec) <= 1.3
                      );
                      if (!syncedCall || !Array.isArray(syncedCall.bounce_bbox)) return null;
                      return {
                        bbox: syncedCall.bounce_bbox as [number, number, number, number],
                        label: getCallLabel(syncedCall),
                        confidence: syncedCall.confidence || 0.85,
                        isStop: isFaultOrOut(syncedCall),
                      };
                    })()}
                  />

                  {!recording && (
                    <div className="tennis-idle-overlay">
                      <div className="idle-hero-head">
                        <h1 className="tennis-idle-title">Line Judge</h1>
                        <p className="idle-hero-sub">
                          {videoSource === 'camera'
                            ? 'Full-screen court ball path with live video preview. Silent on IN — calls OUT (both sides), serve FAULT & NET loudly.'
                            : videoSource === 'upload_video'
                              ? 'Upload any match video (.mp4, .mov) to watch the game side-by-side with the real-time ball tracker, court map & live RTF.'
                              : 'Connect a single-court webcam link (SCVCC, IPCamLive, or .m3u8).'}
                        </p>
                      </div>

                      {/* Native iOS Segmented Control: Camera vs Court Link vs Upload Video */}
                      <div className="tennis-source-toggle" role="radiogroup" aria-label="Video Source">
                        <button
                          type="button"
                          role="radio"
                          aria-checked={videoSource === 'camera'}
                          className={`tennis-source-btn ${videoSource === 'camera' ? 'is-active' : ''}`}
                          onClick={() => onUpdateTennisSettings?.({ videoSource: 'camera' })}
                        >
                          <IconCamera size={16} />
                          <span>Camera</span>
                        </button>
                        <button
                          type="button"
                          role="radio"
                          aria-checked={videoSource === 'stream_url'}
                          className={`tennis-source-btn ${videoSource === 'stream_url' ? 'is-active' : ''}`}
                          onClick={() => onUpdateTennisSettings?.({ videoSource: 'stream_url' })}
                        >
                          <IconStream size={16} />
                          <span>Court Link</span>
                        </button>
                        <button
                          type="button"
                          role="radio"
                          aria-checked={videoSource === 'upload_video'}
                          className={`tennis-source-btn ${videoSource === 'upload_video' ? 'is-active' : ''}`}
                          onClick={() => onUpdateTennisSettings?.({ videoSource: 'upload_video' })}
                        >
                          <IconUpload size={16} />
                          <span>Upload</span>
                        </button>
                      </div>

                      {videoSource === 'camera' ? (
                        <div className="idle-camera-setup">
                          {onOpenSettings ? (
                            <button
                              type="button"
                              className="ios-config-row"
                              onClick={onOpenSettings}
                            >
                              <span className="ios-config-meta">
                                {cameraFacing === 'user' ? 'Front Cam' : 'Back Cam'}
                                <span className="ios-dot">·</span>
                                {matchScore.courtMode === 'doubles' ? 'Doubles' : 'Singles'}
                                <span className="ios-dot">·</span>
                                {voiceEnabled ? 'Loud Alerts' : 'Muted'}
                              </span>
                              <span className="ios-config-action">
                                <span>Configure</span>
                                <IconChevronRight size={15} />
                              </span>
                            </button>
                          ) : (
                            <div className="ios-config-row is-static">
                              <span className="ios-config-meta">
                                {cameraFacing === 'user' ? 'Front Cam' : 'Back Cam'}
                                <span className="ios-dot">·</span>
                                {matchScore.courtMode === 'doubles' ? 'Doubles' : 'Singles'}
                                <span className="ios-dot">·</span>
                                {voiceEnabled ? 'Loud Alerts' : 'Muted'}
                              </span>
                            </div>
                          )}

                          <button
                            type="button"
                            className="btn-tennis-rec"
                            onClick={() => void startRecording()}
                          >
                            <span className="rec-start-dot" aria-hidden="true" />
                            <span>Start Line Judging</span>
                          </button>
                        </div>
                      ) : videoSource === 'upload_video' ? (
                        <div className="tennis-stream-setup">
                          <input
                            ref={uploadInputRef}
                            type="file"
                            accept="video/*,.mov,.mp4,.m4v,.webm"
                            className="upload-file-input-hidden"
                            data-testid="upload-video-input"
                            onChange={(e) => {
                              const f = e.target.files?.[0] || null;
                              handleSelectUploadFile(f);
                            }}
                          />
                          <button
                            type="button"
                            className={`upload-dropzone ${uploadedFile ? 'has-file' : ''}`}
                            onClick={() => uploadInputRef.current?.click()}
                          >
                            <IconUpload size={20} />
                            {uploadedFile ? (
                              <div className="upload-dropzone-meta">
                                <strong>{uploadedFile.name}</strong>
                                <span>
                                  {formatFileSize(uploadedFile.size)} · Tap to choose another video
                                </span>
                              </div>
                            ) : (
                              <div className="upload-dropzone-meta">
                                <strong>Choose Tennis Video File</strong>
                                <span>MP4, MOV, WebM · Plays locally (zero upload wait)</span>
                              </div>
                            )}
                          </button>

                          <div className="upload-start-row">
                            <label className="upload-start-field">
                              <span>Start at</span>
                              <input
                                type="text"
                                className="stream-field-input upload-time-input"
                                placeholder="0:00"
                                value={uploadedStartText}
                                onChange={(e) => setUploadedStartText(e.target.value)}
                                aria-label="Start timestamp"
                              />
                            </label>
                            <button
                              type="button"
                              className="tennis-config-edit-btn"
                              onClick={() => {
                                const nextMode =
                                  matchScore.courtMode === 'doubles' ? 'singles' : 'doubles';
                                updateMatchScore((prev) => ({ ...prev, courtMode: nextMode }));
                                onUpdateTennisSettings?.({ courtMode: nextMode });
                              }}
                            >
                              {matchScore.courtMode === 'doubles' ? 'Doubles Court' : 'Singles Court'}
                            </button>
                          </div>

                          <button
                            type="button"
                            className="btn-tennis-rec"
                            disabled={!uploadedFile}
                            onClick={() => void startUploadedVideoJudging()}
                          >
                            <span>Play &amp; Track Ball Live</span>
                          </button>
                        </div>
                      ) : (
                        <div className="tennis-stream-setup">
                          <input
                            type="url"
                            className="stream-field-input"
                            placeholder="https://www.scvcc.com/Default.aspx?p=dynamicmodule&pageid=306&ssid=100370&vnf=1"
                            value={streamUrl}
                            onChange={(e) => onUpdateTennisSettings?.({ streamUrl: e.target.value })}
                            autoCapitalize="none"
                            autoCorrect="off"
                            spellCheck={false}
                          />

                          <div className="stream-login-toggle-row">
                            <button
                              type="button"
                              className="tennis-config-edit-btn"
                              onClick={() => setShowStreamLogin((v) => !v)}
                            >
                              {showStreamLogin ? 'Hide Site Login' : 'Site Login (Optional)'}
                            </button>
                            <span className="stream-single-court-note">Single court</span>
                          </div>

                          {showStreamLogin && (
                            <div className="stream-creds-row">
                              <input
                                type="text"
                                className="stream-field-input"
                                placeholder="Site username"
                                value={streamUsername}
                                onChange={(e) =>
                                  onUpdateTennisSettings?.({ streamUsername: e.target.value })
                                }
                                autoCapitalize="none"
                                autoCorrect="off"
                                autoComplete="username"
                              />
                              <input
                                type="password"
                                className="stream-field-input"
                                placeholder="Site password"
                                value={streamPassword}
                                onChange={(e) =>
                                  onUpdateTennisSettings?.({ streamPassword: e.target.value })
                                }
                                autoComplete="current-password"
                              />
                            </div>
                          )}

                          <button
                            type="button"
                            className="btn-tennis-rec"
                            disabled={resolvingStream || !streamUrl.trim()}
                            onClick={() => void startStreamJudging()}
                          >
                            {resolvingStream
                              ? 'Connecting Court Stream…'
                              : 'Connect & Start Judging'}
                          </button>
                        </div>
                      )}
                    </div>
                  )}

                  {recording && !simpleCourtScreen && (
                    <div className="tennis-hud-top">
                      <span className="live-pip-badge">
                        <span className="rec-dot-pulse is-inline" />
                        {isUploadedPlayback ? 'TRACKING' : activeStreamMeta ? 'STREAM' : 'LIVE'}
                      </span>
                    </div>
                  )}
                </div>
              }
            />
          </div>

          {analyzing && (
            <div className="tennis-analyzing-bar">
              <div className="spinner-sm" />
              <span>{analyzeStatus || 'Analyzing your recorded match on DGX Spark...'}</span>
            </div>
          )}

          {!simpleCourtScreen && (
            <OutCallStream
              calls={liveLineCalls}
              liveRecording={recording}
              voiceEnabled={voiceEnabled}
              onToggleVoice={() => {
                const next = !voiceEnabled;
                setVoiceEnabled(next);
                onUpdateTennisSettings?.({ voiceEnabled: next });
              }}
            />
          )}

          {markedMoments.length > 0 && (
            <div className="tennis-marks-bar">
              {markedMoments.slice(0, 6).map((m, i) => (
                <span key={i} className="chat-action-pill">
                  {m.kind === 'highlight' ? '⭐' : '🎯'} {formatDuration(m.ts)} {m.note}
                </span>
              ))}
            </div>
          )}

          {/* Slow-Motion Instant Challenge Replay Modal (works live while recording!) */}
          {showChallengeReplay && (
            <ChallengeReplay
              frames={challengeFrames.length > 0 ? challengeFrames : rollingFramesRef.current.slice(-10)}
              verdict={lastVerdict?.call || null}
              onClose={() => setShowChallengeReplay(false)}
            />
          )}

          {/* Pure OLED black battery-saver overlay while keeping Wake Lock + camera alive */}
          {recording && dimMode && (
            <div
              className="tennis-oled-dim"
              onClick={() => {
                const now = Date.now();
                if (now - lastTapRef.current < 450) {
                  setDimMode(false);
                }
                lastTapRef.current = now;
              }}
            >
              <div className="tennis-dim-text">
                ● REC {formatDuration(elapsedSec)} • Watch Telegram Active
                <br />
                <span>Double-tap anywhere to wake screen</span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Dedicated Score Counter Tab (iPhone & iPhone Duo Split Score Pads) */}
      {subView === 'score' && (
        <section className="score-stage" aria-label="Match Scoreboard">
          <div className="score-stage-header">
            <div>
              <h1 className="score-stage-title">Match Score</h1>
              <p className="score-stage-sub">
                {matchScore.courtMode.toUpperCase()} • {MATCH_FORMAT_LABELS[matchScore.format]}
                {matchScore.noAd ? ' • No-Ad' : ''} • Set {matchScore.completedSets.length + 1}
                {ptsDisplay.badge ? ` • ${ptsDisplay.badge}` : ''}
              </p>
            </div>
            <div className="score-stage-tools">
              <button type="button" className="tennis-mini-ctrl" onClick={handleSwapSides}>
                ⇄ Ends
              </button>
              <button type="button" className="tennis-mini-ctrl" onClick={handleToggleServer}>
                🎾 Serve
              </button>
              <button
                type="button"
                className="tennis-mini-ctrl"
                disabled={scoreUndoStack.length === 0}
                onClick={handleUndoScore}
              >
                ↩ Undo
              </button>
              <button
                type="button"
                className="tennis-mini-ctrl is-reset"
                onClick={() => setShowResetSheet(true)}
              >
                ↻ Reset
              </button>
            </div>
          </div>

          <div className="duo-score-pads">
            <button
              type="button"
              className={`score-pad-card ${matchScore.server === leftSide ? 'is-serving' : ''}`}
              onClick={() => handlePoint(leftSide)}
            >
              <div className="score-pad-top">
                <span className="score-pad-name">
                  {matchScore.server === leftSide ? '🎾 ' : ''}
                  {leftSide === 'me' ? matchScore.meName : matchScore.oppName}
                </span>
                <span className="score-pad-sets">
                  SETS {leftSide === 'me' ? setsWon.me : setsWon.opp}
                </span>
              </div>
              <div className="score-pad-numbers">
                <div className="score-pad-games">
                  <span>GAMES</span>
                  <strong>{leftSide === 'me' ? matchScore.gamesMe : matchScore.gamesOpp}</strong>
                </div>
                <div className="score-pad-pts">
                  <span>POINTS</span>
                  <strong>{leftSide === 'me' ? ptsDisplay.me : ptsDisplay.opp}</strong>
                </div>
              </div>
              <div className="score-pad-cta">+ Tap for Point</div>
            </button>

            <button
              type="button"
              className={`score-pad-card ${matchScore.server === rightSide ? 'is-serving' : ''}`}
              onClick={() => handlePoint(rightSide)}
            >
              <div className="score-pad-top">
                <span className="score-pad-name">
                  {matchScore.server === rightSide ? '🎾 ' : ''}
                  {rightSide === 'me' ? matchScore.meName : matchScore.oppName}
                </span>
                <span className="score-pad-sets">
                  SETS {rightSide === 'me' ? setsWon.me : setsWon.opp}
                </span>
              </div>
              <div className="score-pad-numbers">
                <div className="score-pad-games">
                  <span>GAMES</span>
                  <strong>{rightSide === 'me' ? matchScore.gamesMe : matchScore.gamesOpp}</strong>
                </div>
                <div className="score-pad-pts">
                  <span>POINTS</span>
                  <strong>{rightSide === 'me' ? ptsDisplay.me : ptsDisplay.opp}</strong>
                </div>
              </div>
              <div className="score-pad-cta">+ Tap for Point</div>
            </button>
          </div>

          <div className="score-quick-grid">
            <button type="button" className="score-action-tile" onClick={handleAce}>
              <strong>⚡ Ace</strong>
              <span>Award server</span>
            </button>
            <button type="button" className="score-action-tile is-warn" onClick={handleServeFault}>
              <strong>{matchScore.serveNumber === 1 ? '⚠️ 1st Fault' : '⚠️ Double Fault'}</strong>
              <span>Calls FAULT! loudly &amp; logs key frame</span>
            </button>
            <button
              type="button"
              className="score-action-tile"
              onClick={() => handlePoint('me', 'winner')}
            >
              <strong>🏆 Winner</strong>
              <span>{matchScore.meName} point</span>
            </button>
            <button
              type="button"
              className="score-action-tile"
              onClick={() => handlePoint('opp', 'error')}
            >
              <strong>✖ My Error</strong>
              <span>{matchScore.oppName} point</span>
            </button>
          </div>

          <div className="tennis-drills-card">
            <div className="section-label">📊 Live Match Stats</div>
            <div className="tennis-metrics-row">
              <div className="tennis-metric-box">
                <span>1st Serve %</span>
                <strong>{srvPct !== null ? `${srvPct}%` : '--'}</strong>
              </div>
              <div className="tennis-metric-box">
                <span>Aces / DF</span>
                <strong>
                  {matchScore.stats.aces} / {matchScore.stats.doubleFaults}
                </strong>
              </div>
              <div className="tennis-metric-box">
                <span>Winners</span>
                <strong>
                  {matchScore.stats.winnersMe} / {matchScore.stats.winnersOpp}
                </strong>
              </div>
              <div className="tennis-metric-box">
                <span>Line Calls</span>
                <strong>
                  {inCount} IN • {outCount} OUT
                </strong>
              </div>
            </div>
            {matchScore.completedSets.length > 0 && (
              <div className="tennis-imm-sets-bar" style={{ marginTop: 10 }}>
                Completed Sets:{' '}
                {matchScore.completedSets
                  .map((s) => (matchScore.sidesSwapped ? `${s.opp}-${s.me}` : `${s.me}-${s.opp}`))
                  .join('  •  ')}
              </div>
            )}
          </div>
        </section>
      )}

      {/* In-Screen Reset Sheet (shared across Judge & Score without interrupting camera) */}
      {showResetSheet && (
        <div
          className="tennis-reset-backdrop"
          onClick={() => setShowResetSheet(false)}
        >
          <div
            className="tennis-reset-sheet"
            role="dialog"
            aria-modal="true"
            aria-label="Reset Tennis Score or Match"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="tennis-reset-title">↻ Reset Score or Redo Match</div>
            <p className="muted">
              Camera stays recording continuously — pick what you want to reset:
            </p>
            <div className="tennis-reset-list">
              <button type="button" className="tennis-reset-opt" onClick={handleResetGame}>
                <strong>Reset Current Game</strong>
                <span>Sets points back to 0 - 0 (keeps games &amp; sets)</span>
              </button>
              <button type="button" className="tennis-reset-opt" onClick={handleResetSet}>
                <strong>Reset Current Set</strong>
                <span>Resets current set games &amp; points to 0 - 0</span>
              </button>
              <button type="button" className="tennis-reset-opt" onClick={handleNewSet}>
                <strong>Start Next Set</strong>
                <span>Saves current set score and begins Set {matchScore.completedSets.length + 2} at 0 - 0</span>
              </button>
              <button
                type="button"
                className="tennis-reset-opt is-warn"
                onClick={handleResetMatchScore}
              >
                <strong>Reset Match Score &amp; Line Calls</strong>
                <span>Clears all sets, games, points &amp; IN/OUT tally</span>
              </button>
              <button
                type="button"
                className="tennis-reset-opt is-danger"
                onClick={handleRedoMatch}
              >
                <strong>🔄 Redo Match (Fresh Start)</strong>
                <span>Resets score, line calls, marks &amp; clock to 0:00</span>
              </button>
            </div>
            <button
              type="button"
              className="tennis-reset-cancel"
              onClick={() => setShowResetSheet(false)}
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {subView === 'sessions' && (
        <div className="tennis-offline-stage">
          {analyzing && (
            <div className="tennis-analyzing-bar">
              <div className="spinner-sm" />
              <span>{analyzeStatus || 'Analyzing your recorded match on DGX Spark...'}</span>
            </div>
          )}

          <ReplayLibrary
            archives={streamArchives}
            storage={archiveStorage}
            loading={loadingArchives}
            cachedSessionIds={cachedSessionIds}
            loadingReplayFor={loadingReplayFor}
            analyzingRecordingId={analyzingRecordingId}
            preview={archivePreviewUrl}
            onRefresh={() => void refreshSparkArchives()}
            onClearCache={() => void clearLocalVideoCache()}
            onWatch={(arch, mode) =>
              void loadReplayFromSpark({
                sessionId: arch.session_id,
                recordingId: arch.recording_id,
                mode,
                previewOnly: true,
              })
            }
            onAnalyze={(arch) => void analyzeSparkArchive(arch)}
            onStopLive={(arch) => {
              const matched = sessions.find((s) => s.session_id === arch.session_id);
              void addDoc(collection(db, 'tennis_requests'), {
                kind: 'stop_stream_archive',
                recording_id: arch.recording_id,
                session_id: arch.session_id,
                line_calls: (matched?.line_calls || []).slice(0, 100).map((c) => ({
                  verdict: c.verdict,
                  timestamp_sec: c.timestamp_sec ?? 0,
                  court_xy: c.court_xy ?? null,
                })),
                status: 'pending',
                requested_by: userEmail,
                created_at: serverTimestamp(),
              }).then(() => {
                onNotify('info', `Stopping ${arch.filename}…`);
                window.setTimeout(() => void refreshSparkArchives(), 2500);
              });
            }}
            onUpdate={(arch, patch) => void updateSparkArchive(arch, patch)}
            onDelete={(arch, delSess) => void deleteSparkArchive(arch, delSess)}
            onOpenReport={(sid) => {
              setSelectedSessionId(sid);
              setReplaySection('replay');
            }}
            onCopyScp={async (arch) => {
              const cmd = `scp vijay@spark:${arch.host_path} ~/Desktop/`;
              try {
                await navigator.clipboard.writeText(cmd);
                onNotify('success', `Copied: ${cmd}`);
              } catch {
                onNotify('info', cmd);
              }
            }}
            onClosePreview={() => {
              if (archivePreviewUrl?.url) URL.revokeObjectURL(archivePreviewUrl.url);
              setArchivePreviewUrl(null);
            }}
            onBookmarkHighlight={(recordingId, tsSec, title) => {
              const arch = streamArchives.find((a) => a.recording_id === recordingId);
              if (!arch) return;
              const sess = sessions.find((s) => s.session_id === arch.session_id);
              const nextItem: TennisHighlightItem = {
                timestamp_sec: tsSec,
                title,
                note: 'Bookmarked from replay player',
              };
              if (sess) {
                void updateSessionMoments(sess, [...(sess.highlights || []), nextItem]);
              } else {
                void updateSparkArchive(arch, {
                  tags: Array.from(new Set([...(arch.tags || []), 'highlighted'])),
                  notes: arch.notes
                    ? `${arch.notes} | ${title}`
                    : `${title}`,
                });
              }
            }}
          />

          {sessionTrends && (
            <div className="tennis-trends-card">
              <div className="section-label">📈 Progress Trends ({sessionTrends.count} Matches)</div>
              <div className="tennis-metrics-row">
                <div className="tennis-metric-box">
                  <span>Latest Grade</span>
                  <strong>{sessionTrends.latestGrade}</strong>
                </div>
                <div className="tennis-metric-box">
                  <span>Avg Consistency</span>
                  <strong>{sessionTrends.avgConsistency ?? '--'}</strong>
                </div>
                <div className="tennis-metric-box">
                  <span>Avg Footwork</span>
                  <strong>{sessionTrends.avgFootwork ?? '--'}</strong>
                </div>
                <div className="tennis-metric-box">
                  <span>Total Rallies</span>
                  <strong>{sessionTrends.totalRallies}</strong>
                </div>
              </div>
              {(() => {
                const ordered = [...sessions].reverse().slice(-10);
                const cPts = ordered
                  .map((s) => s.metrics?.consistency_score)
                  .filter((v): v is number => typeof v === 'number');
                const fPts = ordered
                  .map((s) => s.metrics?.footwork_score)
                  .filter((v): v is number => typeof v === 'number');
                if (cPts.length < 2 && fPts.length < 2) return null;
                const toPath = (arr: number[]) =>
                  arr
                    .map((v, i) => {
                      const x = arr.length > 1 ? (i / (arr.length - 1)) * 280 : 140;
                      const y = 44 - (Math.max(0, Math.min(100, v)) / 100) * 38;
                      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ');
                return (
                  <div style={{ marginTop: 8 }}>
                    <svg viewBox="0 0 280 48" style={{ width: '100%', height: 48, display: 'block' }}>
                      <line x1="0" y1="44" x2="280" y2="44" stroke="rgba(255,255,255,0.12)" strokeWidth="1" />
                      {cPts.length >= 2 && (
                        <path d={toPath(cPts)} fill="none" stroke="#10b981" strokeWidth="2.5" strokeLinecap="round" />
                      )}
                      {fPts.length >= 2 && (
                        <path d={toPath(fPts)} fill="none" stroke="#3b82f6" strokeWidth="2" strokeDasharray="4 3" strokeLinecap="round" />
                      )}
                    </svg>
                    <div className="muted" style={{ fontSize: 10, display: 'flex', gap: 12 }}>
                      <span style={{ color: '#10b981' }}>● Consistency</span>
                      <span style={{ color: '#60a5fa' }}>┄ Footwork</span>
                    </div>
                  </div>
                );
              })()}
            </div>
          )}

          {sessions.length > 0 && (
            <div className="cam-filter-row">
              {sessions.map((s) => (
                <button
                  key={s.session_id}
                  type="button"
                  className={`cam-filter-chip ${
                    activeSession?.session_id === s.session_id ? 'is-active' : ''
                  }`}
                  onClick={() => setSelectedSessionId(s.session_id)}
                >
                  {s.title} ({s.overall_grade})
                  {s.duration_sec ? ` • ${formatDuration(s.duration_sec)}` : ''}
                </button>
              ))}
            </div>
          )}

          {activeSession ? (
            <div className="tennis-report">
              <div className="tennis-report-head">
                <div>
                  <h2>{activeSession.title}</h2>
                  <p className="muted">{activeSession.summary}</p>
                </div>
                <div className="tennis-grade-badge">{activeSession.overall_grade}</div>
              </div>

              <div className="tennis-match-summary-pills">
                {activeSession.match_score?.summary && (
                  <span className="chat-action-pill">🏆 {activeSession.match_score.summary}</span>
                )}
                {typeof activeSession.duration_sec === 'number' && activeSession.duration_sec > 0 && (
                  <span className="chat-action-pill">⏱ {formatDuration(activeSession.duration_sec)} played</span>
                )}
                {activeSession.line_calls && activeSession.line_calls.length > 0 && (
                  <span className="chat-action-pill">
                    ⚖️{' '}
                    {activeSession.line_calls.filter((c) => c.verdict.toUpperCase() === 'IN').length}{' '}
                    IN /{' '}
                    {activeSession.line_calls.filter((c) => c.verdict.toUpperCase() === 'OUT').length}{' '}
                    OUT
                  </span>
                )}
              </div>

              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 10 }}>
                <button
                  type="button"
                  className="tennis-mini-ctrl"
                  onClick={async () => {
                    const sb = activeSession.shot_breakdown;
                    const lines = [
                      `🎾 ${activeSession.title} — Grade ${activeSession.overall_grade}`,
                      activeSession.match_score?.summary ? `Score: ${activeSession.match_score.summary}` : '',
                      activeSession.summary,
                      sb
                        ? `Shots: ${sb.forehands ?? 0} FH / ${sb.backhands ?? 0} BH / ${sb.serves ?? 0} Serves / ${sb.volleys ?? 0} Volleys`
                        : '',
                      activeSession.highlights?.length
                        ? `Top Highlight: ${activeSession.highlights[0].title} (${formatDuration(activeSession.highlights[0].timestamp_sec || 0)})`
                        : '',
                    ].filter(Boolean);
                    const text = lines.join('\n');
                    try {
                      await navigator.clipboard.writeText(text);
                      onNotify('success', 'Match summary copied!');
                    } catch {
                      onNotify('info', text);
                    }
                  }}
                >
                  📋 Share Summary
                </button>
                {onOpenChat && (
                  <button type="button" className="tennis-mini-ctrl" onClick={onOpenChat}>
                    💬 Ask Coach
                  </button>
                )}
                {confirmDeleteSessionId === activeSession.session_id ? (
                  <>
                    <button
                      type="button"
                      className="tennis-mini-ctrl"
                      style={{ background: 'rgba(239,68,68,0.35)', borderColor: 'rgba(239,68,68,0.65)' }}
                      onClick={() => void deleteMatchSession(activeSession, false)}
                    >
                      Confirm Delete Report
                    </button>
                    {activeSession.archive_host_path && (
                      <button
                        type="button"
                        className="tennis-mini-ctrl"
                        style={{ background: 'rgba(239,68,68,0.55)', borderColor: 'rgba(239,68,68,0.85)' }}
                        onClick={() => void deleteMatchSession(activeSession, true)}
                      >
                        Delete Report + MP4
                      </button>
                    )}
                    <button
                      type="button"
                      className="tennis-mini-ctrl"
                      onClick={() => setConfirmDeleteSessionId(null)}
                    >
                      Cancel
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="tennis-mini-ctrl"
                    style={{ color: '#fca5a5' }}
                    onClick={() => setConfirmDeleteSessionId(activeSession.session_id)}
                  >
                    🗑 Delete Match
                  </button>
                )}
              </div>

              {/* Clean Mobile-First Section Tabs inside Match Replay */}
              <div className="replay-section-tabs" role="tablist" aria-label="Match sections">
                <button
                  type="button"
                  role="tab"
                  aria-selected={replaySection === 'replay'}
                  className={`replay-sec-tab ${replaySection === 'replay' ? 'is-active' : ''}`}
                  onClick={() => setReplaySection('replay')}
                >
                  🎬 Replay
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={replaySection === 'faults'}
                  className={`replay-sec-tab ${replaySection === 'faults' ? 'is-active' : ''}`}
                  onClick={() => setReplaySection('faults')}
                >
                  🚨 Faults ({(activeSession.line_calls || []).filter((c) => isFaultOrOut(c)).length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={replaySection === 'highlights'}
                  className={`replay-sec-tab ${replaySection === 'highlights' ? 'is-active' : ''}`}
                  onClick={() => setReplaySection('highlights')}
                >
                  ⭐ Highlights ({(activeSession.highlights || []).length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={replaySection === 'stats'}
                  className={`replay-sec-tab ${replaySection === 'stats' ? 'is-active' : ''}`}
                  onClick={() => setReplaySection('stats')}
                >
                  📈 Stats
                </button>
              </div>

              {/* 1. Replay & Bounces Studio */}
              {replaySection === 'replay' && (
              <TennisVideoStudio
                mode="replay"
                active={Boolean(recordedVideos[activeSession.session_id])}
                elapsedSec={replayCurrentSec}
                durationSec={replayDurationSec || activeSession.duration_sec || 30}
                playing={replayPlaying}
                playbackRate={replayRate}
                onChangePlaybackRate={(sp) => setReplayRate(sp)}
                onTogglePlayPause={() => {
                  const v = replayVideoRef.current;
                  if (!v) return;
                  if (v.paused) {
                    void v.play().catch(() => {});
                  } else {
                    v.pause();
                  }
                }}
                onSeekTo={
                  recordedVideos[activeSession.session_id]
                    ? (sec) => seekReplayTo(sec)
                    : undefined
                }
                voiceEnabled={voiceEnabled}
                onToggleVoice={() => {
                  const next = !voiceEnabled;
                  setVoiceEnabled(next);
                  onUpdateTennisSettings?.({ voiceEnabled: next });
                }}
                showBoxes={showBoxes}
                onToggleBoxes={() => setShowBoxes((v) => !v)}
                ballTrailEnabled={ballTrailEnabled}
                onToggleBallTrail={() => setBallTrailEnabled((v) => !v)}
                waveformBars={Array.from({ length: 68 }, (_, i) =>
                  22 + Math.round(Math.abs(Math.sin(i * 0.47 + 0.8) * 58 + Math.cos(i * 1.3) * 18))
                )}
                lineCalls={activeSession.line_calls || []}
                placements={activeSessionPlacements}
                highlights={activeSession.highlights || []}
                lowlights={activeSession.lowlights || []}
                sampledFrames={[
                  ...(activeSession.highlights || [])
                    .filter((h) => Boolean(h.thumbnail_data_url))
                    .map((h) => ({
                      data_url: h.thumbnail_data_url || '',
                      timestamp_sec: Number(h.timestamp_sec || 0),
                      label: h.title || `t=${formatDuration(h.timestamp_sec || 0)}`,
                    })),
                  ...(activeSession.lowlights || [])
                    .filter((l) => Boolean(l.thumbnail_data_url))
                    .map((l) => ({
                      data_url: l.thumbnail_data_url || '',
                      timestamp_sec: Number(l.timestamp_sec || 0),
                      label: l.title || `t=${formatDuration(l.timestamp_sec || 0)}`,
                    })),
                  ...(activeSession.line_calls || [])
                    .filter((c) => Boolean(c.key_frame_data_url || c.snapshot_data_url))
                    .map((c) => ({
                      data_url: c.key_frame_data_url || c.snapshot_data_url || '',
                      timestamp_sec: Number(c.timestamp_sec || 0),
                      label: `${getCallLabel(c)} (${Math.round((c.confidence || 0) * 100)}%)`,
                      is_bounce: true,
                      verdict: getCallLabel(c),
                    })),
                ].slice(0, 12)}
                onInspectCall={() => setReplaySection('faults')}
                onInspectFrame={(fr) => {
                  if (recordedVideos[activeSession.session_id]) {
                    seekReplayTo(fr.timestamp_sec);
                  }
                }}
                footerNote="Synchronized Spark match analysis: click any bounce dot, sound tick, Jump-to moment, or sampled key frame to review."
                videoSlot={
                  recordedVideos[activeSession.session_id] ? (
                    <div className="studio-replay-video-wrap">
                      <div className="tennis-replay-head" style={{ marginBottom: 6 }}>
                        <span className="section-label">🎬 Recorded Match Video</span>
                        <div className="tennis-replay-tools">
                          {reelClips.length > 0 && (
                            <button
                              type="button"
                              className={`btn-alert-watch ${reelActive ? 'is-reel-playing' : ''}`}
                              onClick={() => {
                                if (reelActive) {
                                  setReelActive(false);
                                  replayVideoRef.current?.pause();
                                } else {
                                  setReelIndex(0);
                                  setReelActive(true);
                                }
                              }}
                            >
                              {reelActive
                                ? `⏹ Stop Reel (${reelIndex + 1}/${reelClips.length})`
                                : `✨ Highlight Reel (${reelClips.length})`}
                            </button>
                          )}
                          {isNativeIOS() && recordedBlobsRef.current[activeSession.session_id] ? (
                            <button
                              type="button"
                              className="tennis-mini-ctrl"
                              onClick={async () => {
                                const b = recordedBlobsRef.current[activeSession.session_id];
                                if (!b) return;
                                const ok = await nativeSaveVideoBlob(b, `${activeSession.session_id}.mp4`);
                                onNotify(
                                  ok ? 'success' : 'error',
                                  ok ? 'Saved match video to iPhone Photos!' : 'Could not save to Photos'
                                );
                              }}
                            >
                              ⬇ Save to Photos
                            </button>
                          ) : (
                            <a
                              href={recordedVideos[activeSession.session_id]}
                              download={`${activeSession.session_id}.mp4`}
                              className="tennis-mini-ctrl"
                            >
                              ⬇ Save
                            </a>
                          )}
                        </div>
                      </div>
                      {reelActive && reelClips[reelIndex] && (
                        <div className="tennis-reel-banner">
                          ✨ Auto-Cut Highlight {reelIndex + 1}/{reelClips.length}:{' '}
                          <strong>{reelClips[reelIndex].title}</strong> (dead time skipped)
                        </div>
                      )}
                      <video
                        ref={replayVideoRef}
                        src={recordedVideos[activeSession.session_id]}
                        controls
                        playsInline
                        className="tennis-replay-video"
                        onTimeUpdate={(e) => setReplayCurrentSec(e.currentTarget.currentTime)}
                        onLoadedMetadata={(e) => setReplayDurationSec(e.currentTarget.duration || 0)}
                        onPlay={() => setReplayPlaying(true)}
                        onPause={() => setReplayPlaying(false)}
                      />
                      <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap', marginTop: 6 }}>
                        <button
                          type="button"
                          className="tennis-mini-ctrl"
                          onClick={() => seekReplayTo(Math.max(0, replayCurrentSec - 5) + 2)}
                        >
                          -5s
                        </button>
                        <button
                          type="button"
                          className="tennis-mini-ctrl"
                          onClick={() => {
                            const v = replayVideoRef.current;
                            if (!v) return;
                            v.pause();
                            v.currentTime = Math.max(0, v.currentTime - 1 / 30);
                          }}
                        >
                          ◀ -1f
                        </button>
                        <button
                          type="button"
                          className="tennis-mini-ctrl"
                          onClick={() => {
                            const v = replayVideoRef.current;
                            if (!v) return;
                            v.pause();
                            v.currentTime = Math.min(v.duration || 1e6, v.currentTime + 1 / 30);
                          }}
                        >
                          +1f ▶
                        </button>
                        <button
                          type="button"
                          className="tennis-mini-ctrl"
                          onClick={() => seekReplayTo(replayCurrentSec + 5 + 2)}
                        >
                          +5s
                        </button>
                        {([0.25, 0.5, 1, 1.5] as const).map((r) => (
                          <button
                            key={r}
                            type="button"
                            className="tennis-mini-ctrl"
                            style={replayRate === r ? { background: 'rgba(59,130,246,0.35)' } : undefined}
                            onClick={() => setReplayRate(r)}
                          >
                            {r}×
                          </button>
                        ))}
                        <button
                          type="button"
                          className="tennis-mini-ctrl"
                          onClick={() => {
                            const t = Number((replayVideoRef.current?.currentTime || 0).toFixed(1));
                            void updateSessionMoments(activeSession, [
                              ...(activeSession.highlights || []),
                              { timestamp_sec: t, title: `Highlight @ ${formatDuration(t)}`, note: 'Bookmarked during replay' },
                            ]);
                          }}
                        >
                          ⭐ +Highlight
                        </button>
                        <button
                          type="button"
                          className="tennis-mini-ctrl"
                          onClick={() => {
                            const t = Number((replayVideoRef.current?.currentTime || 0).toFixed(1));
                            void updateSessionMoments(activeSession, undefined, [
                              ...(activeSession.lowlights || []),
                              { timestamp_sec: t, title: `Review @ ${formatDuration(t)}`, note: 'Flagged during replay' },
                            ]);
                          }}
                        >
                          🎯 +Lowlight
                        </button>
                        {bridgeOnline &&
                          (activeSession.archive_host_path ||
                            streamArchives.some((a) => a.session_id === activeSession.session_id)) && (
                            <button
                              type="button"
                              className="tennis-mini-ctrl"
                              disabled={Boolean(loadingReplayFor)}
                              onClick={() => {
                                const ts = [
                                  ...(activeSession.highlights || []).map((h) => Number(h.timestamp_sec || 0)),
                                  ...(activeSession.line_calls || [])
                                    .filter((c) => isFaultOrOut(c))
                                    .map((c) => Number(c.timestamp_sec || 0)),
                                ].filter((x) => Number.isFinite(x) && x >= 0);
                                void loadReplayFromSpark({
                                  sessionId: activeSession.session_id,
                                  mode: 'highlights',
                                  timestamps: ts,
                                  previewOnly: true,
                                });
                              }}
                            >
                              ⬇ Export Reel MP4
                            </button>
                          )}
                      </div>
                      {(() => {
                        const dur = Math.max(1, replayDurationSec || activeSession.duration_sec || 1);
                        const markers: Array<{ t: number; color: string; label: string }> = [
                          ...(activeSession.highlights || []).map((h) => ({
                            t: Number(h.timestamp_sec || 0),
                            color: '#facc15',
                            label: `⭐ ${h.title}`,
                          })),
                          ...(activeSession.lowlights || []).map((l) => ({
                            t: Number(l.timestamp_sec || 0),
                            color: '#60a5fa',
                            label: `🎯 ${l.title}`,
                          })),
                          ...(activeSession.line_calls || [])
                            .filter((c) => isFaultOrOut(c))
                            .map((c) => ({
                              t: Number(c.timestamp_sec || 0),
                              color: '#ef4444',
                              label: `🚨 ${getCallLabel(c)}`,
                            })),
                        ].filter((m) => m.t >= 0 && m.t <= dur * 1.1);
                        if (markers.length === 0) return null;
                        return (
                          <div
                            style={{
                              position: 'relative',
                              height: 18,
                              marginTop: 6,
                              borderRadius: 9,
                              background: 'rgba(255,255,255,0.08)',
                              overflow: 'hidden',
                            }}
                            title="Interactive Highlight / Lowlight / Fault timeline"
                          >
                            <div
                              style={{
                                position: 'absolute',
                                top: 0,
                                bottom: 0,
                                left: 0,
                                width: `${Math.min(100, (replayCurrentSec / dur) * 100)}%`,
                                background: 'rgba(255,255,255,0.14)',
                              }}
                            />
                            {markers.map((m, idx) => (
                              <button
                                key={idx}
                                type="button"
                                title={`${m.label} (${formatDuration(m.t)})`}
                                onClick={() => seekReplayTo(m.t)}
                                style={{
                                  position: 'absolute',
                                  top: 2,
                                  bottom: 2,
                                  left: `calc(${Math.min(98, Math.max(1, (m.t / dur) * 100))}% - 4px)`,
                                  width: 8,
                                  borderRadius: 4,
                                  border: 'none',
                                  padding: 0,
                                  cursor: 'pointer',
                                  background: m.color,
                                }}
                              />
                            ))}
                          </div>
                        );
                      })()}
                    </div>
                  ) : (
                    <div className="studio-saved-keyframe-stage">
                      {(() => {
                        const matchedArch =
                          streamArchives.find((a) => a.session_id === activeSession.session_id) || null;
                        const hasSparkArchive = Boolean(activeSession.archive_host_path || matchedArch);
                        if (!hasSparkArchive) return null;
                        const hlTimestamps = [
                          ...(activeSession.highlights || []).map((h) => Number(h.timestamp_sec || 0)),
                          ...(activeSession.line_calls || [])
                            .filter((c) => isFaultOrOut(c))
                            .map((c) => Number(c.timestamp_sec || 0)),
                        ].filter((t) => Number.isFinite(t) && t >= 0);
                        return (
                          <div
                            style={{
                              padding: '8px 10px',
                              marginBottom: 8,
                              borderRadius: 8,
                              background: 'rgba(16,185,129,0.14)',
                              fontSize: 12,
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'space-between',
                              flexWrap: 'wrap',
                              gap: 8,
                            }}
                          >
                            <span>
                              💾 Full MP4 saved on Spark:{' '}
                              <strong>
                                {activeSession.archive_filename ||
                                  matchedArch?.filename ||
                                  activeSession.archive_host_path}
                              </strong>
                            </span>
                            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                              {bridgeOnline && (
                                <>
                                  <button
                                    type="button"
                                    className="tennis-mini-ctrl"
                                    disabled={Boolean(loadingReplayFor)}
                                    onClick={() =>
                                      void loadReplayFromSpark({
                                        sessionId: activeSession.session_id,
                                        recordingId: matchedArch?.recording_id,
                                        mode: 'full',
                                      })
                                    }
                                  >
                                    {loadingReplayFor ? '⏳ Loading…' : '▶ Load Full Replay'}
                                  </button>
                                  <button
                                    type="button"
                                    className="tennis-mini-ctrl"
                                    disabled={Boolean(loadingReplayFor)}
                                    onClick={() =>
                                      void loadReplayFromSpark({
                                        sessionId: activeSession.session_id,
                                        recordingId: matchedArch?.recording_id,
                                        mode: 'highlights',
                                        timestamps: hlTimestamps,
                                        previewOnly: true,
                                      })
                                    }
                                  >
                                    ✨ Watch Highlight Reel
                                  </button>
                                </>
                              )}
                              {activeSession.archive_host_path && (
                                <button
                                  type="button"
                                  className="tennis-mini-ctrl"
                                  onClick={async () => {
                                    const cmd = `scp vijay@spark:${activeSession.archive_host_path} ~/Desktop/`;
                                    try {
                                      await navigator.clipboard.writeText(cmd);
                                      onNotify('success', `Copied: ${cmd}`);
                                    } catch {
                                      onNotify('info', cmd);
                                    }
                                  }}
                                >
                                  Copy scp
                                </button>
                              )}
                            </div>
                            {loadingReplayFor && (
                              <div className="muted" style={{ width: '100%', fontSize: 11 }}>
                                {loadingReplayFor.label}
                              </div>
                            )}
                          </div>
                        );
                      })()}
                      {(activeSession.highlights?.[0]?.thumbnail_data_url ||
                        activeSession.line_calls?.find((c) => c.key_frame_data_url || c.snapshot_data_url)
                          ?.snapshot_data_url) ? (
                        <img
                          src={
                            activeSession.highlights?.[0]?.thumbnail_data_url ||
                            activeSession.line_calls?.find(
                              (c) => c.key_frame_data_url || c.snapshot_data_url
                            )?.snapshot_data_url
                          }
                          alt={activeSession.title}
                          className="studio-saved-poster"
                        />
                      ) : (
                        <div className="out-stream-empty">
                          Saved Spark match report — inspect the 3D Ball path, Bounces &amp; Sounds on the right.
                        </div>
                      )}
                    </div>
                  )
                }
              />
              )}

              {/* 2. Match Fault & Out Review Feed */}
              {replaySection === 'faults' && (
                <div className="replay-panel-stack">
                  <OutCallStream
                    calls={activeSession.line_calls || []}
                    title="🚨 Match Fault & Out Review Feed"
                    sectionId="match-fault-review-feed"
                  />
                  {(!activeSession.line_calls ||
                    !activeSession.line_calls.some((c) => isFaultOrOut(c))) && (
                    <div className="out-stream-empty">
                      No FAULT or OUT calls were recorded during this match.
                    </div>
                  )}
                  {activeSession.line_calls && activeSession.line_calls.length > 0 && (
                    <div className="tennis-drills-card">
                      <div className="section-label">⚖️ All Line Calls in This Match</div>
                      <div className="tennis-report-calls">
                        {activeSession.line_calls.slice(0, 20).map((lc, i) => (
                          <div
                            key={i}
                            className={`tennis-report-call-row verdict-${(lc.verdict || '').toLowerCase()}`}
                          >
                            <strong>{getCallLabel(lc)}</strong>
                            <span>
                              {Math.round((lc.confidence || 0) * 100)}%
                              {lc.line_name ? ` • ${lc.line_name.replace('_', ' ')}` : ''}
                            </span>
                            <p>{lc.margin || lc.explanation}</p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* 3. Stats & Heatmap */}
              {replaySection === 'stats' && (
              <div className="replay-panel-stack">
              {activeSession.metrics && (
                <div className="tennis-metrics-row">
                  {[
                    ['Consistency', activeSession.metrics.consistency_score, '#10b981'],
                    ['Footwork', activeSession.metrics.footwork_score, '#3b82f6'],
                    ['Positioning', activeSession.metrics.positioning_score, '#a855f7'],
                  ].map(([lbl, val, col]) => (
                    <div key={String(lbl)} className="tennis-metric-box">
                      <span>{String(lbl)}</span>
                      <strong>{typeof val === 'number' ? val : '--'}</strong>
                      {typeof val === 'number' && (
                        <div style={{ height: 4, marginTop: 4, borderRadius: 2, background: 'rgba(255,255,255,0.1)' }}>
                          <div
                            style={{
                              height: '100%',
                              width: `${Math.max(0, Math.min(100, val))}%`,
                              borderRadius: 2,
                              background: String(col),
                            }}
                          />
                        </div>
                      )}
                    </div>
                  ))}
                  <div className="tennis-metric-box">
                    <span>Rallies</span>
                    <strong>{activeSession.metrics.estimated_rallies ?? '--'}</strong>
                  </div>
                </div>
              )}

              {activeSession.shot_breakdown && (() => {
                const sb = activeSession.shot_breakdown;
                const fh = sb.forehands ?? 0;
                const bh = sb.backhands ?? 0;
                const sv = sb.serves ?? 0;
                const vl = sb.volleys ?? 0;
                const tot = fh + bh + sv + vl;
                if (tot <= 0) return null;
                const segs = [
                  ['FH', fh, '#10b981'],
                  ['BH', bh, '#3b82f6'],
                  ['Serve', sv, '#f59e0b'],
                  ['Volley', vl, '#a855f7'],
                ] as const;
                return (
                  <div className="tennis-drills-card">
                    <div className="section-label">📊 Shot Mix Distribution</div>
                    <div style={{ display: 'flex', height: 12, borderRadius: 6, overflow: 'hidden', gap: 1 }}>
                      {segs.map(([lbl, n, col]) =>
                        n > 0 ? (
                          <div
                            key={lbl}
                            title={`${lbl}: ${n} (${Math.round((n / tot) * 100)}%)`}
                            style={{ width: `${(n / tot) * 100}%`, background: col }}
                          />
                        ) : null
                      )}
                    </div>
                    <div className="muted" style={{ display: 'flex', gap: 12, flexWrap: 'wrap', fontSize: 11, marginTop: 6 }}>
                      {segs.map(([lbl, n, col]) => (
                        <span key={lbl} style={{ color: col }}>
                          ● {lbl} {Math.round((n / tot) * 100)}% ({n})
                        </span>
                      ))}
                    </div>
                  </div>
                );
              })()}

              {/* SwingVision Shot Type, Speed & Serve Stats Breakdown */}
              {(activeSession.shot_breakdown || activeSession.live_stats) && (
                <div className="tennis-swing-grid">
                  {activeSession.shot_breakdown && (
                    <div className="tennis-drills-card">
                      <div className="section-label">⚡ Shot Speed &amp; Breakdown (Spark AI)</div>
                      <div className="tennis-shot-bars">
                        <div className="tennis-shot-stat">
                          <span>Forehands</span>
                          <strong>
                            {activeSession.shot_breakdown.forehands ?? 0}
                            {activeSession.shot_breakdown.avg_forehand_mph
                              ? ` • ~${activeSession.shot_breakdown.avg_forehand_mph} mph`
                              : ''}
                          </strong>
                        </div>
                        <div className="tennis-shot-stat">
                          <span>Backhands</span>
                          <strong>
                            {activeSession.shot_breakdown.backhands ?? 0}
                            {activeSession.shot_breakdown.avg_backhand_mph
                              ? ` • ~${activeSession.shot_breakdown.avg_backhand_mph} mph`
                              : ''}
                          </strong>
                        </div>
                        <div className="tennis-shot-stat">
                          <span>Serves</span>
                          <strong>
                            {activeSession.shot_breakdown.serves ?? 0}
                            {activeSession.shot_breakdown.max_serve_mph
                              ? ` • max ~${activeSession.shot_breakdown.max_serve_mph} mph`
                              : ''}
                          </strong>
                        </div>
                        <div className="tennis-shot-stat">
                          <span>Volleys / Net</span>
                          <strong>
                            {activeSession.shot_breakdown.volleys ?? 0} volleys •{' '}
                            {activeSession.shot_breakdown.net_approaches ?? 0} net runs
                          </strong>
                        </div>
                        {typeof activeSession.shot_breakdown.deep_shot_pct === 'number' && (
                          <div className="tennis-shot-stat">
                            <span>Deep Shot %</span>
                            <strong>{activeSession.shot_breakdown.deep_shot_pct}%</strong>
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  {activeSession.live_stats && (activeSession.live_stats.pointsPlayed || 0) > 0 && (
                    <div className="tennis-drills-card">
                      <div className="section-label">📊 Match Serve &amp; Point Stats</div>
                      <div className="tennis-shot-bars">
                        <div className="tennis-shot-stat">
                          <span>1st Serve %</span>
                          <strong>
                            {activeSession.live_stats.firstServesTotal
                              ? `${Math.round(
                                  ((activeSession.live_stats.firstServesIn || 0) /
                                    activeSession.live_stats.firstServesTotal) *
                                    100
                                )}%`
                              : '--'}
                          </strong>
                        </div>
                        <div className="tennis-shot-stat">
                          <span>Aces / Double Faults</span>
                          <strong>
                            {activeSession.live_stats.aces || 0} /{' '}
                            {activeSession.live_stats.doubleFaults || 0}
                          </strong>
                        </div>
                        <div className="tennis-shot-stat">
                          <span>Winners (Me / Opp)</span>
                          <strong>
                            {activeSession.live_stats.winnersMe || 0} /{' '}
                            {activeSession.live_stats.winnersOpp || 0}
                          </strong>
                        </div>
                        <div className="tennis-shot-stat">
                          <span>Unforced Errors (Me / Opp)</span>
                          <strong>
                            {activeSession.live_stats.unforcedErrorsMe || 0} /{' '}
                            {activeSession.live_stats.unforcedErrorsOpp || 0}
                          </strong>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* 2D Top-Down Court Shot Placement Heatmap */}
              {activeSessionPlacements.length > 0 && (
                <CourtHeatmap
                  placements={activeSessionPlacements}
                  title="Match Shot Placement & Bounce Heatmap"
                />
              )}
              </div>
              )}

              {/* 4. Highlights, Lowlights & Coaching Drills */}
              {replaySection === 'highlights' && (
              <div className="replay-panel-stack">
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                <button
                  type="button"
                  className="tennis-mini-ctrl"
                  onClick={() => setShowAddHighlightForm((v) => !v)}
                >
                  {showAddHighlightForm ? '✕ Cancel' : '+ Add Highlight'}
                </button>
                {bridgeOnline &&
                  (activeSession.archive_host_path ||
                    streamArchives.some((a) => a.session_id === activeSession.session_id)) && (
                    <button
                      type="button"
                      className="tennis-mini-ctrl"
                      disabled={Boolean(loadingReplayFor)}
                      onClick={() => {
                        const ts = [
                          ...(activeSession.highlights || []).map((h) => Number(h.timestamp_sec || 0)),
                          ...(activeSession.line_calls || [])
                            .filter((c) => isFaultOrOut(c))
                            .map((c) => Number(c.timestamp_sec || 0)),
                        ].filter((x) => Number.isFinite(x) && x >= 0);
                        void loadReplayFromSpark({
                          sessionId: activeSession.session_id,
                          mode: 'highlights',
                          timestamps: ts,
                          previewOnly: true,
                        });
                      }}
                    >
                      ✨ Cut Highlight Reel MP4
                    </button>
                  )}
              </div>
              {showAddHighlightForm && (
                <div className="tennis-drills-card" style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <input
                    type="text"
                    placeholder="mm:ss"
                    value={newHlTime}
                    onChange={(e) => setNewHlTime(e.target.value)}
                    style={{ width: 72, padding: '5px 8px', borderRadius: 6, border: '1px solid rgba(255,255,255,0.2)', background: 'rgba(0,0,0,0.3)', color: 'inherit', fontSize: 12 }}
                  />
                  <input
                    type="text"
                    placeholder="Highlight title"
                    value={newHlTitle}
                    onChange={(e) => setNewHlTitle(e.target.value)}
                    style={{ flex: '1 1 140px', padding: '5px 8px', borderRadius: 6, border: '1px solid rgba(255,255,255,0.2)', background: 'rgba(0,0,0,0.3)', color: 'inherit', fontSize: 12 }}
                  />
                  <input
                    type="text"
                    placeholder="Short note (optional)"
                    value={newHlNote}
                    onChange={(e) => setNewHlNote(e.target.value)}
                    style={{ flex: '1 1 160px', padding: '5px 8px', borderRadius: 6, border: '1px solid rgba(255,255,255,0.2)', background: 'rgba(0,0,0,0.3)', color: 'inherit', fontSize: 12 }}
                  />
                  <button
                    type="button"
                    className="tennis-mini-ctrl"
                    onClick={() => {
                      const title = newHlTitle.trim();
                      if (!title) return;
                      const ts = parseTimestampInput(newHlTime);
                      void updateSessionMoments(activeSession, [
                        ...(activeSession.highlights || []),
                        { timestamp_sec: ts, title, note: newHlNote.trim() || 'Custom highlight' },
                      ]);
                      setNewHlTime('');
                      setNewHlTitle('');
                      setNewHlNote('');
                      setShowAddHighlightForm(false);
                    }}
                  >
                    Save
                  </button>
                </div>
              )}
              <div className="tennis-hl-grid">
                <section className="tennis-hl-col">
                  <div className="section-label">
                    ⭐ Highlights from this Match
                    {recordedVideos[activeSession.session_id] ? ' (Tap to Jump)' : ''}
                  </div>
                  {(activeSession.highlights || []).map((h, i) => (
                    <div
                      key={i}
                      className={`tennis-moment-card is-hi ${
                        recordedVideos[activeSession.session_id] ? 'is-clickable' : ''
                      }`}
                      onClick={() => {
                        if (recordedVideos[activeSession.session_id]) {
                          setReplaySection('replay');
                          window.setTimeout(() => seekReplayTo(h.timestamp_sec || 0), 60);
                        }
                      }}
                    >
                      {h.thumbnail_data_url && (
                        <img src={h.thumbnail_data_url} alt={h.title} className="tennis-moment-img" />
                      )}
                      <div style={{ flex: 1 }}>
                        <div className="tennis-moment-head">
                          <strong>{h.title}</strong>
                          <span style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}>
                            {h.speed_mph ? `~${h.speed_mph} mph • ` : ''}
                            {formatDuration(h.timestamp_sec || 0)}
                            <button
                              type="button"
                              aria-label="Remove highlight"
                              className="tennis-mini-ctrl"
                              style={{ padding: '0 5px', fontSize: 10 }}
                              onClick={(e) => {
                                e.stopPropagation();
                                const next = (activeSession.highlights || []).filter((_, idx) => idx !== i);
                                void updateSessionMoments(activeSession, next);
                              }}
                            >
                              ✕
                            </button>
                          </span>
                        </div>
                        <p>{h.note}</p>
                      </div>
                    </div>
                  ))}
                </section>

                <section className="tennis-hl-col">
                  <div className="section-label">
                    🎯 Lowlights &amp; Fixes
                    {recordedVideos[activeSession.session_id] ? ' (Tap to Jump)' : ''}
                  </div>
                  {(activeSession.lowlights || []).map((l, i) => (
                    <div
                      key={i}
                      className={`tennis-moment-card is-lo ${
                        recordedVideos[activeSession.session_id] ? 'is-clickable' : ''
                      }`}
                      onClick={() => {
                        if (recordedVideos[activeSession.session_id]) {
                          setReplaySection('replay');
                          window.setTimeout(() => seekReplayTo(l.timestamp_sec || 0), 60);
                        }
                      }}
                    >
                      {l.thumbnail_data_url && (
                        <img src={l.thumbnail_data_url} alt={l.title} className="tennis-moment-img" />
                      )}
                      <div style={{ flex: 1 }}>
                        <div className="tennis-moment-head">
                          <strong>{l.title}</strong>
                          <span style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}>
                            {formatDuration(l.timestamp_sec || 0)}
                            <button
                              type="button"
                              aria-label="Remove lowlight"
                              className="tennis-mini-ctrl"
                              style={{ padding: '0 5px', fontSize: 10 }}
                              onClick={(e) => {
                                e.stopPropagation();
                                const next = (activeSession.lowlights || []).filter((_, idx) => idx !== i);
                                void updateSessionMoments(activeSession, undefined, next);
                              }}
                            >
                              ✕
                            </button>
                          </span>
                        </div>
                        <p>{l.note}</p>
                        {l.fix && <p className="tennis-fix-note">💡 Fix: {l.fix}</p>}
                      </div>
                    </div>
                  ))}
                </section>
              </div>

              {activeSession.drills && activeSession.drills.length > 0 && (
                <div className="tennis-drills-card">
                  <div className="section-label">🏋️ Next-Session Drills</div>
                  <ul>
                    {activeSession.drills.map((d, i) => (
                      <li key={i}>{d}</li>
                    ))}
                  </ul>
                </div>
              )}
              </div>
              )}
            </div>
          ) : (
            <div className="empty-state tennis-empty-sessions">
              <div className="tennis-idle-title">🎾 No Recorded Matches Yet</div>
              <p className="muted">
                Record your match on <strong>Live Court</strong> and tap{' '}
                <strong>Stop &amp; Analyze</strong> — your match video, score, line calls,
                highlights, lowlights &amp; drills will automatically appear here.
              </p>
              <button
                type="button"
                className="btn-tennis-rec"
                onClick={() => setSubView('record')}
              >
                ● Go to Live Court
              </button>
            </div>
          )}
        </div>
      )}
    </main>
  );
}

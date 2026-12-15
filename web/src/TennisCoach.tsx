import React, { useCallback, useEffect, useRef, useState } from 'react';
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
  nativeSpeak,
} from './nativeBridge';
import ChallengeReplay, { type ReplayFrame } from './ChallengeReplay';
import CourtHeatmap from './CourtHeatmap';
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
import type { TennisPreferences } from './settingsStore';
import type { TennisLineCall, TennisSessionRecord, TennisShotPlacement } from './types';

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

type TennisSubView = 'record' | 'sessions';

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

  // Live Court Recording state (strictly OFF until user taps Start Recording)
  const cameraFacing = tennisSettings?.cameraFacing ?? 'user';
  const [simpleCourtScreen, setSimpleCourtScreen] = useState(false);
  const [showPipPreview, setShowPipPreview] = useState(true);
  const [autoCallEnabled, setAutoCallEnabled] = useState(
    tennisSettings?.autoCallEnabled ?? true
  );
  const [voiceEnabled, setVoiceEnabled] = useState(tennisSettings?.voiceEnabled ?? true);
  const [showResetSheet, setShowResetSheet] = useState(false);
  const [showChallengeReplay, setShowChallengeReplay] = useState(false);
  const [challengeFrames, setChallengeFrames] = useState<ReplayFrame[]>([]);
  const [replayRate, setReplayRate] = useState<0.25 | 0.5 | 1 | 1.5>(1);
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
  const [scoreUndoStack, setScoreUndoStack] = useState<TennisMatchScore[]>([]);
  const [recording, setRecording] = useState(false);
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

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const replayVideoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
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

  const speakCallout = useCallback((verdict: string, lineName?: string) => {
    if (!voiceEnabledRef.current) return;
    const lineHint =
      lineName && lineName !== 'unknown' ? ` ${lineName.replace('_', ' ')}` : '';
    const phrase = `${verdict}!${lineHint}`;
    // Native iOS AVSpeechSynthesizer plays loudly even when iPhone ringer switch is muted
    if (nativeSpeak(phrase)) return;
    try {
      if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(phrase);
      utter.rate = 1.08;
      utter.volume = 1.0;
      window.speechSynthesis.speak(utter);
    } catch {
      // ignore speech synthesis restrictions
    }
  }, []);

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
    updateMatchScore((prev) => recordServeFault(prev));
  }, [updateMatchScore]);

  const handleAce = useCallback(() => {
    updateMatchScore((prev) => recordAce(prev));
    onNotify('success', '⚡ ACE recorded!');
  }, [updateMatchScore, onNotify]);

  const openChallengeReplay = useCallback(() => {
    const snap = rollingFramesRef.current.slice(-10);
    if (snap.length > 0) {
      setChallengeFrames(snap);
    }
    setShowChallengeReplay(true);
  }, []);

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
      // For auto-watch polls, ignore UNCLEAR so the last valid IN/OUT stays locked on the big screen
      if (source === 'auto' && (verdict !== 'IN' && verdict !== 'OUT')) {
        return;
      }
      if (source === 'auto' && (call.confidence || 0) < 0.55) {
        return;
      }
      setLiveLineCalls((prev) => [call, ...prev].slice(0, 30));
      if (verdict === 'IN' || verdict === 'OUT') {
        verdictSeqRef.current += 1;
        setLastVerdict({
          call: { ...call, verdict },
          atMs: Date.now(),
          source,
          seq: verdictSeqRef.current,
        });
        // Preserve this rally/bounce frame for post-match Highlights & Lowlights analysis + Challenge Replay
        const snapRing = rollingFramesRef.current.slice(-10);
        if (snapRing.length > 0) {
          setChallengeFrames(snapRing);
          const bounceFrame = snapRing[snapRing.length - 1];
          sessionFramesRef.current.push({
            ...bounceFrame,
            tag: `line_call:${verdict}`,
          });
        }
        nativeHaptic(verdict === 'IN' ? 'success' : 'warning');
        speakCallout(verdict, call.line_name);
      }
    },
    [speakCallout]
  );

  const sampleMotionScore = useCallback((video: HTMLVideoElement): number => {
    const mw = 64;
    const mh = 36;
    let mc = motionCanvasRef.current;
    if (!mc) {
      mc = document.createElement('canvas');
      mc.width = mw;
      mc.height = mh;
      motionCanvasRef.current = mc;
    }
    const mctx = mc.getContext('2d', { willReadFrequently: true });
    if (!mctx) return 0;
    mctx.drawImage(video, 0, 0, mw, mh);
    const data = mctx.getImageData(0, 0, mw, mh).data;
    const cur = new Uint8Array(mw * mh);
    let diffSum = 0;
    const prev = prevLumaRef.current;
    for (let i = 0, p = 0; i < cur.length; i += 1, p += 4) {
      const luma = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8;
      cur[i] = luma;
      if (prev) diffSum += Math.abs(luma - prev[i]);
    }
    prevLumaRef.current = cur;
    return prev ? diffSum / cur.length : 0;
  }, []);

  const captureCurrentFrame = useCallback(
    (tag?: string): RollingFrame | null => {
      const v = videoRef.current;
      if (!v || v.videoWidth === 0 || v.videoHeight === 0) return null;
      const canvas = document.createElement('canvas');
      // 860px @ q=0.70 keeps the yellow tennis ball sharp at 15m while staying well under Firestore's 1 MiB limit
      const maxW = 860;
      const scale = v.videoWidth > maxW ? maxW / v.videoWidth : 1;
      canvas.width = Math.max(2, Math.round(v.videoWidth * scale));
      canvas.height = Math.max(2, Math.round(v.videoHeight * scale));
      const ctx = canvas.getContext('2d');
      if (!ctx) return null;
      // Always capture clean, unobstructed camera frames so DGX Spark reads real painted white court lines directly
      ctx.drawImage(v, 0, 0, canvas.width, canvas.height);

      const ts = Math.max(0, (Date.now() - startedAtRef.current) / 1000);
      const frame: RollingFrame = {
        data_url: canvas.toDataURL('image/jpeg', 0.7),
        timestamp_sec: Number(ts.toFixed(1)),
        label: `t=${ts.toFixed(1)}s`,
      };
      if (tag) {
        frame.tag = tag;
      }
      return frame;
    },
    []
  );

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

  // Rolling ~2.6s bounce burst ring (every 220ms -> catches fast 250ms bounces cleanly!) + lightweight motion detection + clock
  useEffect(() => {
    if (!recording) return;
    const frameTimer = window.setInterval(() => {
      const v = videoRef.current;
      if (v && v.videoWidth > 0) {
        const motion = sampleMotionScore(v);
        if (motion >= 4.2) {
          lastMotionAtRef.current = Date.now();
        }
      }
      const f = captureCurrentFrame();
      if (!f) return;
      const ring = rollingFramesRef.current;
      ring.push(f);
      if (ring.length > 12) ring.shift();
    }, 220);

    const sampleTimer = window.setInterval(() => {
      const f = captureCurrentFrame('auto_sample');
      if (!f) return;
      const list = sessionFramesRef.current;
      list.push(f);
      // Keep up to 24 evenly distributed frames in memory
      if (list.length > 24) {
        // Drop oldest non-tagged auto_sample frame
        const idx = list.findIndex((x) => x.tag === 'auto_sample');
        if (idx >= 0) list.splice(idx, 1);
        else list.shift();
      }
    }, 6000);

    const clockTimer = window.setInterval(() => {
      const now = Date.now();
      setNowMs(now);
      setElapsedSec(Math.floor((now - startedAtRef.current) / 1000));
    }, 1000);

    return () => {
      window.clearInterval(frameTimer);
      window.clearInterval(sampleTimer);
      window.clearInterval(clockTimer);
    };
  }, [recording, captureCurrentFrame, sampleMotionScore]);

  // Continuous Smart Auto Line-Call: checks DGX Spark whenever court play motion is active,
  // keeping the giant IN / OUT court display updated automatically without spamming Telegram.
  useEffect(() => {
    if (!recording || !autoCallEnabled || !bridgeOnline) return;
    let cancelled = false;
    let activeUnsub: (() => void) | null = null;

    const timer = window.setInterval(async () => {
      if (cancelled) return;
      const now = Date.now();
      if (checkingLineRef.current) return;
      if (now - lastAutoSentAtRef.current < 3500) return;
      if (now - lastMotionAtRef.current > 6500) return;
      const latest = sanitizeFramesForFirestore(rollingFramesRef.current.slice(-6), 720_000);
      if (latest.length < 3) return;

      lastAutoSentAtRef.current = now;
      setAutoChecking(true);
      try {
        const reqRef = await addDoc(collection(db, 'tennis_requests'), {
          kind: 'line_call',
          session_id: sessionIdRef.current,
          question:
            'Assess the yellow tennis ball directly against the real painted white court lines visible in these images. Call IN, OUT, or UNCLEAR.',
          court_lines: null,
          frames: latest,
          notify_watch: false,
          auto_watch: true,
          status: 'pending',
          requested_by: userEmail,
          created_at: serverTimestamp(),
        });

        const timeout = window.setTimeout(() => {
          activeUnsub?.();
          activeUnsub = null;
          if (!cancelled) setAutoChecking(false);
        }, 28_000);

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
              recordVerdict(d.result, 'auto');
            }
          }
        });
      } catch {
        if (!cancelled) setAutoChecking(false);
      }
    }, 2000);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
      activeUnsub?.();
      setAutoChecking(false);
    };
  }, [recording, autoCallEnabled, bridgeOnline, userEmail, recordVerdict]);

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

  // Cleanup camera & wake lock on unmount
  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      void releaseWakeLock();
    };
  }, [releaseWakeLock]);

  const startRecording = async (overrideFacing?: 'user' | 'environment') => {
    if (!navigator.mediaDevices?.getUserMedia) {
      onNotify('error', 'Camera recording is not supported in this browser.');
      return;
    }
    const facing = overrideFacing ?? cameraFacing;
    try {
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
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => {});
      }

      recordedChunksRef.current = [];
      rollingFramesRef.current = [];
      sessionFramesRef.current = [];
      prevLumaRef.current = null;
      lastMotionAtRef.current = 0;
      lastAutoSentAtRef.current = 0;
      setLiveLineCalls([]);
      setLastVerdict(null);
      setMarkedMoments([]);
      sessionIdRef.current = `tennis_${Date.now()}`;
      startedAtRef.current = Date.now();
      setNowMs(Date.now());
      setElapsedSec(0);

      const mimeType = MediaRecorder.isTypeSupported('video/mp4')
        ? 'video/mp4'
        : MediaRecorder.isTypeSupported('video/webm;codecs=vp8')
          ? 'video/webm;codecs=vp8'
          : '';
      const mr = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      mr.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) recordedChunksRef.current.push(ev.data);
      };
      mr.start(5000); // Emit chunks every 5s so nothing is lost on interruption
      recorderRef.current = mr;

      await acquireWakeLock();
      // Front camera automatically opens the clean full-screen giant IN/OUT Court Display instantly!
      setSimpleCourtScreen(facing === 'user');
      setRecording(true);
      onNotify(
        'success',
        facing === 'user'
          ? 'Front camera Court Display live — reading painted court lines directly!'
          : 'Recording live — reading painted court lines directly on Spark!'
      );
    } catch (err) {
      onNotify(
        'error',
        err instanceof Error ? err.message : 'Camera permission denied or unavailable.'
      );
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
        source: 'live_record',
        duration_sec: durationSec,
        player_focus: '',
        match_score: matchScorePayload,
        live_stats: scoreSnapshot.stats,
        line_calls: lineCalls.map((c) => ({
          verdict: c.verdict || 'UNCLEAR',
          confidence: Number(c.confidence || 0),
          line_name: c.line_name || '',
          shot_type: c.shot_type || 'unknown',
          est_speed_mph: Number(c.est_speed_mph || 0),
          court_xy: c.court_xy ?? null,
          margin: c.margin || '',
          explanation: c.explanation || '',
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
    const dur = Math.max(1, Math.floor((Date.now() - startedAtRef.current) / 1000));
    const sid = sessionIdRef.current || `tennis_${Date.now()}`;
    setRecording(false);
    setSimpleCourtScreen(false);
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
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;

    if (recordedChunksRef.current.length > 0) {
      const blob = new Blob(recordedChunksRef.current, {
        type: recordedChunksRef.current[0].type || 'video/mp4',
      });
      recordedBlobsRef.current[sid] = blob;
      const blobUrl = URL.createObjectURL(blob);
      setRecordedVideos((prev) => ({ ...prev, [sid]: blobUrl }));
    }

    if (runAnalysis) {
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
    if (!recording || checkingLine || !bridgeOnline) return;
    const rawLatest = rollingFramesRef.current.slice(-6);
    if (rawLatest.length === 0) {
      const single = captureCurrentFrame('line_call');
      if (single) rawLatest.push(single);
    }
    const latest = sanitizeFramesForFirestore(rawLatest, 740_000);
    if (latest.length === 0) return;

    setCheckingLine(true);
    try {
      const reqRef = await addDoc(collection(db, 'tennis_requests'), {
        kind: 'line_call',
        session_id: sessionIdRef.current || `tennis_${Date.now()}`,
        question: 'Assess the ball bounce directly against the real painted white court lines. Was it IN or OUT?',
        court_lines: null,
        frames: latest,
        notify_watch: true,
        status: 'pending',
        requested_by: userEmail,
        created_at: serverTimestamp(),
      });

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

  const inCount = liveLineCalls.filter((c) => c.verdict.toUpperCase() === 'IN').length;
  const outCount = liveLineCalls.filter((c) => c.verdict.toUpperCase() === 'OUT').length;
  const srvPct = firstServePct(matchScore.stats);
  const recentCalls = liveLineCalls
    .filter((c) => c.verdict.toUpperCase() === 'IN' || c.verdict.toUpperCase() === 'OUT')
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

      {subView === 'record' ? (
        <div className="tennis-court-wrap">
          {/* Giant, ultra-simple always-on IN / OUT + Match Scoreboard Court Display (auto-opens on Front Camera) */}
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
                    <div className="tennis-board-verdict">{lastVerdict.call.verdict}</div>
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

          {/* Immediate On-Screen Scoreboard & Line-Call Strip (visible right away — before AND during recording!) */}
          {(!recording || !simpleCourtScreen) && (
            <div className="tennis-immediate-hud">
              <div className={`tennis-imm-call ${boardState}`}>
                <div className="tennis-imm-call-top">
                  <span className="tennis-imm-kicker">LAST BALL</span>
                  <span className="tennis-imm-tally">
                    IN {inCount} • OUT {outCount}
                  </span>
                </div>
                <div className="tennis-imm-verdict">
                  {lastVerdict ? lastVerdict.call.verdict : recording ? 'WATCHING' : 'READY'}
                </div>
                <div className="tennis-imm-sub">
                  {lastVerdict
                    ? `${(lastVerdict.call.line_name || 'court').replace('_', ' ')} • ${Math.round(lastVerdict.call.confidence * 100)}% • ${formatAgo(lastVerdict.atMs, nowMs)}`
                    : recording
                      ? autoCallEnabled
                        ? 'Auto-calling live bounces on Spark'
                        : 'Tap Line Call or ask Watch'
                      : 'Auto-calls live once recording starts'}
                </div>
                {recording && (
                  <button
                    type="button"
                    className="btn-tennis-bigscreen"
                    onClick={() => setSimpleCourtScreen(true)}
                  >
                    📺 Full-Screen IN/OUT
                  </button>
                )}
              </div>

              <div className="tennis-imm-scoreboard">
                <div className="tennis-imm-score-head">
                  <span className="tennis-imm-kicker">
                    {matchScore.courtMode.toUpperCase()} • SET {matchScore.completedSets.length + 1}
                    {ptsDisplay.badge ? ` • ${ptsDisplay.badge}` : ''}
                  </span>
                  <div className="tennis-imm-score-tools">
                    <button
                      type="button"
                      className="tennis-mini-ctrl"
                      onClick={handleSwapSides}
                      title="Swap court ends"
                    >
                      ⇄ Ends
                    </button>
                    <button
                      type="button"
                      className="tennis-mini-ctrl"
                      onClick={handleToggleServer}
                      title="Switch server"
                    >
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
                    {onOpenSettings && (
                      <button
                        type="button"
                        className="tennis-mini-ctrl"
                        onClick={onOpenSettings}
                        title="Open Tennis Coach settings"
                      >
                        ⚙️
                      </button>
                    )}
                  </div>
                </div>

                <div className="tennis-imm-score-grid">
                  <button
                    type="button"
                    className="tennis-imm-player-btn"
                    onClick={() => handlePoint(leftSide)}
                  >
                    <div className="tennis-imm-player-name">
                      {matchScore.server === leftSide ? '🎾 ' : ''}
                      {leftSide === 'me' ? matchScore.meName : matchScore.oppName}
                    </div>
                    <div className="tennis-imm-player-vals">
                      <span className="val-sets">Sets {leftSide === 'me' ? setsWon.me : setsWon.opp}</span>
                      <span className="val-games">{leftSide === 'me' ? matchScore.gamesMe : matchScore.gamesOpp}</span>
                      <span className="val-pts">{leftSide === 'me' ? ptsDisplay.me : ptsDisplay.opp}</span>
                    </div>
                    <div className="tennis-imm-tap-hint">+ Tap for point</div>
                  </button>

                  <button
                    type="button"
                    className="tennis-imm-player-btn"
                    onClick={() => handlePoint(rightSide)}
                  >
                    <div className="tennis-imm-player-name">
                      {matchScore.server === rightSide ? '🎾 ' : ''}
                      {rightSide === 'me' ? matchScore.meName : matchScore.oppName}
                    </div>
                    <div className="tennis-imm-player-vals">
                      <span className="val-sets">Sets {rightSide === 'me' ? setsWon.me : setsWon.opp}</span>
                      <span className="val-games">{rightSide === 'me' ? matchScore.gamesMe : matchScore.gamesOpp}</span>
                      <span className="val-pts">{rightSide === 'me' ? ptsDisplay.me : ptsDisplay.opp}</span>
                    </div>
                    <div className="tennis-imm-tap-hint">+ Tap for point</div>
                  </button>
                </div>

                {/* Quick SwingVision Serve & Shot Stat Buttons */}
                <div className="tennis-quick-stat-row">
                  <button type="button" className="tennis-mini-ctrl" onClick={handleAce}>
                    ⚡ Ace
                  </button>
                  <button type="button" className="tennis-mini-ctrl" onClick={handleServeFault}>
                    {matchScore.serveNumber === 1 ? '⚠️ 1st Fault' : '⚠️ Double Fault'}
                  </button>
                  <button
                    type="button"
                    className="tennis-mini-ctrl"
                    onClick={() => handlePoint('me', 'winner')}
                  >
                    🏆 Winner
                  </button>
                  <button
                    type="button"
                    className="tennis-mini-ctrl"
                    onClick={() => handlePoint('opp', 'error')}
                  >
                    ✖ My Error
                  </button>
                  {recording && (
                    <button
                      type="button"
                      className="tennis-mini-ctrl"
                      onClick={openChallengeReplay}
                    >
                      🔍 Challenge Replay
                    </button>
                  )}
                </div>

                {(matchScore.stats.pointsPlayed > 0 || matchScore.completedSets.length > 0) && (
                  <div className="tennis-imm-sets-bar">
                    {matchScore.completedSets.length > 0 && (
                      <>
                        Sets:{' '}
                        {matchScore.completedSets
                          .map((s) => (matchScore.sidesSwapped ? `${s.opp}-${s.me}` : `${s.me}-${s.opp}`))
                          .join(', ')}
                        {' • '}
                      </>
                    )}
                    {srvPct !== null ? `1st Srv ${srvPct}% • ` : ''}
                    Aces {matchScore.stats.aces} • DF {matchScore.stats.doubleFaults} • Winners{' '}
                    {matchScore.stats.winnersMe}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Keep <video> stably mounted in DOM across Normal <-> Simple Court Display so iOS recording never interrupts */}
          <div
            className={`tennis-viewfinder ${!recording ? 'is-idle' : ''} ${
              recording && simpleCourtScreen && !dimMode ? 'is-pip-court' : ''
            } ${recording && simpleCourtScreen && !showPipPreview ? 'is-pip-hidden' : ''}`}
          >
            <video
              ref={videoRef}
              className="tennis-video"
              autoPlay
              playsInline
              muted
            />

            {!recording && (
              <div className="tennis-idle-overlay">
                <div className="tennis-idle-title">🎾 LineJudge Court</div>
                <p className="muted">
                  Hang your phone on the fence and tap <strong>Start Recording</strong>. All camera,
                  match format, and callout options are configured in <strong>Settings</strong>.
                </p>

                <div className="tennis-config-summary">
                  <span>
                    {cameraFacing === 'user' ? '📱 Front Cam' : '📷 Back Cam'} •{' '}
                    {matchScore.courtMode === 'doubles' ? 'Doubles' : 'Singles'} •{' '}
                    {MATCH_FORMAT_LABELS[matchScore.format]}
                    {matchScore.noAd ? ' • No-Ad' : ''}
                  </span>
                  {onOpenSettings && (
                    <button
                      type="button"
                      className="tennis-config-edit-btn"
                      onClick={onOpenSettings}
                    >
                      ⚙️ Configure
                    </button>
                  )}
                </div>

                <button
                  type="button"
                  className="btn-tennis-rec"
                  onClick={() => void startRecording()}
                >
                  ● Start Recording ({cameraFacing === 'user' ? 'Front Cam' : 'Back Cam'})
                </button>
              </div>
            )}

            {recording && !simpleCourtScreen && (
              <div className="tennis-hud-top">
                <span className="tennis-rec-chip">
                  <span className="rec-dot-pulse" />
                  REC {formatDuration(elapsedSec)}
                </span>
                <span className="tennis-wake-pill">
                  {wakeLockActive ? '☀️ Wake Lock ON • Direct Line Judge' : 'Direct Line Judge'}
                </span>
              </div>
            )}
          </div>

          {recording && !simpleCourtScreen && (
            <>
              <div className="tennis-controls">
                <button
                  type="button"
                  className="btn-tennis-call"
                  disabled={checkingLine || !bridgeOnline}
                  onClick={() => void triggerManualLineCall()}
                >
                  {checkingLine ? 'Checking on Spark...' : '⚖️ Line Call (IN/OUT)'}
                </button>
                <button
                  type="button"
                  className={`btn-cam-ctrl ${autoCallEnabled ? 'is-auto-on' : ''}`}
                  onClick={() => {
                    const next = !autoCallEnabled;
                    setAutoCallEnabled(next);
                    onUpdateTennisSettings?.({ autoCallEnabled: next });
                  }}
                >
                  {autoCallEnabled ? '● Auto Call: ON' : '○ Auto Call: OFF'}
                </button>
                <button
                  type="button"
                  className="btn-cam-ctrl"
                  onClick={() => {
                    const next = !voiceEnabled;
                    setVoiceEnabled(next);
                    onUpdateTennisSettings?.({ voiceEnabled: next });
                  }}
                >
                  {voiceEnabled ? '🔊 Voice: ON' : '🔇 Voice: OFF'}
                </button>
                <button
                  type="button"
                  className="btn-tennis-mark is-hi"
                  onClick={() => markMoment('highlight')}
                >
                  ⭐ Highlight
                </button>
                <button
                  type="button"
                  className="btn-tennis-mark is-lo"
                  onClick={() => markMoment('lowlight')}
                >
                  🎯 Lowlight
                </button>
                <button
                  type="button"
                  className="btn-cam-ctrl"
                  onClick={() => setShowResetSheet(true)}
                >
                  ↻ Reset Score / Match
                </button>
                <button
                  type="button"
                  className="btn-cam-ctrl"
                  onClick={() => setDimMode(true)}
                >
                  🌙 Dim Screen
                </button>
                <button
                  type="button"
                  className="btn-tennis-stop"
                  onClick={() => void stopRecording(true)}
                >
                  ⏹ Stop &amp; Analyze
                </button>
              </div>
            </>
          )}

          {/* In-Screen Reset Sheet (works live while recording without interrupting camera) */}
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
                  <button
                    type="button"
                    className="tennis-reset-opt"
                    onClick={handleResetGame}
                  >
                    <strong>Reset Current Game</strong>
                    <span>Sets points back to 0 - 0 (keeps games &amp; sets)</span>
                  </button>
                  <button
                    type="button"
                    className="tennis-reset-opt"
                    onClick={handleResetSet}
                  >
                    <strong>Reset Current Set</strong>
                    <span>Resets current set games &amp; points to 0 - 0</span>
                  </button>
                  <button
                    type="button"
                    className="tennis-reset-opt"
                    onClick={handleNewSet}
                  >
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
                    <span>Resets score, line calls, marks, clock to 0:00 &amp; re-maps court</span>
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

          {analyzing && (
            <div className="tennis-analyzing-bar">
              <div className="spinner-sm" />
              <span>{analyzeStatus || 'Analyzing your recorded match on DGX Spark...'}</span>
            </div>
          )}

          {livePlacements.length > 0 && !simpleCourtScreen && (
            <CourtHeatmap
              placements={livePlacements}
              title="Live Bounce & Placement Map"
              compact
            />
          )}

          {liveLineCalls.length > 0 && (
            <div className="tennis-calls-strip">
              <div className="section-label">Live Line Calls</div>
              <div className="tennis-calls-grid">
                {liveLineCalls.map((lc, i) => (
                  <div key={i} className={`tennis-call-card verdict-${lc.verdict.toLowerCase()}`}>
                    {lc.snapshot_data_url && (
                      <img src={lc.snapshot_data_url} alt={lc.verdict} className="tennis-call-img" />
                    )}
                    <div className="tennis-call-body">
                      <div className="tennis-call-head">
                        <strong>{lc.verdict}</strong>
                        <span>{Math.round(lc.confidence * 100)}%</span>
                      </div>
                      <p>{lc.explanation}</p>
                      {lc.coaching_tip && <p className="muted">💡 {lc.coaching_tip}</p>}
                    </div>
                  </div>
                ))}
              </div>
            </div>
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
      ) : (
        <div className="tennis-offline-stage">
          {analyzing && (
            <div className="tennis-analyzing-bar">
              <div className="spinner-sm" />
              <span>{analyzeStatus || 'Analyzing your recorded match on DGX Spark...'}</span>
            </div>
          )}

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

              {recordedVideos[activeSession.session_id] && (
                <div className="tennis-replay-card">
                  <div className="tennis-replay-head">
                    <span className="section-label">🎬 Recorded Match Replay</span>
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
                            : `✨ Highlight Reel (${reelClips.length} clips)`}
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
                  />
                  <div className="tennis-speed-bar">
                    <span className="muted" style={{ margin: 0, fontSize: 12 }}>
                      Slow-Mo Speed:
                    </span>
                    {([0.25, 0.5, 1, 1.5] as const).map((sp) => (
                      <button
                        key={sp}
                        type="button"
                        className={`court-filter-pill ${replayRate === sp ? 'is-active' : ''}`}
                        onClick={() => setReplayRate(sp)}
                      >
                        {sp}x
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {activeSession.metrics && (
                <div className="tennis-metrics-row">
                  <div className="tennis-metric-box">
                    <span>Consistency</span>
                    <strong>{activeSession.metrics.consistency_score ?? '--'}</strong>
                  </div>
                  <div className="tennis-metric-box">
                    <span>Footwork</span>
                    <strong>{activeSession.metrics.footwork_score ?? '--'}</strong>
                  </div>
                  <div className="tennis-metric-box">
                    <span>Positioning</span>
                    <strong>{activeSession.metrics.positioning_score ?? '--'}</strong>
                  </div>
                  <div className="tennis-metric-box">
                    <span>Rallies</span>
                    <strong>{activeSession.metrics.estimated_rallies ?? '--'}</strong>
                  </div>
                </div>
              )}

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
                          seekReplayTo(h.timestamp_sec || 0);
                        }
                      }}
                    >
                      {h.thumbnail_data_url && (
                        <img src={h.thumbnail_data_url} alt={h.title} className="tennis-moment-img" />
                      )}
                      <div>
                        <div className="tennis-moment-head">
                          <strong>{h.title}</strong>
                          <span>
                            {h.speed_mph ? `~${h.speed_mph} mph • ` : ''}
                            {formatDuration(h.timestamp_sec || 0)}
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
                          seekReplayTo(l.timestamp_sec || 0);
                        }
                      }}
                    >
                      {l.thumbnail_data_url && (
                        <img src={l.thumbnail_data_url} alt={l.title} className="tennis-moment-img" />
                      )}
                      <div>
                        <div className="tennis-moment-head">
                          <strong>{l.title}</strong>
                          <span>{formatDuration(l.timestamp_sec || 0)}</span>
                        </div>
                        <p>{l.note}</p>
                        {l.fix && <p className="tennis-fix-note">💡 Fix: {l.fix}</p>}
                      </div>
                    </div>
                  ))}
                </section>
              </div>

              {activeSession.line_calls && activeSession.line_calls.length > 0 && (
                <div className="tennis-drills-card">
                  <div className="section-label">⚖️ Line Calls Recorded in this Match</div>
                  <div className="tennis-report-calls">
                    {activeSession.line_calls.slice(0, 12).map((lc, i) => (
                      <div
                        key={i}
                        className={`tennis-report-call-row verdict-${(lc.verdict || '').toLowerCase()}`}
                      >
                        <strong>{lc.verdict}</strong>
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

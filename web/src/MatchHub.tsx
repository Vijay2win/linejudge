import React, { useEffect, useMemo, useRef, useState } from 'react';
import CourtHeatmap from './CourtHeatmap';
import {
  IconBolt,
  IconCamera,
  IconClock,
  IconCoach,
  IconCpu,
  IconDatabase,
  IconDownload,
  IconFlame,
  IconHardDrive,
  IconMoreHorizontal,
  IconPause,
  IconPlay,
  IconRefresh,
  IconShare,
  IconSparkles,
  IconStar,
  IconTrash,
} from './Icons';
import OutCallStream from './OutCallStream';
import RallyAnnotatorModal from './RallyAnnotatorModal';
import {
  downloadAnnotationsJson,
  loadRallyAnnotations,
  mergeRallyAnnotations,
  saveRallyAnnotations,
} from './annotationStore';
import { isNativeIOS, nativeSaveVideoBlob } from './nativeBridge';
import type {
  ArchiveStorageStats,
  RallyAnnotation,
  StoragePolicy,
  StreamArchiveItem,
  TennisHighlightItem,
  TennisLineCall,
  TennisSessionRecord,
  TennisShotPlacement,
} from './types';
import { getLocalVideoStorageStats } from './videoStore';
import { getCallLabel, isFaultOrOut } from './umpireAudio';

export type ReplayMode = 'full' | 'rallies' | 'highlights';

export interface ReplayCacheEntry {
  url: string;
  blob?: Blob;
  filename: string;
  mode: ReplayMode;
  segmentsCount?: number;
  trimmedPct?: number;
}

export interface MatchHubProps {
  sessions: TennisSessionRecord[];
  archives: StreamArchiveItem[];
  storage: ArchiveStorageStats | null;
  loadingArchives: boolean;
  bridgeOnline: boolean;
  analyzing: boolean;
  analyzeStatus: string;
  analyzingRecordingId: string | null;
  cachedSessionIds: string[];
  /** Local full-match object URLs already loaded (keyed by session_id) */
  recordedVideos: Record<string, string>;
  /** Local full-match Blobs for iOS Photos saving (keyed by session_id) */
  recordedBlobsRef: React.MutableRefObject<Record<string, Blob>>;
  /** Per-mode Spark replay cache keyed by `${id}:${mode}` */
  modeReplays: Record<string, ReplayCacheEntry>;
  loadingReplayFor: { key: string; label: string } | null;
  initialSelectedSessionId?: string | null;
  initialDetailTab?: DetailTab;
  onRefreshArchives: () => void;
  onClearDeviceCache: () => void;
  onLoadReplay: (opts: {
    sessionId?: string;
    recordingId?: string;
    mode: ReplayMode;
    timestamps?: number[];
  }) => void;
  onAnalyzeArchive: (arch: StreamArchiveItem) => void;
  onStopLiveArchive: (arch: StreamArchiveItem) => void;
  onUpdateArchive: (
    arch: StreamArchiveItem,
    patch: {
      title?: string;
      starred?: boolean;
      notes?: string;
      tags?: string[];
      court_mode?: string;
      rally_annotations?: RallyAnnotation[];
    }
  ) => void;
  onUpdateStoragePolicy?: (patch: Partial<StoragePolicy>) => void;
  onEnforceStorageCap?: () => void;
  onTranscodeProxy?: (opts: { recordingId?: string; allMissing?: boolean }) => void;
  onHarvestTraining?: (opts: { recordingId?: string; all?: boolean }) => void;
  onExportTrainingManifest?: () => void;
  advancedVideoTools?: boolean;
  onDeleteArchive: (arch: StreamArchiveItem, deleteSession: boolean) => void;
  onDeleteSession: (session: TennisSessionRecord, deleteArchive: boolean) => void;
  onUpdateSessionMoments: (
    session: TennisSessionRecord,
    highlights?: TennisHighlightItem[],
    lowlights?: TennisHighlightItem[]
  ) => void;
  onCopyScp: (hostPath: string) => void;
  onNotify: (kind: 'success' | 'error' | 'info', text: string) => void;
  onOpenChat?: () => void;
  onGoToLiveCourt: () => void;
}

type MasterFilter = 'all' | 'starred' | 'analyzed' | 'needs_analysis';
type MasterSort = 'recent' | 'longest' | 'largest';
export type DetailTab = 'video' | 'stats' | 'court' | 'calls';
type MomentFilter = 'all' | 'highlights' | 'fixes' | 'calls';

interface UnifiedMatch {
  key: string;
  sessionId: string;
  recordingId?: string;
  session: TennisSessionRecord | null;
  archive: StreamArchiveItem | null;
  displayTitle: string;
  subtitleDate: string;
  sortMs: number;
  durationSec: number;
  sizeBytes: number;
  courtMode: string;
  sourceKind: 'live_camera' | 'remote_stream' | 'report';
  isLive: boolean;
  isAnalyzed: boolean;
  isStarred: boolean;
  isCached: boolean;
  grade: string;
  thumbnailUrl?: string;
  lineCallCount: number;
  highlightCount: number;
  lowlightCount: number;
  longestRallySec: number;
  longestRallyShots: number;
  longestRallyStartSec: number;
  fastestShotMph: number;
  fastestShotSec: number;
  hasProxy: boolean;
  proxySizeBytes: number;
  harvested: boolean;
  harvestClipCount: number;
  harvestFrameCount: number;
  hostPath?: string;
  notes: string;
  tags: string[];
}

function fmtBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
  if (bytes >= 1024 ** 4) return `${(bytes / 1024 ** 4).toFixed(1)} TB`;
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  return `${Math.max(0.1, bytes / 1024 ** 2).toFixed(bytes >= 100 * 1024 ** 2 ? 0 : 1)} MB`;
}

function fmtDur(sec: number): string {
  const s = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return h > 0
    ? `${h}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`
    : `${m}:${String(r).padStart(2, '0')}`;
}

function parseTimestampInput(raw: string): number {
  const s = raw.trim();
  if (!s) return 0;
  if (s.includes(':')) {
    const parts = s.split(':').map((p) => Number(p.trim()));
    if (parts.some((n) => !Number.isFinite(n) || n < 0)) return 0;
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  }
  const n = Number(s);
  return Number.isFinite(n) && n >= 0 ? n : 0;
}

function parseTimestampMs(raw?: string | { toMillis?: () => number; seconds?: number } | null): number {
  if (!raw) return 0;
  if (typeof raw === 'object') {
    if (typeof raw.toMillis === 'function') return raw.toMillis();
    if (typeof raw.seconds === 'number') return raw.seconds * 1000;
    return 0;
  }
  const parsed = Date.parse(raw);
  return Number.isFinite(parsed) ? parsed : 0;
}

function parseFilenameDateMs(name?: string): number {
  if (!name) return 0;
  const m = name.match(/(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/);
  if (!m) return 0;
  const dt = new Date(
    Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]), Number(m[5]), Number(m[6]))
  );
  return Number.isFinite(dt.getTime()) ? dt.getTime() : 0;
}

function fmtShortDate(ms: number): string {
  if (!ms) return '';
  const dt = new Date(ms);
  const now = new Date();
  const sameDay =
    dt.getFullYear() === now.getFullYear() &&
    dt.getMonth() === now.getMonth() &&
    dt.getDate() === now.getDate();
  const timeStr = dt.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  if (sameDay) return `Today ${timeStr}`;
  const dateStr = dt.toLocaleDateString([], { month: 'short', day: 'numeric' });
  return `${dateStr}, ${timeStr}`;
}

function isRawFilename(t: string): boolean {
  const s = t.trim();
  if (!s) return true;
  if (/^\d{8}_\d{6}_/.test(s)) return true;
  if (/\.mp4$/i.test(s)) return true;
  if (/^tennis_\d{10,}$/i.test(s)) return true;
  return false;
}

function buildFriendlyTitle(
  rawTitle: string,
  courtMode: string,
  sourceKind: 'live_camera' | 'remote_stream' | 'report',
  dateMs: number
): string {
  if (rawTitle && !isRawFilename(rawTitle)) return rawTitle;
  const modeLabel =
    courtMode === 'singles' ? 'Singles Match' : courtMode === 'doubles' ? 'Doubles Match' : sourceKind === 'live_camera' ? 'Live Match' : 'Court Session';
  const dateLabel = fmtShortDate(dateMs);
  return dateLabel ? `${modeLabel} · ${dateLabel}` : modeLabel;
}

function CourtPlaceholderSvg() {
  return (
    <svg viewBox="0 0 320 180" className="mh-poster-svg" aria-hidden="true">
      <defs>
        <linearGradient id="mh-court-bg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#0f2338" />
          <stop offset="100%" stopColor="#16354d" />
        </linearGradient>
      </defs>
      <rect width="320" height="180" fill="url(#mh-court-bg)" />
      <rect x="46" y="24" width="228" height="132" fill="#1e4970" stroke="rgba(255,255,255,0.65)" strokeWidth="2.5" rx="2" />
      <line x1="46" y1="42" x2="274" y2="42" stroke="rgba(255,255,255,0.45)" strokeWidth="1.5" />
      <line x1="46" y1="138" x2="274" y2="138" stroke="rgba(255,255,255,0.45)" strokeWidth="1.5" />
      <line x1="160" y1="20" x2="160" y2="160" stroke="#eaff2a" strokeWidth="2.2" strokeOpacity="0.85" />
      <line x1="100" y1="42" x2="100" y2="138" stroke="rgba(255,255,255,0.5)" strokeWidth="1.5" />
      <line x1="220" y1="42" x2="220" y2="138" stroke="rgba(255,255,255,0.5)" strokeWidth="1.5" />
      <line x1="100" y1="90" x2="220" y2="90" stroke="rgba(255,255,255,0.45)" strokeWidth="1.5" />
      <circle cx="212" cy="70" r="4" fill="#eaff2a" opacity="0.9" />
    </svg>
  );
}

function buildPlacementsForSession(session: TennisSessionRecord | null): TennisShotPlacement[] {
  if (!session) return [];
  if (session.shot_placements && session.shot_placements.length > 0) {
    return session.shot_placements;
  }
  const derived: TennisShotPlacement[] = [];
  for (const c of session.line_calls || []) {
    if (Array.isArray(c.court_xy) && c.court_xy.length === 2) {
      const lbl = getCallLabel(c);
      derived.push({
        x: c.court_xy[0],
        y: c.court_xy[1],
        shot_type: c.shot_type || 'groundstroke',
        outcome: lbl === 'OUT' || lbl === 'FAULT' ? 'out' : 'in',
        speed_mph: c.est_speed_mph,
      });
    }
  }
  return derived;
}

export default function MatchHub({
  sessions,
  archives,
  storage,
  loadingArchives,
  bridgeOnline,
  analyzing,
  analyzeStatus,
  analyzingRecordingId,
  cachedSessionIds,
  recordedVideos,
  recordedBlobsRef,
  modeReplays,
  loadingReplayFor,
  initialSelectedSessionId,
  initialDetailTab,
  onRefreshArchives,
  onClearDeviceCache,
  onLoadReplay,
  onAnalyzeArchive,
  onStopLiveArchive,
  onUpdateArchive,
  onUpdateStoragePolicy,
  onEnforceStorageCap,
  onTranscodeProxy,
  onHarvestTraining,
  onExportTrainingManifest,
  onDeleteArchive,
  onDeleteSession,
  onUpdateSessionMoments,
  onCopyScp,
  onNotify,
  onOpenChat,
  onGoToLiveCourt,
  advancedVideoTools = true,
}: MatchHubProps) {
  const [selectedKey, setSelectedKey] = useState<string | null>(initialSelectedSessionId || null);
  const [detailTab, setDetailTab] = useState<DetailTab>(initialDetailTab || 'video');
  const [videoMode, setVideoMode] = useState<ReplayMode>('full');
  const [filter, setFilter] = useState<MasterFilter>('all');
  const [sortBy, setSortBy] = useState<MasterSort>('recent');
  const [searchOpen, setSearchOpen] = useState(false);
  const [search, setSearch] = useState('');
  const [storageOpen, setStorageOpen] = useState(false);
  const [deviceCacheStats, setDeviceCacheStats] = useState<{ count: number; totalBytes: number; capBytes: number } | null>(null);
  const [menuOpenKey, setMenuOpenKey] = useState<string | null>(null);
  const [confirmDeleteKey, setConfirmDeleteKey] = useState<string | null>(null);
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState('');
  const [editNotes, setEditNotes] = useState('');
  const [editTags, setEditTags] = useState('');
  const [editMode, setEditMode] = useState<'singles' | 'doubles'>('doubles');

  // Player state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [curSec, setCurSec] = useState(0);
  const [vidDur, setVidDur] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState<0.25 | 0.5 | 1 | 1.5>(1);
  const [momentFilter, setMomentFilter] = useState<MomentFilter>('all');
  const [showAddMoment, setShowAddMoment] = useState(false);
  const [newMomentKind, setNewMomentKind] = useState<'highlight' | 'fix'>('highlight');
  const [newMomentTime, setNewMomentTime] = useState('');
  const [newMomentTitle, setNewMomentTitle] = useState('');
  const [newMomentNote, setNewMomentNote] = useState('');
  const [advMenuOpen, setAdvMenuOpen] = useState(false);
  const [annotatorOpen, setAnnotatorOpen] = useState(false);
  const [annotationEpoch, setAnnotationEpoch] = useState(0);

  useEffect(() => {
    if (initialSelectedSessionId) {
      setSelectedKey(initialSelectedSessionId);
      if (initialDetailTab) setDetailTab(initialDetailTab);
    }
  }, [initialSelectedSessionId, initialDetailTab]);

  useEffect(() => {
    void getLocalVideoStorageStats().then(setDeviceCacheStats);
  }, [cachedSessionIds.length, storageOpen]);

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = rate;
    }
  }, [rate, videoMode, selectedKey]);

  const cachedSet = useMemo(() => new Set(cachedSessionIds), [cachedSessionIds]);

  const unifiedMatches = useMemo<UnifiedMatch[]>(() => {
    const bySession = new Map<string, { session: TennisSessionRecord | null; archive: StreamArchiveItem | null }>();
    for (const s of sessions) {
      bySession.set(s.session_id, { session: s, archive: null });
    }
    for (const a of archives) {
      const existing = bySession.get(a.session_id);
      if (existing) {
        existing.archive = a;
      } else {
        bySession.set(a.session_id, { session: null, archive: a });
      }
    }

    const out: UnifiedMatch[] = [];
    for (const [sid, pair] of bySession.entries()) {
      const { session, archive } = pair;
      const dateMs =
        parseTimestampMs(archive?.started_at) ||
        parseTimestampMs(session?.created_at) ||
        parseFilenameDateMs(archive?.filename || sid);
      const courtMode = (archive?.court_mode || '').toLowerCase();
      const sourceKind: UnifiedMatch['sourceKind'] = archive
        ? archive.source_kind === 'live_camera'
          ? 'live_camera'
          : 'remote_stream'
        : 'report';
      const rawTitle = (archive?.title || session?.title || '').trim();
      const displayTitle = buildFriendlyTitle(rawTitle, courtMode, sourceKind, dateMs);
      const thumbFromSession =
        session?.highlights?.find((h) => h.thumbnail_data_url)?.thumbnail_data_url ||
        session?.line_calls?.find((c) => c.key_frame_data_url || c.snapshot_data_url)?.key_frame_data_url ||
        session?.line_calls?.find((c) => c.snapshot_data_url)?.snapshot_data_url;

      let longestRallySec = Number(archive?.longest_rally_sec || 0);
      let longestRallyShots = Number(archive?.longest_rally_shots || 0);
      let longestRallyStartSec = Number(archive?.longest_rally_start_sec || 0);
      let fastestShotMph = Number(archive?.fastest_shot_mph || session?.shot_breakdown?.max_serve_mph || 0);
      let fastestShotSec = 0;

      for (const r of archive?.rally_annotations || []) {
        const dur = Math.max(0, Number(r.end_sec || 0) - Number(r.start_sec || 0));
        if (dur > longestRallySec) {
          longestRallySec = Number(dur.toFixed(1));
          longestRallyStartSec = Number(Math.max(0, Number(r.start_sec || 0)).toFixed(1));
        }
        const shots = (r.bounces || []).length;
        if (shots > longestRallyShots) longestRallyShots = shots;
      }
      for (const h of session?.highlights || []) {
        if ((h.speed_mph || 0) > fastestShotMph) {
          fastestShotMph = Math.round(h.speed_mph || 0);
          fastestShotSec = Number(h.timestamp_sec || 0);
        }
      }
      for (const c of session?.line_calls || []) {
        if ((c.est_speed_mph || 0) > fastestShotMph) {
          fastestShotMph = Math.round(c.est_speed_mph || 0);
          fastestShotSec = Number(c.timestamp_sec || 0);
        }
      }

      out.push({
        key: sid,
        sessionId: sid,
        recordingId: archive?.recording_id || session?.archive_recording_id,
        session,
        archive,
        displayTitle,
        subtitleDate: fmtShortDate(dateMs),
        sortMs: dateMs,
        durationSec: archive?.duration_sec || session?.duration_sec || 0,
        sizeBytes: archive?.size_bytes || session?.archive_size_bytes || 0,
        courtMode,
        sourceKind,
        isLive: Boolean(archive?.active),
        isAnalyzed: Boolean(session || archive?.analyzed),
        isStarred: Boolean(archive?.starred || session?.starred),
        isCached: cachedSet.has(sid) || Boolean(recordedVideos[sid]),
        grade: session?.overall_grade || archive?.overall_grade || '',
        thumbnailUrl: archive?.thumbnail_data_url || thumbFromSession,
        lineCallCount: Math.max(session?.line_calls?.length || 0, archive?.line_call_count || 0),
        highlightCount: Math.max(session?.highlights?.length || 0, archive?.highlight_count || 0),
        lowlightCount: Math.max(session?.lowlights?.length || 0, archive?.lowlight_count || 0),
        longestRallySec,
        longestRallyShots,
        longestRallyStartSec,
        fastestShotMph,
        fastestShotSec,
        hasProxy: Boolean(archive?.has_proxy),
        proxySizeBytes: Number(archive?.proxy_size_bytes || 0),
        harvested: Boolean(archive?.harvested),
        harvestClipCount: Number(archive?.harvest_clip_count || 0),
        harvestFrameCount: Number(archive?.harvest_frame_count || 0),
        hostPath: archive?.host_path || session?.archive_host_path,
        notes: archive?.notes || session?.notes || '',
        tags: archive?.tags || [],
      });
    }

    return out.sort((a, b) => {
      if (a.isLive !== b.isLive) return a.isLive ? -1 : 1;
      if (b.sortMs !== a.sortMs) return b.sortMs - a.sortMs;
      return b.key.localeCompare(a.key);
    });
  }, [sessions, archives, cachedSet, recordedVideos]);

  const careerRecords = useMemo(() => {
    let longestRally: UnifiedMatch | null = null;
    let fastestShot: UnifiedMatch | null = null;
    let longestMatch: UnifiedMatch | null = null;
    for (const m of unifiedMatches) {
      if (m.longestRallySec > 0 && (!longestRally || m.longestRallySec > longestRally.longestRallySec)) {
        longestRally = m;
      }
      if (m.fastestShotMph > 0 && (!fastestShot || m.fastestShotMph > fastestShot.fastestShotMph)) {
        fastestShot = m;
      }
      if (m.durationSec > 0 && (!longestMatch || m.durationSec > longestMatch.durationSec)) {
        longestMatch = m;
      }
    }
    const ts = storage?.training_summary;
    const harvestedMatches = ts?.harvested_matches ?? unifiedMatches.filter((m) => m.harvested).length;
    const totalRallies = ts?.total_rallies ?? unifiedMatches.reduce((acc, m) => acc + (m.archive?.rally_annotation_count || 0), 0);
    return { longestRally, fastestShot, longestMatch, harvestedMatches, totalRallies };
  }, [unifiedMatches, storage]);

  const filteredMatches = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = unifiedMatches.filter((m) => {
      if (filter === 'starred' && !m.isStarred) return false;
      if (filter === 'analyzed' && !m.isAnalyzed) return false;
      if (filter === 'needs_analysis' && m.isAnalyzed) return false;
      if (!q) return true;
      return [m.displayTitle, m.notes, m.grade, m.courtMode, ...m.tags].join(' ').toLowerCase().includes(q);
    });
    return [...list].sort((a, b) => {
      if (a.isLive !== b.isLive) return a.isLive ? -1 : 1;
      if (sortBy === 'longest') {
        if (b.longestRallySec !== a.longestRallySec) return b.longestRallySec - a.longestRallySec;
        return b.durationSec - a.durationSec;
      }
      if (sortBy === 'largest') {
        return b.sizeBytes - a.sizeBytes;
      }
      if (b.sortMs !== a.sortMs) return b.sortMs - a.sortMs;
      return b.key.localeCompare(a.key);
    });
  }, [unifiedMatches, filter, search, sortBy]);

  const selectedMatch = useMemo(
    () => (selectedKey ? unifiedMatches.find((m) => m.key === selectedKey) || null : null),
    [selectedKey, unifiedMatches]
  );

  // Progress trends across analyzed sessions
  const trends = useMemo(() => {
    const analyzed = sessions.filter((s) => s.metrics);
    if (analyzed.length < 2) return null;
    const avg = (vals: number[]) =>
      vals.length ? Math.round(vals.reduce((a, b) => a + b, 0) / vals.length) : null;
    const cVals = analyzed
      .map((s) => s.metrics?.consistency_score)
      .filter((v): v is number => typeof v === 'number');
    const fVals = analyzed
      .map((s) => s.metrics?.footwork_score)
      .filter((v): v is number => typeof v === 'number');
    const ordered = [...analyzed].reverse().slice(-10);
    return {
      count: analyzed.length,
      latestGrade: analyzed[0]?.overall_grade || '--',
      avgConsistency: avg(cVals),
      avgFootwork: avg(fVals),
      cPts: ordered.map((s) => s.metrics?.consistency_score).filter((v): v is number => typeof v === 'number'),
      fPts: ordered.map((s) => s.metrics?.footwork_score).filter((v): v is number => typeof v === 'number'),
    };
  }, [sessions]);

  const totalBytes = storage?.total_bytes ?? archives.reduce((s, a) => s + (a.size_bytes || 0), 0);
  const mastersBytes = storage?.masters_bytes ?? archives.reduce((s, a) => s + (a.size_bytes || 0), 0);
  const proxiesBytes = storage?.proxies_bytes ?? 0;
  const trainingBytes = storage?.training_bytes ?? 0;
  const capBytes = storage?.cap_bytes ?? 200 * 1024 ** 3;
  const capPct = capBytes > 0 ? Math.min(100, (totalBytes / capBytes) * 100) : 0;
  const mastersPct = capBytes > 0 ? Math.min(100, (mastersBytes / capBytes) * 100) : 0;
  const proxiesPct = capBytes > 0 ? Math.min(100 - mastersPct, (proxiesBytes / capBytes) * 100) : 0;
  const trainingPct = capBytes > 0 ? Math.min(100 - mastersPct - proxiesPct, (trainingBytes / capBytes) * 100) : 0;
  const activePolicy = storage?.policy;

  const beginEdit = (m: UnifiedMatch) => {
    setMenuOpenKey(null);
    setEditingKey(m.key);
    setEditTitle(m.archive?.title || m.session?.title || m.displayTitle);
    setEditNotes(m.notes);
    setEditTags(m.tags.join(', '));
    setEditMode(m.courtMode === 'singles' ? 'singles' : 'doubles');
  };

  const saveEdit = (m: UnifiedMatch) => {
    if (m.archive) {
      onUpdateArchive(m.archive, {
        title: editTitle.trim(),
        notes: editNotes.trim(),
        tags: editTags
          .split(',')
          .map((t) => t.trim())
          .filter(Boolean),
        court_mode: editMode,
      });
    }
    setEditingKey(null);
  };

  const shareSummary = async (m: UnifiedMatch) => {
    const s = m.session;
    const sb = s?.shot_breakdown;
    const lines = [
      `🎾 ${m.displayTitle}${m.grade ? ` — Grade ${m.grade}` : ''}`,
      s?.match_score?.summary ? `Score: ${s.match_score.summary}` : '',
      s?.summary || '',
      sb
        ? `Shots: ${sb.forehands ?? 0} FH / ${sb.backhands ?? 0} BH / ${sb.serves ?? 0} Serves / ${sb.volleys ?? 0} Volleys`
        : '',
      s?.strategy_insights?.estimated_level ? `Level: ${s.strategy_insights.estimated_level}` : '',
    ].filter(Boolean);
    const text = lines.join('\n');
    try {
      await navigator.clipboard.writeText(text);
      onNotify('success', 'Match summary copied!');
    } catch {
      onNotify('info', text);
    }
  };

  const seekTo = (sec: number) => {
    const v = videoRef.current;
    if (!v) return;
    const clamped = Math.max(0, Math.min(v.duration || 1e6, sec));
    v.currentTime = clamped;
    setCurSec(clamped);
  };

  const stepFrame = (deltaSec: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    seekTo(v.currentTime + deltaSec);
  };

  const renderOverflowMenu = (m: UnifiedMatch, inDetail: boolean) => {
    if (menuOpenKey !== m.key) return null;
    const confirming = confirmDeleteKey === m.key;
    return (
      <div className="mh-menu" onClick={(e) => e.stopPropagation()}>
        {m.archive && (
          <button type="button" className="mh-menu-item" onClick={() => beginEdit(m)}>
            Edit Title &amp; Notes
          </button>
        )}
        {m.archive && inDetail && bridgeOnline && !m.isLive && (
          <button
            type="button"
            className="mh-menu-item"
            onClick={() => {
              setMenuOpenKey(null);
              onAnalyzeArchive(m.archive!);
            }}
          >
            {m.isAnalyzed ? 'Re-analyze on Spark' : 'Analyze on Spark'}
          </button>
        )}
        {m.archive && inDetail && bridgeOnline && !m.isLive && onTranscodeProxy && (
          <button
            type="button"
            className="mh-menu-item"
            onClick={() => {
              setMenuOpenKey(null);
              onTranscodeProxy({ recordingId: m.archive!.recording_id });
            }}
          >
            <IconCpu size={14} /> {m.hasProxy ? 'Rebuild 720p Proxy' : 'Build 720p Proxy'}
          </button>
        )}
        {m.archive && bridgeOnline && !m.isLive && onHarvestTraining && (
          <button
            type="button"
            className="mh-menu-item"
            onClick={() => {
              setMenuOpenKey(null);
              onHarvestTraining({ recordingId: m.archive!.recording_id });
            }}
          >
            <IconDatabase size={14} /> {m.harvested ? 'Re-harvest Training Data' : 'Harvest for Training'}
          </button>
        )}
        {inDetail && advancedVideoTools && (
          <button
            type="button"
            className="mh-menu-item"
            onClick={() => {
              setMenuOpenKey(null);
              const replayKey = m.recordingId || m.sessionId;
              const url =
                modeReplays[`${replayKey}:${videoMode}`]?.url ||
                (videoMode === 'full' ? recordedVideos[m.sessionId] : undefined) ||
                recordedVideos[m.sessionId];
              if (!url) {
                onNotify('info', 'Load the match video first to open the annotator.');
                return;
              }
              videoRef.current?.pause();
              setAnnotatorOpen(true);
            }}
          >
            Annotate / Fix Rallies
          </button>
        )}
        {recordedVideos[m.sessionId] && (
          <a
            href={recordedVideos[m.sessionId]}
            download={`${m.sessionId}.mp4`}
            className="mh-menu-item"
            onClick={() => setMenuOpenKey(null)}
          >
            Download MP4
          </a>
        )}
        {m.hostPath && (
          <button
            type="button"
            className="mh-menu-item"
            onClick={() => {
              setMenuOpenKey(null);
              onCopyScp(m.hostPath!);
            }}
          >
            Copy Spark Path
          </button>
        )}
        <div className="mh-menu-sep" />
        {!confirming ? (
          <button
            type="button"
            className="mh-menu-item is-danger"
            onClick={() => setConfirmDeleteKey(m.key)}
          >
            <IconTrash size={14} /> Delete Match
          </button>
        ) : (
          <div className="mh-menu-confirm">
            <div className="mh-menu-confirm-lbl">Delete permanently?</div>
            <div className="mh-menu-confirm-row">
              {m.archive && m.session ? (
                <>
                  <button
                    type="button"
                    className="mh-btn-danger-sm"
                    onClick={() => {
                      setConfirmDeleteKey(null);
                      setMenuOpenKey(null);
                      onDeleteArchive(m.archive!, true);
                      if (inDetail) setSelectedKey(null);
                    }}
                  >
                    Report + MP4
                  </button>
                  <button
                    type="button"
                    className="mh-btn-ghost-sm"
                    onClick={() => {
                      setConfirmDeleteKey(null);
                      setMenuOpenKey(null);
                      onDeleteSession(m.session!, false);
                    }}
                  >
                    Report Only
                  </button>
                </>
              ) : m.archive ? (
                <button
                  type="button"
                  className="mh-btn-danger-sm"
                  onClick={() => {
                    setConfirmDeleteKey(null);
                    setMenuOpenKey(null);
                    onDeleteArchive(m.archive!, true);
                    if (inDetail) setSelectedKey(null);
                  }}
                >
                  Confirm Delete
                </button>
              ) : m.session ? (
                <button
                  type="button"
                  className="mh-btn-danger-sm"
                  onClick={() => {
                    setConfirmDeleteKey(null);
                    setMenuOpenKey(null);
                    onDeleteSession(m.session!, false);
                    if (inDetail) setSelectedKey(null);
                  }}
                >
                  Confirm Delete
                </button>
              ) : null}
              <button
                type="button"
                className="mh-btn-ghost-sm"
                onClick={() => setConfirmDeleteKey(null)}
              >
                Cancel
              </button>
            </div>
          </div>
        )}
      </div>
    );
  };

  const renderEditForm = (m: UnifiedMatch) => {
    if (editingKey !== m.key) return null;
    return (
      <div className="mh-edit-card" onClick={(e) => e.stopPropagation()}>
        <input
          type="text"
          className="mh-input"
          value={editTitle}
          onChange={(e) => setEditTitle(e.target.value)}
          placeholder="Match title"
        />
        <input
          type="text"
          className="mh-input"
          value={editNotes}
          onChange={(e) => setEditNotes(e.target.value)}
          placeholder="Notes (opponent, court, wind…)"
        />
        <div className="mh-edit-row">
          <input
            type="text"
            className="mh-input"
            value={editTags}
            onChange={(e) => setEditTags(e.target.value)}
            placeholder="Tags (comma-separated)"
          />
          <select
            className="mh-select"
            value={editMode}
            onChange={(e) => setEditMode(e.target.value as 'singles' | 'doubles')}
          >
            <option value="doubles">Doubles</option>
            <option value="singles">Singles</option>
          </select>
        </div>
        <div className="mh-edit-actions">
          <button type="button" className="mh-btn-primary-sm" onClick={() => saveEdit(m)}>
            Save Changes
          </button>
          <button type="button" className="mh-btn-ghost-sm" onClick={() => setEditingKey(null)}>
            Cancel
          </button>
        </div>
      </div>
    );
  };

  // ==================== DETAIL VIEW ====================
  if (selectedMatch) {
    const m = selectedMatch;
    const s = m.session;
    const placements = buildPlacementsForSession(s);
    const replayId = m.recordingId || m.sessionId;
    const modeCacheKey = `${replayId}:${videoMode}`;
    const cachedModeEntry = modeReplays[modeCacheKey];
    const activeVideoUrl =
      cachedModeEntry?.url || (videoMode === 'full' ? recordedVideos[m.sessionId] : undefined);
    const activeBlob =
      cachedModeEntry?.blob || (videoMode === 'full' ? recordedBlobsRef.current[m.sessionId] : undefined);
    const isLoadingThisMode =
      loadingReplayFor?.key === modeCacheKey ||
      loadingReplayFor?.key === `${m.sessionId}:${videoMode}` ||
      loadingReplayFor?.key === `${m.recordingId}:${videoMode}`;
    const isAnalyzingThis = analyzingRecordingId !== null && analyzingRecordingId === m.recordingId;
    const effDur = Math.max(1, vidDur || m.durationSec || 1);

    const hlTimestamps = [
      ...(s?.highlights || []).map((h) => Number(h.timestamp_sec || 0)),
      ...(s?.line_calls || []).filter((c) => isFaultOrOut(c)).map((c) => Number(c.timestamp_sec || 0)),
    ].filter((t) => Number.isFinite(t) && t >= 0);

    const rallyTimestamps = [
      ...(s?.highlights || []).map((h) => Number(h.timestamp_sec || 0)),
      ...(s?.lowlights || []).map((l) => Number(l.timestamp_sec || 0)),
      ...(s?.line_calls || []).map((c) => Number(c.timestamp_sec || 0)),
    ].filter((t) => Number.isFinite(t) && t >= 0);

    const allCalls: TennisLineCall[] = s?.line_calls || [];
    const faultCalls = allCalls.filter((c) => isFaultOrOut(c));
    const annStorageKey = m.recordingId || m.sessionId;
    const matchAnnotations = mergeRallyAnnotations(
      loadRallyAnnotations(annStorageKey),
      m.archive?.rally_annotations
    );
    void annotationEpoch;

    // Unified timeline & filterable playlist
    const timelineItems: Array<{
      id: string;
      kind: 'highlight' | 'fix' | 'call';
      t: number;
      color: string;
      badge: string;
      title: string;
      note: string;
      fix?: string;
      speed?: number;
      thumb?: string;
      origIdx: number;
    }> = [];

    (s?.highlights || []).forEach((h, i) => {
      timelineItems.push({
        id: `hi-${i}`,
        kind: 'highlight',
        t: Number(h.timestamp_sec || 0),
        color: '#facc15',
        badge: '⭐',
        title: h.title,
        note: h.note,
        speed: h.speed_mph,
        thumb: h.thumbnail_data_url,
        origIdx: i,
      });
    });
    (s?.lowlights || []).forEach((l, i) => {
      timelineItems.push({
        id: `lo-${i}`,
        kind: 'fix',
        t: Number(l.timestamp_sec || 0),
        color: '#60a5fa',
        badge: '🎯',
        title: l.title,
        note: l.note,
        fix: l.fix,
        thumb: l.thumbnail_data_url,
        origIdx: i,
      });
    });
    faultCalls.forEach((c, i) => {
      timelineItems.push({
        id: `call-${i}`,
        kind: 'call',
        t: Number(c.timestamp_sec || 0),
        color: '#ef4444',
        badge: '🚨',
        title: `${getCallLabel(c)}${c.line_name ? ` · ${c.line_name.replace('_', ' ')}` : ''}`,
        note: c.margin || c.explanation,
        thumb: c.key_frame_data_url || c.snapshot_data_url,
        origIdx: i,
      });
    });
    timelineItems.sort((a, b) => a.t - b.t);

    const visibleMoments = timelineItems.filter((it) => {
      if (momentFilter === 'all') return true;
      if (momentFilter === 'highlights') return it.kind === 'highlight';
      if (momentFilter === 'fixes') return it.kind === 'fix';
      return it.kind === 'call';
    });

    const handleTriggerModeLoad = (mode: ReplayMode) => {
      setVideoMode(mode);
      if (mode === 'full' && (recordedVideos[m.sessionId] || modeReplays[`${replayId}:full`])) return;
      if (modeReplays[`${replayId}:${mode}`]) return;
      if (!bridgeOnline || !m.archive) return;
      onLoadReplay({
        sessionId: m.sessionId,
        recordingId: m.recordingId,
        mode,
        timestamps: mode === 'highlights' ? hlTimestamps : mode === 'rallies' ? rallyTimestamps : undefined,
      });
    };

    return (
      <div
        className="mh-root"
        onClick={() => {
          setMenuOpenKey(null);
          setAdvMenuOpen(false);
        }}
      >
        {analyzing && (
          <div className="tennis-analyzing-bar">
            <div className="spinner-sm" />
            <span>{analyzeStatus || 'Analyzing match on DGX Spark…'}</span>
          </div>
        )}

        {/* Detail Top Bar */}
        <header className="mh-detail-header">
          <button
            type="button"
            className="mh-back-btn"
            onClick={() => {
              setSelectedKey(null);
              setMenuOpenKey(null);
              setConfirmDeleteKey(null);
              setEditingKey(null);
            }}
          >
            ← Matches
          </button>
          <div className="mh-detail-title-wrap">
            <h2 className="mh-detail-title">{m.displayTitle}</h2>
            <div className="mh-detail-sub">
              {m.subtitleDate}
              {m.durationSec > 0 ? ` · ${fmtDur(m.durationSec)}` : ''}
              {m.courtMode ? ` · ${m.courtMode}` : ''}
              {m.grade ? ` · Grade ${m.grade}` : ''}
            </div>
          </div>
          <div className="mh-detail-actions">
            {m.archive && (
              <button
                type="button"
                className="mh-icon-btn"
                aria-label={m.isStarred ? 'Unstar match' : 'Star match'}
                onClick={() => onUpdateArchive(m.archive!, { starred: !m.isStarred })}
              >
                <IconStar size={16} filled={m.isStarred} />
              </button>
            )}
            <button
              type="button"
              className="mh-icon-btn"
              aria-label="Share match summary"
              onClick={() => void shareSummary(m)}
            >
              <IconShare size={15} />
            </button>
            {onOpenChat && (
              <button
                type="button"
                className="mh-icon-btn"
                aria-label="Ask AI Coach"
                onClick={onOpenChat}
              >
                <IconCoach size={15} />
              </button>
            )}
            <div className="mh-menu-anchor">
              <button
                type="button"
                className="mh-icon-btn"
                aria-label="More options"
                onClick={(e) => {
                  e.stopPropagation();
                  setMenuOpenKey(menuOpenKey === m.key ? null : m.key);
                }}
              >
                <IconMoreHorizontal size={16} />
              </button>
              {renderOverflowMenu(m, true)}
            </div>
          </div>
        </header>

        {renderEditForm(m)}

        {/* 4 Detail Tabs */}
        <nav className="mh-tabs" role="tablist" aria-label="Match views">
          {(
            [
              ['video', 'Video'],
              ['stats', 'Stats'],
              ['court', 'Court'],
              ['calls', `Calls${allCalls.length ? ` (${allCalls.length})` : ''}`],
            ] as Array<[DetailTab, string]>
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={detailTab === id}
              className={`mh-tab ${detailTab === id ? 'is-active' : ''}`}
              onClick={() => setDetailTab(id)}
            >
              {label}
            </button>
          ))}
        </nav>

        {/* TAB: VIDEO */}
        {detailTab === 'video' && (
          <div className="mh-section-stack">
            {/* 3-Way SwingVision Mode Switcher */}
            <div className="mh-segmented" role="group" aria-label="Replay mode">
              {(
                [
                  ['full', <><IconPlay size={13} /> Full</>],
                  ['rallies', <><IconBolt size={13} /> Rallies</>],
                  ['highlights', <><IconSparkles size={13} /> Highlights</>],
                ] as Array<[ReplayMode, React.ReactNode]>
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  type="button"
                  className={`mh-seg-btn ${videoMode === mode ? 'is-active' : ''}`}
                  onClick={() => handleTriggerModeLoad(mode)}
                >
                  {label}
                </button>
              ))}
            </div>

            {cachedModeEntry?.mode === 'rallies' && (cachedModeEntry.trimmedPct || 0) > 0 && (
              <div className="mh-rallies-banner">
                Dead time removed — skipped <strong>{Math.round(cachedModeEntry.trimmedPct || 0)}%</strong>
                {cachedModeEntry.segmentsCount ? ` across ${cachedModeEntry.segmentsCount} rallies` : ''}
              </div>
            )}

            {(m.longestRallySec > 0 || m.fastestShotMph > 0 || m.hasProxy || m.harvested) && (
              <div className="mh-detail-records">
                {m.longestRallySec > 0 && (
                  <button
                    type="button"
                    className="mh-record-chip is-interactive"
                    onClick={() => {
                      if (!activeVideoUrl) {
                        onNotify('info', 'Load match video first to jump to the longest rally.');
                        return;
                      }
                      seekTo(m.longestRallyStartSec);
                    }}
                  >
                    <IconFlame size={13} />
                    <span>
                      Longest Rally {m.longestRallySec.toFixed(1)}s
                      {m.longestRallyShots > 0 ? ` · ${m.longestRallyShots} shots` : ''}
                    </span>
                  </button>
                )}
                {m.fastestShotMph > 0 && (
                  <span className="mh-record-chip">
                    <IconBolt size={13} />
                    <span>Fastest {m.fastestShotMph} mph</span>
                  </span>
                )}
                {m.hasProxy && (
                  <span className="mh-record-chip is-ok">
                    <IconCpu size={13} />
                    <span>HQ + Proxy</span>
                  </span>
                )}
                {m.harvested && (
                  <span className="mh-record-chip is-ok">
                    <IconDatabase size={13} />
                    <span>Harvested ({m.harvestClipCount} clips)</span>
                  </span>
                )}
              </div>
            )}

            {/* 16:9 Hero Player */}
            <div className="mh-player-frame">
              {activeVideoUrl ? (
                <video
                  ref={videoRef}
                  src={activeVideoUrl}
                  controls
                  playsInline
                  className="mh-player-video"
                  onTimeUpdate={(e) => setCurSec(e.currentTarget.currentTime)}
                  onLoadedMetadata={(e) => setVidDur(e.currentTarget.duration || 0)}
                  onPlay={() => setPlaying(true)}
                  onPause={() => setPlaying(false)}
                />
              ) : (
                <div className="mh-player-poster">
                  {m.thumbnailUrl ? (
                    <img src={m.thumbnailUrl} alt={m.displayTitle} className="mh-poster-img" />
                  ) : (
                    <CourtPlaceholderSvg />
                  )}
                  <div className="mh-player-overlay">
                    {isLoadingThisMode ? (
                      <div className="mh-loading-pill">
                        <div className="spinner-sm" />
                        <span>{loadingReplayFor?.label || 'Preparing video…'}</span>
                      </div>
                    ) : m.archive && bridgeOnline ? (
                      <button
                        type="button"
                        className="mh-hero-cta"
                        onClick={() =>
                          onLoadReplay({
                            sessionId: m.sessionId,
                            recordingId: m.recordingId,
                            mode: videoMode,
                            timestamps:
                              videoMode === 'highlights'
                                ? hlTimestamps
                                : videoMode === 'rallies'
                                  ? rallyTimestamps
                                  : undefined,
                          })
                        }
                      >
                        {videoMode === 'rallies'
                          ? 'Generate Rallies Only'
                          : videoMode === 'highlights'
                            ? 'Cut Highlight Reel'
                            : 'Load Match Video'}
                      </button>
                    ) : (
                      <div className="mh-loading-pill">
                        {m.archive ? 'Connect Spark bridge to stream MP4' : 'Report saved without MP4 archive'}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* Clean Player Transport Toolbar */}
            {activeVideoUrl && (
              <div className="mh-toolbar">
                <div className="mh-toolbar-group">
                  <button type="button" className="mh-ctrl-btn" onClick={() => seekTo(curSec - 5)}>
                    -5s
                  </button>
                  <button type="button" className="mh-ctrl-btn" onClick={() => stepFrame(-1 / 30)}>
                    ◀ -1f
                  </button>
                  <button
                    type="button"
                    className="mh-ctrl-btn is-accent"
                    onClick={() => {
                      const v = videoRef.current;
                      if (!v) return;
                      if (v.paused) void v.play().catch(() => {});
                      else v.pause();
                    }}
                  >
                    {playing ? <><IconPause size={13} /> Pause</> : <><IconPlay size={13} /> Play</>}
                  </button>
                  <button type="button" className="mh-ctrl-btn" onClick={() => stepFrame(1 / 30)}>
                    +1f ▶
                  </button>
                  <button type="button" className="mh-ctrl-btn" onClick={() => seekTo(curSec + 5)}>
                    +5s
                  </button>
                </div>

                <div className="mh-toolbar-group">
                  {([0.25, 0.5, 1, 1.5] as const).map((r) => (
                    <button
                      key={r}
                      type="button"
                      className={`mh-ctrl-btn ${rate === r ? 'is-selected' : ''}`}
                      onClick={() => setRate(r)}
                    >
                      {r}×
                    </button>
                  ))}
                </div>

                <div className="mh-toolbar-group">
                  {s && (
                    <>
                      <button
                        type="button"
                        className="mh-ctrl-btn"
                        onClick={() => {
                          const t = Number((videoRef.current?.currentTime || 0).toFixed(1));
                          onUpdateSessionMoments(s, [
                            ...(s.highlights || []),
                            { timestamp_sec: t, title: `Highlight @ ${fmtDur(t)}`, note: 'Saved during replay' },
                          ]);
                        }}
                      >
                        ⭐ +Highlight
                      </button>
                      <button
                        type="button"
                        className="mh-ctrl-btn"
                        onClick={() => {
                          const t = Number((videoRef.current?.currentTime || 0).toFixed(1));
                          onUpdateSessionMoments(s, undefined, [
                            ...(s.lowlights || []),
                            { timestamp_sec: t, title: `Review @ ${fmtDur(t)}`, note: 'Flagged during replay' },
                          ]);
                        }}
                      >
                        🎯 +Review
                      </button>
                    </>
                  )}
                  {isNativeIOS() && activeBlob ? (
                    <button
                      type="button"
                      className="mh-ctrl-btn"
                      onClick={async () => {
                        const ok = await nativeSaveVideoBlob(activeBlob, `${m.sessionId}_${videoMode}.mp4`);
                        onNotify(ok ? 'success' : 'error', ok ? 'Saved to Photos!' : 'Could not save to Photos');
                      }}
                    >
                      ⬇ Save MP4
                    </button>
                  ) : (
                    <a
                      href={activeVideoUrl}
                      download={`${m.sessionId}_${videoMode}.mp4`}
                      className="mh-ctrl-btn"
                    >
                      ⬇ Save MP4
                    </a>
                  )}
                  {advancedVideoTools && (
                    <div className="mh-adv-anchor" onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        className={`mh-ctrl-btn ${advMenuOpen || matchAnnotations.length > 0 ? 'is-selected' : ''}`}
                        onClick={() => setAdvMenuOpen((v) => !v)}
                        title="Advanced video tools & human rally corrections"
                      >
                        ⚙️ Advanced{matchAnnotations.length > 0 ? ` (${matchAnnotations.length})` : ''} ▾
                      </button>
                      {advMenuOpen && (
                        <div className="mh-adv-menu">
                          <button
                            type="button"
                            className="live-adv-item"
                            onClick={() => {
                              setAdvMenuOpen(false);
                              videoRef.current?.pause();
                              setAnnotatorOpen(true);
                            }}
                          >
                            <span>🎯 Annotate / Fix Rallies</span>
                            {matchAnnotations.length > 0 && (
                              <span className="live-adv-count">{matchAnnotations.length}</span>
                            )}
                          </button>
                          {matchAnnotations.length > 0 && (
                            <button
                              type="button"
                              className="live-adv-item"
                              onClick={() => {
                                setAdvMenuOpen(false);
                                downloadAnnotationsJson(
                                  m.archive?.filename || `${m.sessionId}.mp4`,
                                  matchAnnotations
                                );
                              }}
                            >
                              <span>⬇ Export Annotations JSON</span>
                            </button>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Real Interactive Color-Coded Moment Timeline (ZERO fake waveforms!) */}
            {timelineItems.length > 0 && (
              <div className="mh-timeline-card">
                <div className="mh-timeline-head">
                  <span>Moment Timeline</span>
                  <div className="mh-timeline-legend">
                    <span style={{ color: '#facc15' }}>● Highlight</span>
                    <span style={{ color: '#60a5fa' }}>● Fix</span>
                    <span style={{ color: '#ef4444' }}>● Call</span>
                  </div>
                </div>
                <div className="mh-timeline-track" role="group" aria-label="Jump to match moment">
                  <div
                    className="mh-timeline-progress"
                    style={{ width: `${Math.min(100, (curSec / effDur) * 100)}%` }}
                  />
                  {timelineItems.map((it) => (
                    <button
                      key={it.id}
                      type="button"
                      className="mh-timeline-dot"
                      title={`${it.badge} ${it.title} (${fmtDur(it.t)})`}
                      style={{
                        left: `calc(${Math.min(98, Math.max(2, (it.t / effDur) * 100))}% - 5px)`,
                        background: it.color,
                      }}
                      onClick={() => {
                        if (activeVideoUrl) seekTo(it.t);
                      }}
                    />
                  ))}
                </div>
              </div>
            )}

            {/* Unanalyzed Archive CTA */}
            {!m.isAnalyzed && m.archive && !m.isLive && (
              <div className="mh-analyze-cta">
                <div>
                  <strong>Ready for AI Analysis</strong>
                  <p className="muted">
                    Run local Spark AI to generate grade, highlights, fixes, shot speeds, strategy insights &amp; drills.
                  </p>
                </div>
                <button
                  type="button"
                  className="mh-btn-lime"
                  disabled={!bridgeOnline || isAnalyzingThis}
                  onClick={() => onAnalyzeArchive(m.archive!)}
                >
                  {isAnalyzingThis ? 'Analyzing…' : '🧠 Analyze Match'}
                </button>
              </div>
            )}

            {/* Filterable Moment Playlist */}
            <div className="mh-playlist-card">
              <div className="mh-playlist-head">
                <div className="mh-filter-row">
                  {(
                    [
                      ['all', `All (${timelineItems.length})`],
                      ['highlights', `⭐ (${s?.highlights?.length || 0})`],
                      ['fixes', `🎯 (${s?.lowlights?.length || 0})`],
                      ['calls', `🚨 (${faultCalls.length})`],
                    ] as Array<[MomentFilter, string]>
                  ).map(([k, lbl]) => (
                    <button
                      key={k}
                      type="button"
                      className={`mh-pill ${momentFilter === k ? 'is-active' : ''}`}
                      onClick={() => setMomentFilter(k)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
                {s && (
                  <button
                    type="button"
                    className="mh-btn-ghost-sm"
                    onClick={() => setShowAddMoment((v) => !v)}
                  >
                    {showAddMoment ? 'Cancel' : '+ Add'}
                  </button>
                )}
              </div>

              {showAddMoment && s && (
                <div className="mh-add-moment">
                  <select
                    className="mh-select"
                    value={newMomentKind}
                    onChange={(e) => setNewMomentKind(e.target.value as 'highlight' | 'fix')}
                  >
                    <option value="highlight">⭐ Highlight</option>
                    <option value="fix">🎯 Fix</option>
                  </select>
                  <input
                    type="text"
                    className="mh-input mh-input-time"
                    placeholder="mm:ss"
                    value={newMomentTime}
                    onChange={(e) => setNewMomentTime(e.target.value)}
                  />
                  <input
                    type="text"
                    className="mh-input"
                    placeholder="Title"
                    value={newMomentTitle}
                    onChange={(e) => setNewMomentTitle(e.target.value)}
                  />
                  <input
                    type="text"
                    className="mh-input"
                    placeholder="Note (optional)"
                    value={newMomentNote}
                    onChange={(e) => setNewMomentNote(e.target.value)}
                  />
                  <button
                    type="button"
                    className="mh-btn-primary-sm"
                    onClick={() => {
                      const title = newMomentTitle.trim();
                      if (!title) return;
                      const ts = parseTimestampInput(newMomentTime || String(Math.floor(curSec)));
                      const item: TennisHighlightItem = {
                        timestamp_sec: ts,
                        title,
                        note: newMomentNote.trim() || (newMomentKind === 'highlight' ? 'Custom highlight' : 'Flagged for review'),
                      };
                      if (newMomentKind === 'highlight') {
                        onUpdateSessionMoments(s, [...(s.highlights || []), item]);
                      } else {
                        onUpdateSessionMoments(s, undefined, [...(s.lowlights || []), item]);
                      }
                      setNewMomentTime('');
                      setNewMomentTitle('');
                      setNewMomentNote('');
                      setShowAddMoment(false);
                    }}
                  >
                    Save
                  </button>
                </div>
              )}

              {visibleMoments.length === 0 ? (
                <div className="mh-empty-inline">
                  {s ? 'No moments in this filter yet.' : 'Analyze this match to extract highlights, fixes, and key calls.'}
                </div>
              ) : (
                <div className="mh-moment-list">
                  {visibleMoments.map((it) => (
                    <div
                      key={it.id}
                      className={`mh-moment-row is-${it.kind} ${activeVideoUrl ? 'is-clickable' : ''}`}
                      onClick={() => {
                        if (activeVideoUrl) seekTo(it.t);
                      }}
                    >
                      {it.thumb && <img src={it.thumb} alt={it.title} className="mh-moment-thumb" />}
                      <div className="mh-moment-body">
                        <div className="mh-moment-top">
                          <strong>
                            {it.badge} {it.title}
                          </strong>
                          <span className="mh-moment-meta">
                            {it.speed ? `~${it.speed} mph · ` : ''}
                            {fmtDur(it.t)}
                          </span>
                        </div>
                        {it.note && <p className="mh-moment-note">{it.note}</p>}
                        {it.fix && <p className="mh-moment-fix">💡 Fix: {it.fix}</p>}
                      </div>
                      {s && it.kind !== 'call' && (
                        <button
                          type="button"
                          className="mh-moment-del"
                          aria-label="Remove moment"
                          onClick={(e) => {
                            e.stopPropagation();
                            if (it.kind === 'highlight') {
                              onUpdateSessionMoments(
                                s,
                                (s.highlights || []).filter((_, i) => i !== it.origIdx)
                              );
                            } else {
                              onUpdateSessionMoments(
                                s,
                                undefined,
                                (s.lowlights || []).filter((_, i) => i !== it.origIdx)
                              );
                            }
                          }}
                        >
                          ✕
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB: STATS */}
        {detailTab === 'stats' && (
          <div className="mh-section-stack">
            {!s ? (
              <div className="mh-analyze-cta">
                <div>
                  <strong>No Stats Yet</strong>
                  <p className="muted">Analyze this match on Spark to unlock shot speeds, KPIs, strategy insights &amp; drills.</p>
                </div>
                {m.archive && (
                  <button
                    type="button"
                    className="mh-btn-lime"
                    disabled={!bridgeOnline || isAnalyzingThis}
                    onClick={() => onAnalyzeArchive(m.archive!)}
                  >
                    {isAnalyzingThis ? 'Analyzing…' : '🧠 Analyze Match'}
                  </button>
                )}
              </div>
            ) : (
              <>
                <div className="mh-summary-card">
                  <div className="mh-summary-text">
                    <h3>Match Summary</h3>
                    <p className="muted">{s.summary}</p>
                    {s.match_score?.summary && (
                      <div className="mh-chip-inline">🏆 {s.match_score.summary}</div>
                    )}
                  </div>
                  <div className="mh-grade-ring">{s.overall_grade}</div>
                </div>

                {/* Hero KPI Meters */}
                {s.metrics && (
                  <div className="mh-kpi-grid">
                    {(
                      [
                        ['Consistency', s.metrics.consistency_score, '#10b981'],
                        ['Footwork', s.metrics.footwork_score, '#3b82f6'],
                        ['Positioning', s.metrics.positioning_score, '#a855f7'],
                      ] as const
                    ).map(([lbl, val, col]) => (
                      <div key={lbl} className="mh-kpi-box">
                        <span className="mh-kpi-lbl">{lbl}</span>
                        <strong className="mh-kpi-val">{typeof val === 'number' ? val : '--'}</strong>
                        <div className="mh-meter">
                          <div
                            className="mh-meter-fill"
                            style={{
                              width: `${typeof val === 'number' ? Math.max(0, Math.min(100, val)) : 0}%`,
                              background: col,
                            }}
                          />
                        </div>
                      </div>
                    ))}
                    <div className="mh-kpi-box">
                      <span className="mh-kpi-lbl">Rallies</span>
                      <strong className="mh-kpi-val">{s.metrics.estimated_rallies ?? '--'}</strong>
                      <span className="mh-kpi-sub">
                        {s.metrics.avg_rally_shots ? `~${s.metrics.avg_rally_shots} shots/rally` : ''}
                      </span>
                    </div>
                  </div>
                )}

                {/* Shot Mix & Speeds */}
                {s.shot_breakdown && (() => {
                  const sb = s.shot_breakdown;
                  const fh = sb.forehands ?? 0;
                  const bh = sb.backhands ?? 0;
                  const sv = sb.serves ?? 0;
                  const vl = sb.volleys ?? 0;
                  const tot = fh + bh + sv + vl;
                  const segs = [
                    ['FH', fh, '#10b981'],
                    ['BH', bh, '#3b82f6'],
                    ['Serve', sv, '#f59e0b'],
                    ['Volley', vl, '#a855f7'],
                  ] as const;
                  return (
                    <div className="mh-card">
                      <div className="section-label">Shot Mix &amp; Speeds</div>
                      {tot > 0 && (
                        <>
                          <div className="mh-shot-bar">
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
                          <div className="mh-shot-legend">
                            {segs.map(([lbl, n, col]) => (
                              <span key={lbl} style={{ color: col }}>
                                ● {lbl} {Math.round((n / tot) * 100)}% ({n})
                              </span>
                            ))}
                          </div>
                        </>
                      )}
                      <div className="mh-stat-rows">
                        <div className="mh-stat-row">
                          <span>Forehand Avg</span>
                          <strong>{sb.avg_forehand_mph ? `~${sb.avg_forehand_mph} mph` : '--'}</strong>
                        </div>
                        <div className="mh-stat-row">
                          <span>Backhand Avg</span>
                          <strong>{sb.avg_backhand_mph ? `~${sb.avg_backhand_mph} mph` : '--'}</strong>
                        </div>
                        <div className="mh-stat-row">
                          <span>Max Serve</span>
                          <strong>{sb.max_serve_mph ? `~${sb.max_serve_mph} mph` : '--'}</strong>
                        </div>
                        <div className="mh-stat-row">
                          <span>Deep Shot %</span>
                          <strong>{typeof sb.deep_shot_pct === 'number' ? `${sb.deep_shot_pct}%` : '--'}</strong>
                        </div>
                        <div className="mh-stat-row">
                          <span>Net Approaches</span>
                          <strong>{sb.net_approaches ?? 0}</strong>
                        </div>
                      </div>
                    </div>
                  );
                })()}

                {/* Live Serve & Point Stats */}
                {s.live_stats && (s.live_stats.pointsPlayed || 0) > 0 && (
                  <div className="mh-card">
                    <div className="section-label">Serve &amp; Point Stats</div>
                    <div className="mh-stat-rows">
                      <div className="mh-stat-row">
                        <span>1st Serve %</span>
                        <strong>
                          {s.live_stats.firstServesTotal
                            ? `${Math.round(((s.live_stats.firstServesIn || 0) / s.live_stats.firstServesTotal) * 100)}%`
                            : '--'}
                        </strong>
                      </div>
                      <div className="mh-stat-row">
                        <span>Aces / Double Faults</span>
                        <strong>
                          {s.live_stats.aces || 0} / {s.live_stats.doubleFaults || 0}
                        </strong>
                      </div>
                      <div className="mh-stat-row">
                        <span>Winners (Me / Opp)</span>
                        <strong>
                          {s.live_stats.winnersMe || 0} / {s.live_stats.winnersOpp || 0}
                        </strong>
                      </div>
                      <div className="mh-stat-row">
                        <span>Unforced Errors (Me / Opp)</span>
                        <strong>
                          {s.live_stats.unforcedErrorsMe || 0} / {s.live_stats.unforcedErrorsOpp || 0}
                        </strong>
                      </div>
                    </div>
                  </div>
                )}

                {/* SwingVision Max Strategy Insights */}
                {s.strategy_insights &&
                  ((s.strategy_insights.winning_patterns?.length || 0) > 0 ||
                    (s.strategy_insights.losing_patterns?.length || 0) > 0 ||
                    s.strategy_insights.estimated_level ||
                    s.strategy_insights.play_style) && (
                    <div className="mh-card mh-strategy-card">
                      <div className="mh-strategy-head">
                        <div className="section-label" style={{ margin: 0 }}>
                          Strategy Insights
                        </div>
                        <div className="mh-strategy-badges">
                          {s.strategy_insights.estimated_level && (
                            <span className="mh-badge-accent">{s.strategy_insights.estimated_level}</span>
                          )}
                          {s.strategy_insights.play_style && (
                            <span className="mh-badge-muted">{s.strategy_insights.play_style}</span>
                          )}
                        </div>
                      </div>
                      <div className="mh-strategy-grid">
                        {(s.strategy_insights.winning_patterns?.length || 0) > 0 && (
                          <div>
                            <div className="mh-strategy-col-title is-win">✅ Winning Patterns</div>
                            <ul className="mh-strategy-list">
                              {s.strategy_insights.winning_patterns!.map((p, i) => (
                                <li key={i}>{p}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                        {(s.strategy_insights.losing_patterns?.length || 0) > 0 && (
                          <div>
                            <div className="mh-strategy-col-title is-lose">🎯 Costing You Points</div>
                            <ul className="mh-strategy-list">
                              {s.strategy_insights.losing_patterns!.map((p, i) => (
                                <li key={i}>{p}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                {/* Drills */}
                {s.drills && s.drills.length > 0 && (
                  <div className="mh-card">
                    <div className="section-label">🏋️ Next-Session Drills</div>
                    <ul className="mh-drill-list">
                      {s.drills.map((d, i) => (
                        <li key={i}>{d}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {/* TAB: COURT */}
        {detailTab === 'court' && (
          <div className="mh-section-stack">
            {placements.length > 0 ? (
              <CourtHeatmap placements={placements} title="Shot Placement & Bounce Map" />
            ) : (
              <div className="mh-empty-card">
                <strong>No Court Bounces Mapped Yet</strong>
                <p className="muted">
                  Analyze this match on Spark or record live line calls to populate the 2D court heatmap.
                </p>
              </div>
            )}
          </div>
        )}

        {/* TAB: CALLS */}
        {detailTab === 'calls' && (
          <div className="mh-section-stack">
            <OutCallStream
              calls={allCalls}
              title="Fault, Out & Net Review"
              sectionId="match-hub-fault-feed"
            />
            {allCalls.length > 0 ? (
              <div className="mh-card">
                <div className="section-label">All Line Calls ({allCalls.length})</div>
                <div className="mh-calls-list">
                  {allCalls.map((lc, i) => {
                    const lbl = getCallLabel(lc);
                    const hasTs = typeof lc.timestamp_sec === 'number' && lc.timestamp_sec >= 0;
                    return (
                      <button
                        key={i}
                        type="button"
                        className={`mh-call-row is-${lbl.toLowerCase()}`}
                        onClick={() => {
                          if (!hasTs) return;
                          setDetailTab('video');
                          window.setTimeout(() => seekTo(lc.timestamp_sec || 0), 80);
                        }}
                      >
                        <strong className="mh-call-lbl">{lbl}</strong>
                        <span className="mh-call-meta">
                          {Math.round((lc.confidence || 0) * 100)}%
                          {lc.line_name ? ` · ${lc.line_name.replace('_', ' ')}` : ''}
                          {hasTs ? ` · ${fmtDur(lc.timestamp_sec || 0)}` : ''}
                        </span>
                        <span className="mh-call-desc">{lc.margin || lc.explanation}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="mh-empty-card">
                <strong>No Line Calls Recorded</strong>
                <p className="muted">Line calls made during this session will appear here with tap-to-jump timestamps.</p>
              </div>
            )}
          </div>
        )}

        {activeVideoUrl && (
          <RallyAnnotatorModal
            open={annotatorOpen}
            videoUrl={activeVideoUrl}
            videoName={m.archive?.filename || `${m.sessionId}.mp4`}
            defaultCourtMode={m.courtMode === 'singles' ? 'singles' : 'doubles'}
            initialTimeSec={curSec}
            initialAnnotations={matchAnnotations}
            aiCalls={allCalls}
            syncLabel={m.archive ? (bridgeOnline ? 'Synced to Spark archive' : 'Saved on this device') : 'Saved on this device'}
            onChangeAnnotations={(next) => {
              saveRallyAnnotations(annStorageKey, next);
              setAnnotationEpoch((n) => n + 1);
              if (m.archive) {
                onUpdateArchive(m.archive, { rally_annotations: next });
              }
            }}
            onClose={() => setAnnotatorOpen(false)}
            onNotify={onNotify}
          />
        )}
      </div>
    );
  }

  // ==================== MASTER VIEW ====================
  return (
    <div className="mh-root" onClick={() => setMenuOpenKey(null)}>
      {analyzing && (
        <div className="tennis-analyzing-bar">
          <div className="spinner-sm" />
          <span>{analyzeStatus || 'Analyzing match on DGX Spark…'}</span>
        </div>
      )}

      {/* Header */}
      <header className="mh-master-header">
        <div className="mh-header-left">
          <h1 className="mh-title">Matches</h1>
          <span className="mh-count-badge">{unifiedMatches.length}</span>
        </div>
        <div className="mh-header-right">
          <button
            type="button"
            className={`mh-icon-btn ${searchOpen ? 'is-active' : ''}`}
            aria-label="Search matches"
            onClick={() => setSearchOpen((v) => !v)}
          >
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <circle cx="11" cy="11" r="7" />
              <line x1="20" y1="20" x2="16.2" y2="16.2" />
            </svg>
          </button>
          <button
            type="button"
            className={`mh-storage-pill ${storageOpen ? 'is-active' : ''}`}
            onClick={() => setStorageOpen((v) => !v)}
            title="200 GB Storage Cap & Training Data"
          >
            <IconHardDrive size={13} />
            <span>
              {fmtBytes(totalBytes)}
              <span className="mh-storage-cap-suffix"> / {Math.round(capBytes / 1024 ** 3)} GB</span>
            </span>
          </button>
          <button
            type="button"
            className="mh-icon-btn"
            aria-label="Refresh matches"
            disabled={loadingArchives}
            onClick={onRefreshArchives}
          >
            <IconRefresh size={15} className={loadingArchives ? 'is-spinning' : ''} />
          </button>
        </div>
      </header>

      {/* Expandable Search */}
      {searchOpen && (
        <div className="mh-search-bar">
          <input
            type="search"
            className="mh-input"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search matches, notes, tags…"
            autoFocus
          />
        </div>
      )}

      {/* Collapsible 200 GB Storage & Training Lab Drawer */}
      {storageOpen && (
        <section className="mh-storage-drawer">
          <div className="mh-storage-top">
            <div>
              <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <IconHardDrive size={14} /> Storage &amp; Training Data
              </strong>
              <div className="muted" style={{ fontSize: 12, marginTop: 2 }}>
                {fmtBytes(totalBytes)} of {Math.round(capBytes / 1024 ** 3)} GB cap ({capPct.toFixed(1)}%)
                {deviceCacheStats ? ` · Device cache ${fmtBytes(deviceCacheStats.totalBytes)} / 1.5 GB` : ''}
              </div>
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {cachedSessionIds.length > 0 && (
                <button type="button" className="mh-btn-ghost-sm" onClick={onClearDeviceCache}>
                  Clear Device Cache ({cachedSessionIds.length})
                </button>
              )}
              <button type="button" className="mh-btn-ghost-sm" onClick={() => setStorageOpen(false)}>
                Done
              </button>
            </div>
          </div>

          <div className="storage-seg-bar" aria-label="Storage breakdown">
            {mastersPct > 0 && <div className="storage-seg is-masters" style={{ width: `${Math.max(1.5, mastersPct)}%` }} />}
            {proxiesPct > 0 && <div className="storage-seg is-proxies" style={{ width: `${Math.max(1, proxiesPct)}%` }} />}
            {trainingPct > 0 && <div className="storage-seg is-training" style={{ width: `${Math.max(1, trainingPct)}%` }} />}
          </div>
          <div className="storage-legend-row">
            <span><i className="storage-dot is-masters" /> HQ Masters {fmtBytes(mastersBytes)}</span>
            <span><i className="storage-dot is-proxies" /> Proxies {fmtBytes(proxiesBytes)}</span>
            <span><i className="storage-dot is-training" /> Training {fmtBytes(trainingBytes)}</span>
          </div>

          <div className="storage-controls-row">
            {onUpdateStoragePolicy && (
              <div className="storage-cap-pills" role="group" aria-label="Storage cap">
                {[50, 100, 150, 200].map((gb) => (
                  <button
                    key={gb}
                    type="button"
                    className={`storage-cap-btn ${Math.round(activePolicy?.max_storage_gb ?? 200) === gb ? 'is-active' : ''}`}
                    disabled={!bridgeOnline}
                    onClick={() => onUpdateStoragePolicy({ max_storage_gb: gb })}
                  >
                    {gb} GB
                  </button>
                ))}
              </div>
            )}
            <div className="storage-actions-row">
              {onHarvestTraining && (
                <button
                  type="button"
                  className="mh-btn-ghost-sm"
                  disabled={!bridgeOnline}
                  onClick={() => onHarvestTraining({ all: true })}
                >
                  <IconDatabase size={12} /> Harvest All
                </button>
              )}
              {onTranscodeProxy && (
                <button
                  type="button"
                  className="mh-btn-ghost-sm"
                  disabled={!bridgeOnline}
                  onClick={() => onTranscodeProxy({ allMissing: true })}
                >
                  <IconCpu size={12} /> Build Proxies
                </button>
              )}
              {onEnforceStorageCap && (
                <button
                  type="button"
                  className="mh-btn-ghost-sm"
                  disabled={!bridgeOnline}
                  onClick={onEnforceStorageCap}
                >
                  Enforce Cap
                </button>
              )}
              {onExportTrainingManifest && (
                <button
                  type="button"
                  className="mh-btn-ghost-sm"
                  disabled={!bridgeOnline}
                  onClick={onExportTrainingManifest}
                >
                  <IconDownload size={12} /> Manifest
                </button>
              )}
            </div>
          </div>

          {archives.length > 0 && (
            <div className="mh-storage-list">
              {archives.slice(0, 6).map((a) => {
                const delKey = `drawer:${a.recording_id}`;
                const confirming = confirmDeleteKey === delKey;
                return (
                  <div key={a.recording_id} className="mh-storage-row">
                    <div className="mh-storage-row-info">
                      <span>{buildFriendlyTitle(a.title || '', a.court_mode || '', a.source_kind === 'live_camera' ? 'live_camera' : 'remote_stream', parseTimestampMs(a.started_at) || parseFilenameDateMs(a.filename))}</span>
                      <span className="muted">
                        {fmtBytes(a.size_bytes)}
                        {a.has_proxy ? ` · Proxy ${fmtBytes(a.proxy_size_bytes || 0)}` : ''}
                        {a.harvested ? ' · Harvested' : ''}
                        {a.protected ? ' · Protected' : ''}
                      </span>
                    </div>
                    {!confirming ? (
                      <button
                        type="button"
                        className="mh-btn-ghost-sm is-danger"
                        onClick={() => setConfirmDeleteKey(delKey)}
                      >
                        Delete
                      </button>
                    ) : (
                      <div style={{ display: 'flex', gap: 4 }}>
                        <button
                          type="button"
                          className="mh-btn-danger-sm"
                          onClick={() => {
                            setConfirmDeleteKey(null);
                            onDeleteArchive(a, true);
                          }}
                        >
                          Confirm
                        </button>
                        <button
                          type="button"
                          className="mh-btn-ghost-sm"
                          onClick={() => setConfirmDeleteKey(null)}
                        >
                          No
                        </button>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* Career Records Strip ("Longest" & Training Data) */}
      {(careerRecords.longestRally || careerRecords.fastestShot || careerRecords.longestMatch || careerRecords.harvestedMatches > 0) && (
        <section className="mh-records-strip" aria-label="Match records">
          <button
            type="button"
            className="mh-record-card"
            disabled={!careerRecords.longestRally}
            onClick={() => {
              const target = careerRecords.longestRally;
              if (!target) return;
              setSelectedKey(target.key);
              setDetailTab('video');
            }}
          >
            <span className="mh-record-lbl"><IconFlame size={13} /> Longest Rally</span>
            <strong className="mh-record-val">
              {careerRecords.longestRally
                ? `${careerRecords.longestRally.longestRallySec.toFixed(1)}s`
                : '--'}
            </strong>
            <span className="mh-record-sub">
              {careerRecords.longestRally
                ? careerRecords.longestRally.longestRallyShots > 0
                  ? `${careerRecords.longestRally.longestRallyShots} shots`
                  : careerRecords.longestRally.displayTitle
                : 'Auto-tracked live'}
            </span>
          </button>

          <button
            type="button"
            className="mh-record-card"
            disabled={!careerRecords.fastestShot}
            onClick={() => {
              const target = careerRecords.fastestShot;
              if (!target) return;
              setSelectedKey(target.key);
              setDetailTab('video');
            }}
          >
            <span className="mh-record-lbl"><IconBolt size={13} /> Fastest Shot</span>
            <strong className="mh-record-val">
              {careerRecords.fastestShot ? `${careerRecords.fastestShot.fastestShotMph} mph` : '--'}
            </strong>
            <span className="mh-record-sub">
              {careerRecords.fastestShot ? careerRecords.fastestShot.displayTitle : 'Estimated on-device'}
            </span>
          </button>

          <button
            type="button"
            className="mh-record-card"
            disabled={!careerRecords.longestMatch}
            onClick={() => {
              const target = careerRecords.longestMatch;
              if (!target) return;
              setSelectedKey(target.key);
              setDetailTab('video');
            }}
          >
            <span className="mh-record-lbl"><IconClock size={13} /> Longest Match</span>
            <strong className="mh-record-val">
              {careerRecords.longestMatch ? fmtDur(careerRecords.longestMatch.durationSec) : '--'}
            </strong>
            <span className="mh-record-sub">
              {careerRecords.longestMatch ? careerRecords.longestMatch.displayTitle : 'HQ archival masters'}
            </span>
          </button>

          <button
            type="button"
            className="mh-record-card"
            onClick={() => setStorageOpen(true)}
          >
            <span className="mh-record-lbl"><IconDatabase size={13} /> Training Set</span>
            <strong className="mh-record-val">
              {careerRecords.harvestedMatches} {careerRecords.harvestedMatches === 1 ? 'match' : 'matches'}
            </strong>
            <span className="mh-record-sub">
              {careerRecords.totalRallies > 0
                ? `${careerRecords.totalRallies} rallies · ${fmtBytes(trainingBytes)}`
                : `${fmtBytes(totalBytes)} / ${Math.round(capBytes / 1024 ** 3)} GB`}
            </span>
          </button>
        </section>
      )}

      {/* 4 Filter Pills + Sort Selector */}
      <div className="mh-filter-bar">
        <div className="mh-filter-row" role="tablist" aria-label="Filter matches">
          {(
            [
              ['all', 'All', null],
              ['starred', 'Starred', <IconStar key="s" size={13} />],
              ['analyzed', 'Analyzed', <IconSparkles key="a" size={13} />],
              ['needs_analysis', 'Unanalyzed', <IconClock key="u" size={13} />],
            ] as Array<[MasterFilter, string, React.ReactNode]>
          ).map(([k, lbl, icon]) => (
            <button
              key={k}
              type="button"
              className={`mh-pill ${filter === k ? 'is-active' : ''}`}
              onClick={() => setFilter(k)}
            >
              {icon}
              <span>{lbl}</span>
            </button>
          ))}
        </div>
        <div className="mh-sort-seg" role="group" aria-label="Sort matches">
          {([['recent', 'Recent'], ['longest', 'Longest'], ['largest', 'Largest']] as Array<[MasterSort, string]>).map(([k, lbl]) => (
            <button
              key={k}
              type="button"
              className={`mh-sort-btn ${sortBy === k ? 'is-active' : ''}`}
              onClick={() => setSortBy(k)}
            >
              {lbl}
            </button>
          ))}
        </div>
      </div>

      {/* Compact Progress Strip */}
      {trends && (
        <section className="mh-trends-strip">
          <div className="mh-trends-kpis">
            <div className="mh-trend-item">
              <span>Latest</span>
              <strong>{trends.latestGrade}</strong>
            </div>
            <div className="mh-trend-item">
              <span>Consistency</span>
              <strong>{trends.avgConsistency ?? '--'}</strong>
            </div>
            <div className="mh-trend-item">
              <span>Footwork</span>
              <strong>{trends.avgFootwork ?? '--'}</strong>
            </div>
            <div className="mh-trend-item">
              <span>Matches</span>
              <strong>{trends.count}</strong>
            </div>
          </div>
          {(trends.cPts.length >= 2 || trends.fPts.length >= 2) && (
            <svg viewBox="0 0 220 40" className="mh-sparkline" aria-hidden="true">
              <line x1="0" y1="36" x2="220" y2="36" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
              {trends.cPts.length >= 2 && (
                <path
                  d={trends.cPts
                    .map((v, i) => {
                      const x = (i / (trends.cPts.length - 1)) * 220;
                      const y = 36 - (Math.max(0, Math.min(100, v)) / 100) * 30;
                      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                  fill="none"
                  stroke="#10b981"
                  strokeWidth="2.5"
                  strokeLinecap="round"
                />
              )}
              {trends.fPts.length >= 2 && (
                <path
                  d={trends.fPts
                    .map((v, i) => {
                      const x = (i / (trends.fPts.length - 1)) * 220;
                      const y = 36 - (Math.max(0, Math.min(100, v)) / 100) * 30;
                      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                  fill="none"
                  stroke="#3b82f6"
                  strokeWidth="2"
                  strokeDasharray="4 3"
                  strokeLinecap="round"
                />
              )}
            </svg>
          )}
        </section>
      )}

      {/* Match Cards Grid */}
      {unifiedMatches.length === 0 ? (
        <div className="mh-empty-card">
          <div className="mh-empty-title">No Recorded Matches Yet</div>
          <p className="muted">
            Record on <strong>Live Court</strong> or attach a shared camera link — your videos, rallies, highlights, and AI coaching reports will appear here.
          </p>
          <button type="button" className="mh-btn-lime" onClick={onGoToLiveCourt}>
            <IconCamera size={16} />
            <span>Open Live Court</span>
          </button>
        </div>
      ) : filteredMatches.length === 0 ? (
        <div className="mh-empty-card">
          <strong>No Matches Found</strong>
          <p className="muted">Try another filter or clear your search.</p>
          <button
            type="button"
            className="mh-btn-ghost-sm"
            onClick={() => {
              setFilter('all');
              setSearch('');
            }}
          >
            Show All Matches
          </button>
        </div>
      ) : (
        <div className="mh-grid">
          {filteredMatches.map((m) => {
            const isAnalyzingThis = analyzingRecordingId !== null && analyzingRecordingId === m.recordingId;
            return (
              <article
                key={m.key}
                className={`mh-card-match ${m.isStarred ? 'is-starred' : ''}`}
                onClick={() => {
                  setSelectedKey(m.key);
                  setDetailTab('video');
                  setVideoMode('full');
                }}
              >
                <div className="mh-poster">
                  {m.thumbnailUrl ? (
                    <img src={m.thumbnailUrl} alt={m.displayTitle} className="mh-poster-img" loading="lazy" />
                  ) : (
                    <CourtPlaceholderSvg />
                  )}
                  <div className="mh-poster-top-left">
                    {m.isLive ? (
                      <span className="mh-badge-live">🔴 LIVE</span>
                    ) : (
                      <span className="mh-badge-dark">
                        {m.sourceKind === 'live_camera'
                          ? 'Live'
                          : m.sourceKind === 'remote_stream'
                            ? 'Stream'
                            : 'Report'}
                        {m.courtMode ? ` · ${m.courtMode === 'singles' ? 'Singles' : 'Doubles'}` : ''}
                      </span>
                    )}
                  </div>
                  <div className="mh-poster-top-right">
                    {m.isAnalyzed && m.grade ? (
                      <span className="mh-badge-grade">{m.grade}</span>
                    ) : (
                      <span className="mh-badge-pending">Needs Analysis</span>
                    )}
                  </div>
                  {m.durationSec > 0 && (
                    <span className="mh-badge-dur">{fmtDur(m.durationSec)}</span>
                  )}
                </div>

                <div className="mh-card-body">
                  <div className="mh-card-title-row">
                    <h3 className="mh-card-title">{m.displayTitle}</h3>
                    {m.archive && (
                      <button
                        type="button"
                        className="mh-star-btn"
                        aria-label={m.isStarred ? 'Unstar match' : 'Star match'}
                        onClick={(e) => {
                          e.stopPropagation();
                          onUpdateArchive(m.archive!, { starred: !m.isStarred });
                        }}
                      >
                        <IconStar size={15} filled={m.isStarred} />
                      </button>
                    )}
                  </div>
                  <div className="mh-card-meta">
                    {[
                      m.sizeBytes > 0 ? fmtBytes(m.sizeBytes) : '',
                      m.hasProxy ? 'HQ+Proxy' : '',
                      m.harvested ? 'Harvested' : '',
                      m.longestRallySec > 0 ? `Longest ${m.longestRallySec.toFixed(1)}s` : '',
                      m.isCached ? 'Cached' : '',
                      m.lineCallCount > 0 ? `${m.lineCallCount} calls` : '',
                      m.highlightCount > 0 ? `${m.highlightCount} highlights` : '',
                    ]
                      .filter(Boolean)
                      .join(' · ')}
                  </div>
                  {m.notes && <p className="mh-card-notes">{m.notes}</p>}
                  {m.tags.length > 0 && (
                    <div className="mh-tag-row">
                      {m.tags.slice(0, 3).map((t) => (
                        <span key={t} className="mh-tag">
                          #{t}
                        </span>
                      ))}
                    </div>
                  )}

                  {renderEditForm(m)}

                  <div className="mh-card-footer" onClick={(e) => e.stopPropagation()}>
                    {m.isLive && m.archive ? (
                      <button
                        type="button"
                        className="mh-btn-danger-sm"
                        onClick={() => onStopLiveArchive(m.archive!)}
                      >
                        ⏹ Stop Recording
                      </button>
                    ) : m.isAnalyzed ? (
                      <button
                        type="button"
                        className="mh-btn-primary-sm"
                        onClick={() => {
                          setSelectedKey(m.key);
                          setDetailTab('video');
                        }}
                      >
                        Open
                      </button>
                    ) : m.archive ? (
                      <button
                        type="button"
                        className="mh-btn-lime-sm"
                        disabled={!bridgeOnline || isAnalyzingThis}
                        onClick={() => onAnalyzeArchive(m.archive!)}
                      >
                        {isAnalyzingThis ? 'Analyzing…' : '🧠 Analyze'}
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="mh-btn-primary-sm"
                        onClick={() => {
                          setSelectedKey(m.key);
                          setDetailTab('stats');
                        }}
                      >
                        Open
                      </button>
                    )}

                    <div className="mh-menu-anchor">
                      <button
                        type="button"
                        className="mh-icon-btn-sm"
                        aria-label="More actions"
                        onClick={() => setMenuOpenKey(menuOpenKey === m.key ? null : m.key)}
                      >
                        ⋯
                      </button>
                      {renderOverflowMenu(m, false)}
                    </div>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}

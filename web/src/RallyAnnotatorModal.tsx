import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  buildAnnotationsExportPayload,
  downloadAnnotationsJson,
  parseImportedAnnotations,
} from './annotationStore';
import type {
  RallyAnnotation,
  RallyBounceAnnotation,
  RallyOutcome,
  TennisLineCall,
} from './types';
import { getCallLabel, isFaultOrOut } from './umpireAudio';

interface OutcomeMeta {
  id: RallyOutcome;
  label: string;
  cat: 'serve' | 'fault' | 'win' | 'let';
  color: string;
}

const OUTCOMES: OutcomeMeta[] = [
  { id: 'serve_fault_net', label: 'Serve Fault — Net', cat: 'serve', color: '#f59e0b' },
  { id: 'serve_fault_long', label: 'Serve Fault — Long', cat: 'serve', color: '#f59e0b' },
  { id: 'serve_fault_wide', label: 'Serve Fault — Wide', cat: 'serve', color: '#f59e0b' },
  { id: 'serve_fault_wrong_box', label: 'Serve Fault — Wrong Box', cat: 'serve', color: '#f59e0b' },
  { id: 'double_fault', label: 'Double Fault', cat: 'fault', color: '#ef4444' },
  { id: 'let', label: 'Let (Replay)', cat: 'let', color: '#a78bfa' },
  { id: 'rally_net', label: 'Rally — Into Net', cat: 'fault', color: '#ef4444' },
  { id: 'rally_out_long', label: 'Rally — Out Long', cat: 'fault', color: '#ef4444' },
  { id: 'rally_out_wide', label: 'Rally — Out Wide', cat: 'fault', color: '#ef4444' },
  { id: 'double_bounce', label: 'Double Bounce', cat: 'fault', color: '#ef4444' },
  { id: 'winner', label: 'Winner / Unreturned', cat: 'win', color: '#22c55e' },
  { id: 'other', label: 'Other / Unclear', cat: 'let', color: '#64748b' },
];

const OUTCOME_MAP = Object.fromEntries(OUTCOMES.map((o) => [o.id, o])) as Record<
  RallyOutcome,
  OutcomeMeta
>;

interface DraftState {
  start_sec: number | null;
  end_sec: number | null;
  court_mode: 'singles' | 'doubles';
  server_side: 'near' | 'far' | 'unknown';
  serve_number: 1 | 2;
  serve_box: 'deuce' | 'ad' | 'unknown';
  outcome: RallyOutcome | null;
  by_side: 'near' | 'far' | 'unknown' | null;
  winner_override: 'auto' | 'near' | 'far' | 'none';
  bounces: RallyBounceAnnotation[];
  notes: string;
}

interface ReviewEditState extends DraftState {
  id: string;
}

interface UndoSnapshot {
  rallies: RallyAnnotation[];
  reviewIdx: number;
  label: string;
}

function isDraftRally(r: RallyAnnotation | null | undefined): boolean {
  return Boolean(r && r.source === 'auto_draft' && !r.verified);
}

function capSide(s: 'near' | 'far' | 'unknown' | null | undefined): string {
  if (s === 'near') return 'Near';
  if (s === 'far') return 'Far';
  return 'Unclear';
}

function makeEmptyDraft(courtMode: 'singles' | 'doubles'): DraftState {
  return {
    start_sec: null,
    end_sec: null,
    court_mode: courtMode,
    server_side: 'unknown',
    serve_number: 1,
    serve_box: 'unknown',
    outcome: null,
    by_side: null,
    winner_override: 'auto',
    bounces: [],
    notes: '',
  };
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function fmtTime(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || !Number.isFinite(sec)) return '--:--.-';
  const clamped = Math.max(0, sec);
  const m = Math.floor(clamped / 60);
  const s = clamped - m * 60;
  return `${String(m).padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`;
}

function deriveWinner(
  outcome: RallyOutcome | null,
  bySide: 'near' | 'far' | 'unknown' | null,
  override: 'auto' | 'near' | 'far' | 'none'
): 'near' | 'far' | null {
  if (override === 'near' || override === 'far') return override;
  if (override === 'none') return null;
  if (!outcome || !bySide || bySide === 'unknown') return null;
  if (outcome === 'let' || outcome === 'other') return null;
  if (outcome === 'winner') return bySide;
  return bySide === 'near' ? 'far' : 'near';
}

export interface RallyAnnotatorModalProps {
  open: boolean;
  videoUrl: string;
  videoName: string;
  defaultCourtMode: 'singles' | 'doubles';
  initialTimeSec?: number;
  initialAnnotations: RallyAnnotation[];
  aiCalls?: TennisLineCall[];
  syncLabel?: string;
  onChangeAnnotations: (next: RallyAnnotation[]) => void;
  onClose: () => void;
  onNotify?: (kind: 'success' | 'error' | 'info', text: string) => void;
}

export default function RallyAnnotatorModal({
  open,
  videoUrl,
  videoName,
  defaultCourtMode,
  initialTimeSec = 0,
  initialAnnotations,
  aiCalls = [],
  syncLabel,
  onChangeAnnotations,
  onClose,
  onNotify,
}: RallyAnnotatorModalProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const importInputRef = useRef<HTMLInputElement | null>(null);
  const didInitSeekRef = useRef(false);
  const wasOpenRef = useRef(false);

  const [rallies, setRallies] = useState<RallyAnnotation[]>(() =>
    [...initialAnnotations].sort((a, b) => a.start_sec - b.start_sec)
  );
  const [draft, setDraft] = useState<DraftState>(() => makeEmptyDraft(defaultCourtMode));
  const [editingId, setEditingId] = useState<string | null>(null);
  const [curTime, setCurTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<0.25 | 0.5 | 1 | 1.5 | 2>(1);
  const [loopEnabled, setLoopEnabled] = useState(false);
  const [listFilter, setListFilter] = useState<'all' | 'draft' | 'verified'>('all');
  const [uiMode, setUiMode] = useState<'review' | 'manual'>('manual');
  const [reviewIdx, setReviewIdx] = useState(0);
  const [reviewBadOpen, setReviewBadOpen] = useState(false);
  const [reviewEdit, setReviewEdit] = useState<ReviewEditState | null>(null);
  const [undoStack, setUndoStack] = useState<UndoSnapshot[]>([]);
  const [localToast, setLocalToast] = useState<string>('');
  const toastTimerRef = useRef<number | null>(null);

  const showMsg = (msg: string, kind: 'success' | 'error' | 'info' = 'info') => {
    setLocalToast(msg);
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setLocalToast(''), 1800);
    if (onNotify && kind !== 'info') onNotify(kind, msg);
  };

  // Sync external list updates without resetting active review state; only reset on false -> true open
  useEffect(() => {
    const sorted = [...initialAnnotations].sort((a, b) => a.start_sec - b.start_sec);
    if (!open) {
      wasOpenRef.current = false;
      didInitSeekRef.current = false;
      return;
    }
    setRallies(sorted);
    if (!wasOpenRef.current) {
      wasOpenRef.current = true;
      const hasDrafts = sorted.some((r) => isDraftRally(r));
      setUiMode(hasDrafts ? 'review' : 'manual');
      setReviewIdx(0);
      setReviewBadOpen(false);
      setReviewEdit(null);
      setUndoStack([]);
      setDraft(makeEmptyDraft(defaultCourtMode));
      setEditingId(null);
      setLoopEnabled(hasDrafts);
      setSpeed(1);
      setCurTime(initialTimeSec || 0);
    }
  }, [open, initialAnnotations, defaultCourtMode, initialTimeSec]);

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = speed;
    }
  }, [speed, open]);

  const seekTo = (sec: number) => {
    const v = videoRef.current;
    const cap = Number.isFinite(v?.duration) && (v?.duration || 0) > 0 ? v!.duration : Infinity;
    const clamped = Math.max(0, Math.min(cap, sec));
    if (v) v.currentTime = clamped;
    setCurTime(clamped);
  };

  const stepBy = (delta: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    seekTo(v.currentTime + delta);
  };

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) void v.play().catch(() => {});
    else v.pause();
  };

  const playSnippet = (r: { start_sec: number; end_sec: number }) => {
    setDraft((prev) => ({ ...prev, start_sec: r.start_sec, end_sec: r.end_sec }));
    setLoopEnabled(true);
    seekTo(r.start_sec);
    void videoRef.current?.play().catch(() => {});
  };

  const stampBounce = () => {
    const t = round1(videoRef.current?.currentTime || curTime || 0);
    setDraft((prev) => ({
      ...prev,
      bounces: [...prev.bounces, { ts_sec: t, side: 'near' as const, call: 'IN' as const }].sort(
        (a, b) => a.ts_sec - b.ts_sec
      ),
    }));
    showMsg(`Stamped bounce at ${fmtTime(t)}`);
  };

  const commitAnnotations = (next: RallyAnnotation[]) => {
    const sorted = [...next].sort((a, b) => a.start_sec - b.start_sec);
    setRallies(sorted);
    onChangeAnnotations(sorted);
  };

  const draftRallies = useMemo(
    () => rallies.filter((r) => isDraftRally(r)),
    [rallies]
  );
  const verifiedRallies = useMemo(
    () => rallies.filter((r) => !isDraftRally(r)),
    [rallies]
  );
  const safeReviewIdx = draftRallies.length > 0 ? Math.max(0, Math.min(draftRallies.length - 1, reviewIdx)) : 0;
  const currentDraft = draftRallies[safeReviewIdx] || null;

  const findVerifiedOverlap = (r: RallyAnnotation | null): RallyAnnotation | null => {
    if (!r) return null;
    for (const v of verifiedRallies) {
      if (v.id === r.id) continue;
      if (r.start_sec < v.end_sec - 0.1 && r.end_sec > v.start_sec + 0.1) return v;
    }
    return null;
  };

  const overlappingDrafts = useMemo(
    () => draftRallies.filter((d) => findVerifiedOverlap(d) !== null),
    [draftRallies, verifiedRallies]
  );
  const currentOverlap = currentDraft ? findVerifiedOverlap(currentDraft) : null;

  const pushUndo = (label: string) => {
    setUndoStack((prev) => [
      ...prev.slice(-29),
      { rallies: rallies.map((r) => ({ ...r, bounces: r.bounces.map((b) => ({ ...b })) })), reviewIdx: safeReviewIdx, label },
    ]);
  };

  const replayReviewClip = (target?: { start_sec: number | null } | null, autoplay = true) => {
    const clip = target || (reviewBadOpen && reviewEdit ? reviewEdit : currentDraft);
    if (!clip || clip.start_sec === null) return;
    setLoopEnabled(true);
    seekTo(Math.max(0, clip.start_sec - 0.4));
    if (autoplay) void videoRef.current?.play().catch(() => {});
  };

  const getActiveHighlightRange = (): { start: number; end: number } | null => {
    if (uiMode === 'review') {
      const target = reviewBadOpen && reviewEdit ? reviewEdit : currentDraft;
      if (target && target.start_sec !== null && target.end_sec !== null && target.end_sec > target.start_sec) {
        return { start: target.start_sec, end: target.end_sec };
      }
      return null;
    }
    if (draft.start_sec !== null && draft.end_sec !== null && draft.end_sec > draft.start_sec) {
      return { start: draft.start_sec, end: draft.end_sec };
    }
    return null;
  };

  const approveCurrentDraft = () => {
    if (!currentDraft) return;
    pushUndo('Mark Good');
    const next = rallies.map((r) =>
      r.id === currentDraft.id ? { ...r, source: 'human' as const, verified: true } : r
    );
    const nextDrafts = next.filter((r) => isDraftRally(r));
    const nextIdx = Math.max(0, Math.min(nextDrafts.length - 1, safeReviewIdx));
    commitAnnotations(next);
    setReviewBadOpen(false);
    setReviewEdit(null);
    setReviewIdx(nextIdx);
    showMsg('✓ Marked Good!', 'success');
    if (nextDrafts[nextIdx]) replayReviewClip(nextDrafts[nextIdx], true);
  };

  const deleteCurrentDraft = (msg = 'Removed draft (Undo available)') => {
    if (!currentDraft) return;
    pushUndo('Delete Draft');
    const next = rallies.filter((r) => r.id !== currentDraft.id);
    const nextDrafts = next.filter((r) => isDraftRally(r));
    const nextIdx = Math.max(0, Math.min(nextDrafts.length - 1, safeReviewIdx));
    commitAnnotations(next);
    setReviewBadOpen(false);
    setReviewEdit(null);
    setReviewIdx(nextIdx);
    showMsg(msg);
    if (nextDrafts[nextIdx]) replayReviewClip(nextDrafts[nextIdx], true);
  };

  const openBadFixPanel = () => {
    if (!currentDraft) return;
    const autoWin = deriveWinner(currentDraft.outcome, currentDraft.by_side, 'auto');
    let override: DraftState['winner_override'] = 'auto';
    if (currentDraft.outcome !== 'let' && currentDraft.outcome !== 'other' && currentDraft.winner_side !== autoWin) {
      override = currentDraft.winner_side === 'near' || currentDraft.winner_side === 'far' ? currentDraft.winner_side : 'none';
    }
    setReviewEdit({
      id: currentDraft.id,
      start_sec: currentDraft.start_sec,
      end_sec: currentDraft.end_sec,
      court_mode: currentDraft.court_mode || defaultCourtMode,
      server_side: currentDraft.server_side || 'unknown',
      serve_number: currentDraft.serve_number || 1,
      serve_box: currentDraft.serve_box || 'unknown',
      outcome: currentDraft.outcome,
      by_side: currentDraft.by_side || 'unknown',
      winner_override: override,
      bounces: (currentDraft.bounces || []).map((b) => ({ ...b })),
      notes: currentDraft.notes || '',
    });
    setReviewBadOpen(true);
  };

  const saveBadFix = () => {
    if (!reviewEdit) return;
    if (reviewEdit.start_sec === null || reviewEdit.end_sec === null || reviewEdit.end_sec <= reviewEdit.start_sec) {
      showMsg('End time must be after Start time');
      return;
    }
    if (!reviewEdit.outcome) {
      showMsg('Pick how the point actually ended');
      return;
    }
    if (!reviewEdit.by_side) {
      showMsg('Pick who made the fault / winner');
      return;
    }
    pushUndo('Fix Draft');
    const updated: RallyAnnotation = {
      id: reviewEdit.id,
      video_file: videoName || undefined,
      start_sec: round1(reviewEdit.start_sec),
      end_sec: round1(reviewEdit.end_sec),
      court_mode: reviewEdit.court_mode,
      server_side: reviewEdit.server_side,
      serve_number: reviewEdit.serve_number,
      serve_box: reviewEdit.serve_box,
      outcome: reviewEdit.outcome,
      by_side: reviewEdit.by_side,
      winner_side: deriveWinner(reviewEdit.outcome, reviewEdit.by_side, reviewEdit.winner_override),
      bounces: [...reviewEdit.bounces]
        .sort((a, b) => a.ts_sec - b.ts_sec)
        .map((b) => ({ ts_sec: round1(b.ts_sec), side: b.side, call: b.call })),
      notes: reviewEdit.notes.trim().slice(0, 300),
      created_at: new Date().toISOString(),
      source: 'human',
      verified: true,
    };
    const next = rallies.map((r) => (r.id === reviewEdit.id ? updated : r));
    const nextDrafts = next.filter((r) => isDraftRally(r));
    const nextIdx = Math.max(0, Math.min(nextDrafts.length - 1, safeReviewIdx));
    commitAnnotations(next);
    setReviewBadOpen(false);
    setReviewEdit(null);
    setReviewIdx(nextIdx);
    showMsg('✓ Fix saved!', 'success');
    if (nextDrafts[nextIdx]) replayReviewClip(nextDrafts[nextIdx], true);
  };

  const cleanOverlappingDrafts = () => {
    const overlapIds = new Set(overlappingDrafts.map((d) => d.id));
    if (overlapIds.size === 0) return;
    pushUndo(`Remove ${overlapIds.size} duplicates`);
    const next = rallies.filter((r) => !overlapIds.has(r.id));
    const nextDrafts = next.filter((r) => isDraftRally(r));
    const nextIdx = Math.max(0, Math.min(nextDrafts.length - 1, safeReviewIdx));
    commitAnnotations(next);
    setReviewBadOpen(false);
    setReviewEdit(null);
    setReviewIdx(nextIdx);
    showMsg(`Removed ${overlapIds.size} duplicate draft${overlapIds.size === 1 ? '' : 's'}`, 'success');
  };

  const undoLastReviewAction = () => {
    if (undoStack.length === 0) return;
    const snap = undoStack[undoStack.length - 1];
    setUndoStack((prev) => prev.slice(0, -1));
    commitAnnotations(snap.rallies);
    setReviewIdx(snap.reviewIdx);
    setReviewBadOpen(false);
    setReviewEdit(null);
    showMsg(`↩ Undid: ${snap.label}`);
    const restoredDrafts = snap.rallies.filter((r) => isDraftRally(r));
    const target = restoredDrafts[Math.max(0, Math.min(restoredDrafts.length - 1, snap.reviewIdx))];
    if (target) replayReviewClip(target, false);
  };

  const saveDraft = () => {
    if (draft.start_sec === null || draft.end_sec === null) {
      showMsg('Mark Start [I] and End [O] first');
      return;
    }
    if (draft.end_sec <= draft.start_sec) {
      showMsg('End time must be after Start time');
      return;
    }
    if (!draft.outcome) {
      showMsg('Pick why the point ended');
      return;
    }
    if (!draft.by_side) {
      showMsg('Pick which side (Near / Far / Unclear)');
      return;
    }
    const record: RallyAnnotation = {
      id: editingId || `r_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
      video_file: videoName || undefined,
      start_sec: round1(draft.start_sec),
      end_sec: round1(draft.end_sec),
      court_mode: draft.court_mode,
      server_side: draft.server_side,
      serve_number: draft.serve_number,
      serve_box: draft.serve_box,
      outcome: draft.outcome,
      by_side: draft.by_side,
      winner_side: deriveWinner(draft.outcome, draft.by_side, draft.winner_override),
      bounces: [...draft.bounces]
        .sort((a, b) => a.ts_sec - b.ts_sec)
        .map((b) => ({ ts_sec: round1(b.ts_sec), side: b.side, call: b.call })),
      notes: draft.notes.trim().slice(0, 300),
      created_at: new Date().toISOString(),
      source: 'human',
      verified: true,
    };
    const next = editingId
      ? rallies.map((r) => (r.id === editingId ? record : r))
      : [...rallies, record];
    commitAnnotations(next);
    showMsg(editingId ? 'Rally updated!' : `Saved rally #${next.length}!`, 'success');
    const keepMode = draft.court_mode;
    setEditingId(null);
    setDraft(makeEmptyDraft(keepMode));
  };

  const loadForEdit = (r: RallyAnnotation) => {
    setEditingId(r.id);
    const autoWin = deriveWinner(r.outcome, r.by_side, 'auto');
    let override: DraftState['winner_override'] = 'auto';
    if (r.outcome !== 'let' && r.outcome !== 'other' && r.winner_side !== autoWin) {
      override = r.winner_side === 'near' || r.winner_side === 'far' ? r.winner_side : 'none';
    }
    setDraft({
      start_sec: r.start_sec,
      end_sec: r.end_sec,
      court_mode: r.court_mode || defaultCourtMode,
      server_side: r.server_side || 'unknown',
      serve_number: r.serve_number || 1,
      serve_box: r.serve_box || 'unknown',
      outcome: r.outcome,
      by_side: r.by_side,
      winner_override: override,
      bounces: (r.bounces || []).map((b) => ({ ...b })),
      notes: r.notes || '',
    });
    seekTo(r.start_sec);
    showMsg('Loaded rally for editing');
  };

  const deleteRally = (id: string) => {
    commitAnnotations(rallies.filter((r) => r.id !== id));
    if (editingId === id) {
      setEditingId(null);
      setDraft(makeEmptyDraft(draft.court_mode));
    }
    showMsg('Rally deleted');
  };

  // Keyboard shortcuts strictly scoped while modal is open & never when typing
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (document.activeElement?.tagName || '').toUpperCase();
      const typing = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
        e.preventDefault();
        if (uiMode === 'review' && reviewBadOpen) saveBadFix();
        else saveDraft();
        return;
      }
      if (e.key === 'Escape' && !typing) {
        e.preventDefault();
        if (uiMode === 'review' && reviewBadOpen) {
          setReviewBadOpen(false);
          setReviewEdit(null);
        } else {
          onClose();
        }
        return;
      }
      if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (e.code === 'Space') {
        e.preventDefault();
        togglePlay();
      } else if (e.key === 'ArrowLeft' || k === ',') {
        e.preventDefault();
        stepBy(e.shiftKey ? -1.0 : -0.1);
      } else if (e.key === 'ArrowRight' || k === '.') {
        e.preventDefault();
        stepBy(e.shiftKey ? 1.0 : 0.1);
      } else if (k === 'j') {
        e.preventDefault();
        seekTo((videoRef.current?.currentTime || 0) - 5);
      } else if (k === 'l') {
        e.preventDefault();
        seekTo((videoRef.current?.currentTime || 0) + 5);
      } else if (uiMode === 'review') {
        if (!reviewBadOpen) {
          if (k === 'y' || e.key === 'Enter') {
            e.preventDefault();
            approveCurrentDraft();
          } else if (k === 'n') {
            e.preventDefault();
            openBadFixPanel();
          } else if (k === 'x' || e.key === 'Backspace') {
            e.preventDefault();
            deleteCurrentDraft();
          } else if (k === 'k' && draftRallies.length > 0) {
            e.preventDefault();
            const nextIdx = (safeReviewIdx + 1) % draftRallies.length;
            setReviewIdx(nextIdx);
            replayReviewClip(draftRallies[nextIdx], true);
          } else if (k === 'z') {
            e.preventDefault();
            undoLastReviewAction();
          } else if (k === 'r') {
            e.preventDefault();
            replayReviewClip(currentDraft, true);
          }
        } else {
          if (k === 'i' && reviewEdit) {
            e.preventDefault();
            const t = round1(videoRef.current?.currentTime || 0);
            setReviewEdit((prev) => (prev ? { ...prev, start_sec: t } : prev));
            showMsg(`Start set to ${fmtTime(t)}`);
          } else if (k === 'o' && reviewEdit) {
            e.preventDefault();
            const t = round1(videoRef.current?.currentTime || 0);
            setReviewEdit((prev) => (prev ? { ...prev, end_sec: t } : prev));
            showMsg(`End set to ${fmtTime(t)}`);
          } else if (k === 's') {
            e.preventDefault();
            saveBadFix();
          }
        }
      } else if (k === 'i') {
        e.preventDefault();
        const t = round1(videoRef.current?.currentTime || 0);
        setDraft((prev) => ({ ...prev, start_sec: t }));
        showMsg(`Start marked at ${fmtTime(t)}`);
      } else if (k === 'o') {
        e.preventDefault();
        const t = round1(videoRef.current?.currentTime || 0);
        setDraft((prev) => ({ ...prev, end_sec: t }));
        showMsg(`End marked at ${fmtTime(t)}`);
      } else if (e.key === '[') {
        e.preventDefault();
        if (draft.start_sec !== null) seekTo(draft.start_sec);
      } else if (e.key === ']') {
        e.preventDefault();
        if (draft.end_sec !== null) seekTo(draft.end_sec);
      } else if (k === 'r') {
        e.preventDefault();
        setLoopEnabled((prev) => {
          showMsg(!prev ? 'Loop ON' : 'Loop OFF');
          return !prev;
        });
      } else if (k === 'b') {
        e.preventDefault();
        stampBounce();
      } else if (k === 's') {
        e.preventDefault();
        saveDraft();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const faultAiCalls = useMemo(
    () =>
      aiCalls
        .filter((c) => isFaultOrOut(c) && typeof c.timestamp_sec === 'number' && Number.isFinite(c.timestamp_sec))
        .slice(0, 8),
    [aiCalls]
  );

  if (!open) return null;

  const winner = deriveWinner(draft.outcome, draft.by_side, draft.winner_override);
  const effDur = duration > 0 ? duration : 0;

  return (
    <div className="lj-ann-backdrop" role="dialog" aria-modal="true" aria-label="Rally and fault annotator">
      <div className="lj-ann-shell">
        <header className="lj-ann-header">
          <div className="lj-ann-brand">
            <span>🎾 Annotate / Fix Rallies</span>
            <span className={`lj-ann-badge ${rallies.length >= 10 ? 'is-ok' : 'is-progress'}`}>
              {rallies.length} saved
            </span>
            {syncLabel && <span className="lj-ann-badge is-ok">{syncLabel}</span>}
          </div>
          <div className="lj-ann-header-actions">
            <span className="lj-ann-badge" title={videoName}>
              {videoName.length > 26 ? `${videoName.slice(0, 24)}…` : videoName}
            </span>
            <button
              type="button"
              className="lj-ann-btn sm"
              onClick={() => importInputRef.current?.click()}
            >
              Import JSON
            </button>
            <input
              ref={importInputRef}
              type="file"
              accept="application/json,.json"
              style={{ display: 'none' }}
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = '';
                if (!file) return;
                void file.text().then((txt) => {
                  const parsed = parseImportedAnnotations(txt);
                  if (!parsed) {
                    showMsg('Invalid annotations JSON', 'error');
                    return;
                  }
                  commitAnnotations(parsed);
                  showMsg(`Imported ${parsed.length} rallies`, 'success');
                });
              }}
            />
            <button
              type="button"
              className="lj-ann-btn sm"
              onClick={async () => {
                try {
                  await navigator.clipboard.writeText(
                    JSON.stringify(buildAnnotationsExportPayload(videoName, rallies), null, 2)
                  );
                  showMsg('Copied JSON to clipboard');
                } catch {
                  showMsg('Clipboard blocked — use Export JSON');
                }
              }}
            >
              Copy JSON
            </button>
            <button
              type="button"
              className="lj-ann-btn sm"
              onClick={() => downloadAnnotationsJson(videoName, rallies)}
            >
              Export JSON
            </button>
            <button type="button" className="lj-ann-btn sm primary" onClick={onClose}>
              Done [Esc]
            </button>
          </div>
        </header>

        <main className="lj-ann-main">
          {/* Left column: video + timeline + transport */}
          <div className="lj-ann-card">
            <div className="lj-ann-video-wrap">
              <video
                ref={videoRef}
                src={videoUrl}
                controls
                playsInline
                preload="metadata"
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget;
                  setDuration(v.duration || 0);
                  if (!didInitSeekRef.current) {
                    didInitSeekRef.current = true;
                    if (uiMode === 'review' && currentDraft) {
                      const padStart = Math.max(0, Math.min(v.duration || Infinity, currentDraft.start_sec - 0.4));
                      v.currentTime = padStart;
                      setCurTime(padStart);
                      setLoopEnabled(true);
                      void v.play().catch(() => {});
                    } else {
                      v.pause();
                      if (initialTimeSec > 0 && Number.isFinite(v.duration) && v.duration > 0) {
                        const t = Math.min(v.duration, Math.max(0, initialTimeSec));
                        v.currentTime = t;
                        setCurTime(t);
                      }
                    }
                  }
                }}
                onTimeUpdate={(e) => {
                  const v = e.currentTarget;
                  const t = v.currentTime || 0;
                  setCurTime(t);
                  if (loopEnabled) {
                    const hl = getActiveHighlightRange();
                    if (hl) {
                      const pad = uiMode === 'review' ? 0.4 : 0;
                      const start = Math.max(0, hl.start - pad);
                      const end = Number.isFinite(v.duration) && v.duration > 0 ? Math.min(v.duration, hl.end + pad) : hl.end + pad;
                      if (end > start && t >= end) {
                        v.currentTime = start;
                      }
                    }
                  }
                }}
                onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)}
              />
            </div>

            <div className="lj-ann-time-row">
              <div className="lj-ann-timecode">
                <span>{fmtTime(curTime)}</span>
                <span className="sub">{curTime.toFixed(1)}s</span>
                {effDur > 0 && <span className="sub">/ {fmtTime(effDur)}</span>}
              </div>
              <div className="lj-ann-row">
                <span className="lj-ann-muted">Speed:</span>
                {([0.25, 0.5, 1, 1.5, 2] as const).map((s) => (
                  <button
                    key={s}
                    type="button"
                    className={`lj-ann-btn sm ${speed === s ? 'active' : ''}`}
                    onClick={() => setSpeed(s)}
                  >
                    {s}×
                  </button>
                ))}
              </div>
            </div>

            {/* Interactive Timeline */}
            <div className="lj-ann-timeline-wrap">
              <div
                className="lj-ann-timeline"
                onClick={(e) => {
                  if (effDur <= 0) return;
                  const rect = e.currentTarget.getBoundingClientRect();
                  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                  seekTo(frac * effDur);
                }}
              >
                {effDur > 0 &&
                  rallies.map((r) => {
                    const left = Math.max(0, Math.min(100, (r.start_sec / effDur) * 100));
                    const width = Math.max(
                      0.6,
                      Math.min(100 - left, ((r.end_sec - r.start_sec) / effDur) * 100)
                    );
                    const meta = OUTCOME_MAP[r.outcome];
                    return (
                      <div
                        key={r.id}
                        className="lj-ann-tl-seg"
                        style={{ left: `${left}%`, width: `${width}%`, background: meta?.color || '#38bdf8' }}
                        title={`${fmtTime(r.start_sec)}–${fmtTime(r.end_sec)}: ${meta?.label || r.outcome} (${r.by_side})`}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          playSnippet(r);
                        }}
                      />
                    );
                  })}
                {effDur > 0 &&
                  faultAiCalls.map((c, idx) => {
                    const t = Number(c.timestamp_sec || 0);
                    const left = Math.max(0, Math.min(99, (t / effDur) * 100));
                    return (
                      <div
                        key={`ai_${idx}`}
                        className="lj-ann-tl-aidot"
                        style={{ left: `${left}%` }}
                        title={`AI call @ ${fmtTime(t)}: ${getCallLabel(c)} — click to fix`}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          const start = round1(Math.max(0, t - 4));
                          const end = round1(Math.min(effDur, t + 0.5));
                          setDraft((prev) => ({ ...prev, start_sec: start, end_sec: end }));
                          seekTo(Math.max(0, t - 1));
                        }}
                      />
                    );
                  })}
                {effDur > 0 && (() => {
                  const hl = getActiveHighlightRange();
                  if (!hl) return null;
                  return (
                    <div
                      className="lj-ann-tl-draft"
                      style={{
                        left: `${Math.max(0, Math.min(100, (hl.start / effDur) * 100))}%`,
                        width: `${Math.max(0.4, Math.min(100, ((hl.end - hl.start) / effDur) * 100))}%`,
                      }}
                    />
                  );
                })()}
                {effDur > 0 && (
                  <div
                    className="lj-ann-tl-head"
                    style={{ left: `${Math.max(0, Math.min(100, (curTime / effDur) * 100))}%` }}
                  />
                )}
              </div>
              <div className="lj-ann-tl-meta">
                <span>00:00.0</span>
                <span className="lj-ann-muted">
                  Colored bars = saved rallies • Red dots = AI calls
                </span>
                <span>{effDur > 0 ? fmtTime(effDur) : '--:--.-'}</span>
              </div>
            </div>

            <div className="lj-ann-transport">
              <button type="button" className="lj-ann-btn sm" onClick={() => seekTo(curTime - 5)}>
                -5s [J]
              </button>
              <button type="button" className="lj-ann-btn sm" onClick={() => seekTo(curTime - 1)}>
                -1s
              </button>
              <button type="button" className="lj-ann-btn sm" onClick={() => stepBy(-0.1)}>
                -0.1s [←]
              </button>
              <button type="button" className="lj-ann-btn sm primary" onClick={togglePlay}>
                {playing ? 'Pause [Space]' : 'Play [Space]'}
              </button>
              <button type="button" className="lj-ann-btn sm" onClick={() => stepBy(0.1)}>
                +0.1s [→]
              </button>
              <button type="button" className="lj-ann-btn sm" onClick={() => seekTo(curTime + 1)}>
                +1s
              </button>
              <button type="button" className="lj-ann-btn sm" onClick={() => seekTo(curTime + 5)}>
                +5s [L]
              </button>
              <button
                type="button"
                className={`lj-ann-btn sm ${loopEnabled ? 'active' : ''}`}
                onClick={() => {
                  setLoopEnabled((v) => !v);
                  showMsg(!loopEnabled ? 'Loop ON' : 'Loop OFF');
                }}
              >
                Loop [R]
              </button>
            </div>

            <div className="lj-ann-shortcuts">
              <kbd>Space</kbd> Play/Pause · <kbd>←</kbd>/<kbd>→</kbd> ±0.1s ·{' '}
              <kbd>Shift</kbd>+<kbd>←</kbd>/<kbd>→</kbd> ±1s · <kbd>J</kbd>/<kbd>L</kbd> ±5s ·{' '}
              <kbd>I</kbd> Start · <kbd>O</kbd> End · <kbd>[</kbd>/<kbd>]</kbd> Jump ·{' '}
              <kbd>R</kbd> Loop · <kbd>B</kbd> Bounce · <kbd>S</kbd> Save · <kbd>Esc</kbd> Close
            </div>

            {faultAiCalls.length > 0 && (
              <div className="lj-ann-ai-strip">
                <div className="lj-ann-section-title">
                  <span>AI Calls on this video (tap to jump &amp; fix)</span>
                </div>
                <div className="lj-ann-pill-row">
                  {faultAiCalls.map((c, idx) => {
                    const t = Number(c.timestamp_sec || 0);
                    return (
                      <button
                        key={`chip_${idx}`}
                        type="button"
                        className="lj-ann-pill is-ai"
                        onClick={() => {
                          const start = round1(Math.max(0, t - 4));
                          const end = round1(effDur > 0 ? Math.min(effDur, t + 0.5) : t + 0.5);
                          setDraft((prev) => ({ ...prev, start_sec: start, end_sec: end }));
                          seekTo(Math.max(0, t - 1));
                          showMsg(`Jumped to AI call @ ${fmtTime(t)}`);
                        }}
                      >
                        🚨 {getCallLabel(c)} @ {fmtTime(t)}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* Right column: guided Review Queue + classic manual form/list */}
          <div className="lj-ann-side">
            <div className="lj-ann-mode-tabs">
              <button
                type="button"
                className={`lj-ann-mode-tab ${uiMode === 'review' ? 'active' : ''}`}
                onClick={() => {
                  setUiMode('review');
                  if (currentDraft) replayReviewClip(currentDraft, true);
                }}
              >
                ✨ Review Drafts ({draftRallies.length})
              </button>
              <button
                type="button"
                className={`lj-ann-mode-tab ${uiMode === 'manual' ? 'active' : ''}`}
                onClick={() => setUiMode('manual')}
              >
                📝 Manual / All
              </button>
            </div>

            {uiMode === 'review' ? (
              <div className="lj-ann-card">
                {draftRallies.length === 0 || !currentDraft ? (
                  <div className="lj-ann-rev-done">
                    <div style={{ fontSize: 30 }}>🎉</div>
                    <div style={{ fontSize: 15, fontWeight: 800 }}>All AI drafts reviewed!</div>
                    <div className="lj-ann-muted">
                      You have {verifiedRallies.length} verified rallies ready for training.
                    </div>
                    <button
                      type="button"
                      className="lj-ann-btn primary"
                      onClick={() => setUiMode('manual')}
                    >
                      Open Manual / All List
                    </button>
                  </div>
                ) : (
                  <>
                    <div className="lj-ann-rev-head">
                      <span className="lj-ann-rev-counter">
                        Draft {safeReviewIdx + 1} of {draftRallies.length}
                      </span>
                      <span className="lj-ann-muted-xs">
                        {verifiedRallies.length} verified · {draftRallies.length} left
                      </span>
                    </div>
                    <div className="lj-ann-rev-progress">
                      <div
                        className="lj-ann-rev-progress-fill"
                        style={{
                          width: `${
                            verifiedRallies.length + draftRallies.length > 0
                              ? Math.round(
                                  (verifiedRallies.length /
                                    (verifiedRallies.length + draftRallies.length)) *
                                    100
                                )
                              : 0
                          }%`,
                        }}
                      />
                    </div>
                    <div className="lj-ann-row" style={{ marginBottom: 10 }}>
                      <button
                        type="button"
                        className="lj-ann-btn sm"
                        onClick={() => {
                          setReviewBadOpen(false);
                          setReviewEdit(null);
                          const nextIdx = (safeReviewIdx - 1 + draftRallies.length) % draftRallies.length;
                          setReviewIdx(nextIdx);
                          replayReviewClip(draftRallies[nextIdx], true);
                        }}
                      >
                        ← Prev
                      </button>
                      <button
                        type="button"
                        className="lj-ann-btn sm"
                        onClick={() => {
                          setReviewBadOpen(false);
                          setReviewEdit(null);
                          const nextIdx = (safeReviewIdx + 1) % draftRallies.length;
                          setReviewIdx(nextIdx);
                          replayReviewClip(draftRallies[nextIdx], true);
                        }}
                      >
                        Skip →
                      </button>
                      <button
                        type="button"
                        className="lj-ann-btn sm"
                        style={{ marginLeft: 'auto' }}
                        disabled={undoStack.length === 0}
                        onClick={undoLastReviewAction}
                      >
                        ↩ Undo [Z]
                      </button>
                    </div>

                    {overlappingDrafts.length > 0 && (
                      <div className="lj-ann-rev-overlap">
                        <span>
                          ⚠️ {overlappingDrafts.length} draft{overlappingDrafts.length === 1 ? '' : 's'} overlap verified rallies
                        </span>
                        <button
                          type="button"
                          className="lj-ann-btn sm danger"
                          onClick={cleanOverlappingDrafts}
                        >
                          Remove {overlappingDrafts.length} duplicate{overlappingDrafts.length === 1 ? '' : 's'}
                        </button>
                      </div>
                    )}

                    {currentOverlap && (
                      <div className="lj-ann-rev-overlap">
                        <span>
                          ⚠️ Overlaps verified {fmtTime(currentOverlap.start_sec)} → {fmtTime(currentOverlap.end_sec)} (
                          {OUTCOME_MAP[currentOverlap.outcome]?.label || currentOverlap.outcome})
                        </span>
                        <button
                          type="button"
                          className="lj-ann-btn sm danger"
                          onClick={() => deleteCurrentDraft('Deleted duplicate draft')}
                        >
                          Delete Duplicate
                        </button>
                      </div>
                    )}

                    <div className="lj-ann-rev-summary">
                      <div className="lj-ann-rev-summary-top">
                        <span>
                          {fmtTime(currentDraft.start_sec)} → {fmtTime(currentDraft.end_sec)} ·{' '}
                          {Math.max(0, currentDraft.end_sec - currentDraft.start_sec).toFixed(1)}s
                        </span>
                        <button
                          type="button"
                          className="lj-ann-btn sm"
                          onClick={() => replayReviewClip(currentDraft, true)}
                        >
                          ↻ Replay Clip [R]
                        </button>
                      </div>
                      <div className="lj-ann-rev-headline">
                        {capSide(currentDraft.server_side)}{' '}
                        {currentDraft.serve_number === 2 ? '2nd' : '1st'} Serve →{' '}
                        {OUTCOME_MAP[currentDraft.outcome]?.label || currentDraft.outcome}
                        {currentDraft.by_side && currentDraft.by_side !== 'unknown'
                          ? ` (by ${capSide(currentDraft.by_side)})`
                          : ''}
                      </div>
                      <div className="lj-ann-muted">
                        {[
                          currentDraft.winner_side ? `Winner: ${capSide(currentDraft.winner_side)}` : '',
                          currentDraft.bounces.length > 0
                            ? `${currentDraft.bounces.length} bounce${currentDraft.bounces.length === 1 ? '' : 's'}`
                            : '',
                          currentDraft.court_mode,
                          currentDraft.notes,
                        ]
                          .filter(Boolean)
                          .join(' · ')}
                      </div>
                    </div>

                    {!reviewBadOpen || !reviewEdit ? (
                      <div>
                        <div className="lj-ann-rev-prompt">Is this rally accurate?</div>
                        <div className="lj-ann-rev-decision-grid">
                          <button
                            type="button"
                            className="lj-ann-btn big-good"
                            onClick={approveCurrentDraft}
                          >
                            👍 Good [Y]
                          </button>
                          <button
                            type="button"
                            className="lj-ann-btn big-bad"
                            onClick={openBadFixPanel}
                          >
                            👎 Bad — Fix [N]
                          </button>
                        </div>
                        <div className="lj-ann-rev-sub-actions">
                          <button
                            type="button"
                            className="lj-ann-btn sm danger"
                            onClick={() => deleteCurrentDraft()}
                          >
                            🗑️ Not a rally (Delete) [X]
                          </button>
                          <button
                            type="button"
                            className="lj-ann-btn sm"
                            onClick={() => {
                              const nextIdx = (safeReviewIdx + 1) % draftRallies.length;
                              setReviewIdx(nextIdx);
                              replayReviewClip(draftRallies[nextIdx], true);
                            }}
                          >
                            Skip → [K]
                          </button>
                        </div>
                        <div className="lj-ann-rev-keys">
                          Keys: <kbd>Y</kbd> Good · <kbd>N</kbd> Bad · <kbd>X</kbd> Delete ·{' '}
                          <kbd>K</kbd> Skip · <kbd>R</kbd> Replay · <kbd>Z</kbd> Undo
                        </div>
                      </div>
                    ) : (
                      <div className="lj-ann-rev-fix">
                        <div className="lj-ann-rev-head">
                          <strong style={{ fontSize: 12.5, color: '#fcd34d' }}>
                            What was wrong? Fix &amp; save
                          </strong>
                          <button
                            type="button"
                            className="lj-ann-btn sm danger"
                            onClick={() => deleteCurrentDraft()}
                          >
                            🚫 Actually, Not a Rally
                          </button>
                        </div>

                        <div>
                          <div className="lj-ann-rev-step-label">
                            <span>1. Timing (optional)</span>
                            <button
                              type="button"
                              className="lj-ann-btn sm"
                              onClick={() => replayReviewClip(reviewEdit, true)}
                            >
                              ▶ Preview Clip
                            </button>
                          </div>
                          {(['start_sec', 'end_sec'] as const).map((field) => {
                            const isStart = field === 'start_sec';
                            const val = reviewEdit[field] ?? 0;
                            return (
                              <div key={field} className="lj-ann-rev-nudge">
                                <span className="lj-ann-rev-nudge-tag">
                                  {isStart ? 'Start' : 'End'}
                                </span>
                                <span className="lj-ann-rev-nudge-time">{fmtTime(val)}</span>
                                {[-1, -0.5].map((d) => (
                                  <button
                                    key={d}
                                    type="button"
                                    className="lj-ann-btn sm"
                                    onClick={() =>
                                      setReviewEdit((p) =>
                                        p
                                          ? {
                                              ...p,
                                              [field]: round1(
                                                Math.max(0, Math.min(effDur || Infinity, (p[field] ?? 0) + d))
                                              ),
                                            }
                                          : p
                                      )
                                    }
                                  >
                                    {d}s
                                  </button>
                                ))}
                                <button
                                  type="button"
                                  className="lj-ann-btn sm primary"
                                  onClick={() => {
                                    const t = round1(videoRef.current?.currentTime || curTime || 0);
                                    setReviewEdit((p) => (p ? { ...p, [field]: t } : p));
                                  }}
                                >
                                  Set = Now [{isStart ? 'I' : 'O'}]
                                </button>
                                {[0.5, 1].map((d) => (
                                  <button
                                    key={d}
                                    type="button"
                                    className="lj-ann-btn sm"
                                    onClick={() =>
                                      setReviewEdit((p) =>
                                        p
                                          ? {
                                              ...p,
                                              [field]: round1(
                                                Math.max(0, Math.min(effDur || Infinity, (p[field] ?? 0) + d))
                                              ),
                                            }
                                          : p
                                      )
                                    }
                                  >
                                    +{d}s
                                  </button>
                                ))}
                              </div>
                            );
                          })}
                        </div>

                        <div>
                          <div className="lj-ann-rev-step-label">
                            <span>2. How did the point actually end?</span>
                          </div>
                          <div className="lj-ann-outcome-grid">
                            {OUTCOMES.map((o) => (
                              <button
                                key={o.id}
                                type="button"
                                className={`lj-ann-pill ${o.cat} ${reviewEdit.outcome === o.id ? 'selected' : ''}`}
                                onClick={() => setReviewEdit((p) => (p ? { ...p, outcome: o.id } : p))}
                              >
                                {o.label}
                              </button>
                            ))}
                          </div>
                        </div>

                        <div>
                          <div className="lj-ann-rev-step-label">
                            <span>
                              {reviewEdit.outcome === 'winner'
                                ? '3. Who hit the winner?'
                                : '3. Who made the fault / error?'}
                            </span>
                          </div>
                          <div className="lj-ann-pill-row">
                            {(['near', 'far', 'unknown'] as const).map((s) => (
                              <button
                                key={s}
                                type="button"
                                style={s !== 'unknown' ? { flex: 1 } : undefined}
                                className={`lj-ann-pill ${reviewEdit.by_side === s ? 'selected' : ''}`}
                                onClick={() => setReviewEdit((p) => (p ? { ...p, by_side: s } : p))}
                              >
                                {s === 'near' ? 'Near Side' : s === 'far' ? 'Far Side' : 'Unclear'}
                              </button>
                            ))}
                          </div>
                          <div className="lj-ann-ctx-grid">
                            <div>
                              <div className="lj-ann-muted-xs">Server Side</div>
                              <div className="lj-ann-pill-row">
                                {(['near', 'far', 'unknown'] as const).map((s) => (
                                  <button
                                    key={s}
                                    type="button"
                                    className={`lj-ann-pill ${reviewEdit.server_side === s ? 'selected' : ''}`}
                                    onClick={() => setReviewEdit((p) => (p ? { ...p, server_side: s } : p))}
                                  >
                                    {s === 'near' ? 'Near' : s === 'far' ? 'Far' : '?'}
                                  </button>
                                ))}
                              </div>
                            </div>
                            <div>
                              <div className="lj-ann-muted-xs">Serve #</div>
                              <div className="lj-ann-pill-row">
                                {([1, 2] as const).map((n) => (
                                  <button
                                    key={n}
                                    type="button"
                                    className={`lj-ann-pill ${reviewEdit.serve_number === n ? 'selected' : ''}`}
                                    onClick={() => setReviewEdit((p) => (p ? { ...p, serve_number: n } : p))}
                                  >
                                    {n === 1 ? '1st' : '2nd'}
                                  </button>
                                ))}
                              </div>
                            </div>
                          </div>
                        </div>

                        <details className="lj-ann-rev-more">
                          <summary>▸ More details (court mode, serve box, winner override, notes)</summary>
                          <div className="lj-ann-rev-more-body">
                            <div className="lj-ann-ctx-grid">
                              <div>
                                <div className="lj-ann-muted-xs">Court Mode</div>
                                <div className="lj-ann-pill-row">
                                  {(['doubles', 'singles'] as const).map((m) => (
                                    <button
                                      key={m}
                                      type="button"
                                      className={`lj-ann-pill ${reviewEdit.court_mode === m ? 'selected' : ''}`}
                                      onClick={() => setReviewEdit((p) => (p ? { ...p, court_mode: m } : p))}
                                    >
                                      {m === 'doubles' ? 'Doubles' : 'Singles'}
                                    </button>
                                  ))}
                                </div>
                              </div>
                              <div>
                                <div className="lj-ann-muted-xs">Serve Box</div>
                                <div className="lj-ann-pill-row">
                                  {(['deuce', 'ad', 'unknown'] as const).map((b) => (
                                    <button
                                      key={b}
                                      type="button"
                                      className={`lj-ann-pill ${reviewEdit.serve_box === b ? 'selected' : ''}`}
                                      onClick={() => setReviewEdit((p) => (p ? { ...p, serve_box: b } : p))}
                                    >
                                      {b === 'deuce' ? 'Deuce' : b === 'ad' ? 'Ad' : '?'}
                                    </button>
                                  ))}
                                </div>
                              </div>
                            </div>
                            <div>
                              <div className="lj-ann-muted-xs">Winner Override</div>
                              <select
                                className="lj-ann-select-sm"
                                style={{ width: '100%' }}
                                value={reviewEdit.winner_override}
                                onChange={(e) =>
                                  setReviewEdit((p) =>
                                    p
                                      ? {
                                          ...p,
                                          winner_override: e.target.value as DraftState['winner_override'],
                                        }
                                      : p
                                  )
                                }
                              >
                                <option value="auto">Auto winner</option>
                                <option value="near">Winner: Near</option>
                                <option value="far">Winner: Far</option>
                                <option value="none">No winner</option>
                              </select>
                            </div>
                            <div>
                              <div className="lj-ann-muted-xs">Notes</div>
                              <textarea
                                className="lj-ann-textarea"
                                value={reviewEdit.notes}
                                placeholder="What happened?"
                                onChange={(e) =>
                                  setReviewEdit((p) => (p ? { ...p, notes: e.target.value } : p))
                                }
                              />
                            </div>
                          </div>
                        </details>

                        <div className="lj-ann-row" style={{ justifyContent: 'space-between' }}>
                          <button
                            type="button"
                            className="lj-ann-btn"
                            onClick={() => {
                              setReviewBadOpen(false);
                              setReviewEdit(null);
                            }}
                          >
                            Cancel [Esc]
                          </button>
                          <button
                            type="button"
                            className="lj-ann-btn success"
                            onClick={saveBadFix}
                          >
                            ✅ Save Fix &amp; Next → [S]
                          </button>
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            ) : (
            <>
            <div className="lj-ann-card">
              <div className="lj-ann-section-title">
                <span>{editingId ? 'Editing Saved Rally' : 'New Rally Annotation'}</span>
                {draft.start_sec !== null && draft.end_sec !== null && draft.end_sec >= draft.start_sec && (
                  <span className="lj-ann-mono">{(draft.end_sec - draft.start_sec).toFixed(1)}s</span>
                )}
              </div>

              <div className="lj-ann-mark-grid">
                <div className="lj-ann-mark-box">
                  <div className="lj-ann-muted-xs">Start of Point</div>
                  <div className="lj-ann-mark-val">{fmtTime(draft.start_sec)}</div>
                  <div className="lj-ann-row">
                    <button
                      type="button"
                      className="lj-ann-btn sm primary"
                      onClick={() => {
                        const t = round1(videoRef.current?.currentTime || curTime || 0);
                        setDraft((prev) => ({ ...prev, start_sec: t }));
                        showMsg(`Start marked at ${fmtTime(t)}`);
                      }}
                    >
                      Mark Start [I]
                    </button>
                    <button
                      type="button"
                      className="lj-ann-btn sm"
                      onClick={() => draft.start_sec !== null && seekTo(draft.start_sec)}
                    >
                      [
                    </button>
                  </div>
                </div>
                <div className="lj-ann-mark-box">
                  <div className="lj-ann-muted-xs">End of Point</div>
                  <div className="lj-ann-mark-val">{fmtTime(draft.end_sec)}</div>
                  <div className="lj-ann-row">
                    <button
                      type="button"
                      className="lj-ann-btn sm primary"
                      onClick={() => {
                        const t = round1(videoRef.current?.currentTime || curTime || 0);
                        setDraft((prev) => ({ ...prev, end_sec: t }));
                        showMsg(`End marked at ${fmtTime(t)}`);
                      }}
                    >
                      Mark End [O]
                    </button>
                    <button
                      type="button"
                      className="lj-ann-btn sm"
                      onClick={() => draft.end_sec !== null && seekTo(draft.end_sec)}
                    >
                      ]
                    </button>
                  </div>
                </div>
              </div>

              <div className="lj-ann-ctx-grid">
                <div>
                  <div className="lj-ann-muted-xs">Court Mode</div>
                  <div className="lj-ann-pill-row">
                    {(['doubles', 'singles'] as const).map((m) => (
                      <button
                        key={m}
                        type="button"
                        className={`lj-ann-pill ${draft.court_mode === m ? 'selected' : ''}`}
                        onClick={() => setDraft((p) => ({ ...p, court_mode: m }))}
                      >
                        {m === 'doubles' ? 'Doubles' : 'Singles'}
                      </button>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="lj-ann-muted-xs">Serve #</div>
                  <div className="lj-ann-pill-row">
                    {([1, 2] as const).map((n) => (
                      <button
                        key={n}
                        type="button"
                        className={`lj-ann-pill ${draft.serve_number === n ? 'selected' : ''}`}
                        onClick={() => setDraft((p) => ({ ...p, serve_number: n }))}
                      >
                        {n === 1 ? '1st' : '2nd'}
                      </button>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="lj-ann-muted-xs">Server Side</div>
                  <div className="lj-ann-pill-row">
                    {(['near', 'far', 'unknown'] as const).map((s) => (
                      <button
                        key={s}
                        type="button"
                        className={`lj-ann-pill ${draft.server_side === s ? 'selected' : ''}`}
                        onClick={() => setDraft((p) => ({ ...p, server_side: s }))}
                      >
                        {s === 'near' ? 'Near' : s === 'far' ? 'Far' : 'Unknown'}
                      </button>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="lj-ann-muted-xs">Serve Box</div>
                  <div className="lj-ann-pill-row">
                    {(['deuce', 'ad', 'unknown'] as const).map((b) => (
                      <button
                        key={b}
                        type="button"
                        className={`lj-ann-pill ${draft.serve_box === b ? 'selected' : ''}`}
                        onClick={() => setDraft((p) => ({ ...p, serve_box: b }))}
                      >
                        {b === 'deuce' ? 'Deuce' : b === 'ad' ? 'Ad' : 'Unknown'}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div className="lj-ann-field">
                <div className="lj-ann-section-title">Why Point Ended (Outcome / Fault Type)</div>
                <div className="lj-ann-outcome-grid">
                  {OUTCOMES.map((o) => (
                    <button
                      key={o.id}
                      type="button"
                      className={`lj-ann-pill ${o.cat} ${draft.outcome === o.id ? 'selected' : ''}`}
                      onClick={() => setDraft((p) => ({ ...p, outcome: o.id }))}
                    >
                      {o.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="lj-ann-field">
                <div className="lj-ann-section-title">Fault / Error / Winner By Which Side</div>
                <div className="lj-ann-pill-row">
                  {(['near', 'far', 'unknown'] as const).map((s) => (
                    <button
                      key={s}
                      type="button"
                      style={s !== 'unknown' ? { flex: 1 } : undefined}
                      className={`lj-ann-pill ${draft.by_side === s ? 'selected' : ''}`}
                      onClick={() => setDraft((p) => ({ ...p, by_side: s }))}
                    >
                      {s === 'near' ? 'Near Side' : s === 'far' ? 'Far Side' : 'Unclear'}
                    </button>
                  ))}
                </div>
                <div className="lj-ann-winner-hint">
                  <span>
                    {draft.outcome === 'let'
                      ? 'Winner: None (Replay Let)'
                      : winner
                        ? `Winner: ${winner === 'near' ? 'Near' : 'Far'} (${draft.outcome === 'winner' ? 'winner' : 'opponent error/fault'})`
                        : 'Winner: — (pick outcome & side)'}
                  </span>
                  <select
                    className="lj-ann-select-sm"
                    value={draft.winner_override}
                    onChange={(e) =>
                      setDraft((p) => ({
                        ...p,
                        winner_override: e.target.value as DraftState['winner_override'],
                      }))
                    }
                  >
                    <option value="auto">Auto winner</option>
                    <option value="near">Winner: Near</option>
                    <option value="far">Winner: Far</option>
                    <option value="none">No winner</option>
                  </select>
                </div>
              </div>

              <div className="lj-ann-field">
                <div className="lj-ann-section-title">
                  <span>Optional Key Bounces ({draft.bounces.length})</span>
                  <button type="button" className="lj-ann-btn sm" onClick={stampBounce}>
                    + Stamp Bounce [B]
                  </button>
                </div>
                <div className="lj-ann-bounces">
                  {draft.bounces.length === 0 ? (
                    <div className="lj-ann-muted-xs">
                      No bounces stamped yet. Press <kbd>B</kbd> while stepping through the rally.
                    </div>
                  ) : (
                    draft.bounces.map((b, idx) => (
                      <div key={`${b.ts_sec}_${idx}`} className="lj-ann-bounce-row">
                        <span className="lj-ann-bounce-ts" onClick={() => seekTo(b.ts_sec)}>
                          {fmtTime(b.ts_sec)}
                        </span>
                        <select
                          className="lj-ann-select-sm"
                          value={b.side}
                          onChange={(e) => {
                            const val = e.target.value as RallyBounceAnnotation['side'];
                            setDraft((p) => ({
                              ...p,
                              bounces: p.bounces.map((item, i) =>
                                i === idx ? { ...item, side: val } : item
                              ),
                            }));
                          }}
                        >
                          <option value="near">Near</option>
                          <option value="far">Far</option>
                          <option value="net">Net</option>
                        </select>
                        <select
                          className="lj-ann-select-sm"
                          value={b.call}
                          onChange={(e) => {
                            const val = e.target.value as RallyBounceAnnotation['call'];
                            setDraft((p) => ({
                              ...p,
                              bounces: p.bounces.map((item, i) =>
                                i === idx ? { ...item, call: val } : item
                              ),
                            }));
                          }}
                        >
                          <option value="IN">IN</option>
                          <option value="OUT">OUT</option>
                          <option value="FAULT">FAULT</option>
                          <option value="NET">NET</option>
                        </select>
                        <button
                          type="button"
                          className="lj-ann-btn sm danger"
                          style={{ marginLeft: 'auto' }}
                          onClick={() =>
                            setDraft((p) => ({
                              ...p,
                              bounces: p.bounces.filter((_, i) => i !== idx),
                            }))
                          }
                        >
                          ×
                        </button>
                      </div>
                    ))
                  )}
                </div>
              </div>

              <div className="lj-ann-field">
                <div className="lj-ann-section-title">Notes (optional)</div>
                <textarea
                  className="lj-ann-textarea"
                  value={draft.notes}
                  placeholder="e.g. AI called OUT but ball clipped the baseline…"
                  onChange={(e) => setDraft((p) => ({ ...p, notes: e.target.value }))}
                />
              </div>

              <div className="lj-ann-row" style={{ justifyContent: 'space-between' }}>
                <button
                  type="button"
                  className="lj-ann-btn"
                  onClick={() => {
                    setEditingId(null);
                    setDraft(makeEmptyDraft(draft.court_mode));
                  }}
                >
                  New Draft
                </button>
                <button type="button" className="lj-ann-btn success" onClick={saveDraft}>
                  {editingId ? 'Update Rally [S]' : 'Save Rally [S]'}
                </button>
              </div>
            </div>

            <div className="lj-ann-card">
              <div className="lj-ann-section-title">
                <span>Saved Rallies ({rallies.length})</span>
                <span className="lj-ann-muted-xs">Sorted by start time</span>
              </div>
              {(() => {
                const draftCount = rallies.filter((x) => x.source === 'auto_draft' && !x.verified).length;
                const verifiedCount = rallies.length - draftCount;
                const visibleRallies = rallies.filter((x) => {
                  const isDraft = x.source === 'auto_draft' && !x.verified;
                  if (listFilter === 'draft') return isDraft;
                  if (listFilter === 'verified') return !isDraft;
                  return true;
                });
                return (
                  <>
                    <div className="lj-ann-pill-row" style={{ marginBottom: 8 }}>
                      <button
                        type="button"
                        className={`lj-ann-pill ${listFilter === 'all' ? 'selected' : ''}`}
                        onClick={() => setListFilter('all')}
                      >
                        All ({rallies.length})
                      </button>
                      <button
                        type="button"
                        className={`lj-ann-pill serve ${listFilter === 'draft' ? 'selected' : ''}`}
                        onClick={() => setListFilter('draft')}
                      >
                        AI Drafts ({draftCount})
                      </button>
                      <button
                        type="button"
                        className={`lj-ann-pill win ${listFilter === 'verified' ? 'selected' : ''}`}
                        onClick={() => setListFilter('verified')}
                      >
                        ✓ Verified ({verifiedCount})
                      </button>
                    </div>
                    <div className="lj-ann-list">
                      {visibleRallies.length === 0 ? (
                        <div className="lj-ann-muted-xs">
                          {rallies.length === 0
                            ? 'No rallies annotated yet. Mark Start [I], End [O], pick outcome & side, then hit Save [S].'
                            : 'No rallies match this filter.'}
                        </div>
                      ) : (
                        visibleRallies.map((r, idx) => {
                          const meta = OUTCOME_MAP[r.outcome];
                          const isDraft = r.source === 'auto_draft' && !r.verified;
                          return (
                            <div
                              key={r.id}
                              className={`lj-ann-item ${editingId === r.id ? 'editing' : ''}`}
                            >
                              <div className="lj-ann-item-top">
                                <span className="lj-ann-item-time">
                                  #{idx + 1} · {fmtTime(r.start_sec)} → {fmtTime(r.end_sec)} (
                                  {(r.end_sec - r.start_sec).toFixed(1)}s)
                                </span>
                                <div className="lj-ann-row">
                                  <button
                                    type="button"
                                    className="lj-ann-btn sm"
                                    onClick={() => playSnippet(r)}
                                  >
                                    Play
                                  </button>
                                  <button
                                    type="button"
                                    className="lj-ann-btn sm"
                                    onClick={() => loadForEdit(r)}
                                  >
                                    Edit
                                  </button>
                                  <button
                                    type="button"
                                    className="lj-ann-btn sm danger"
                                    onClick={() => deleteRally(r.id)}
                                  >
                                    Del
                                  </button>
                                </div>
                              </div>
                              <div className="lj-ann-row">
                                <span className={`lj-ann-tag ${isDraft ? 'serve' : 'win'}`}>
                                  {isDraft ? 'AI Draft' : '✓ Verified'}
                                </span>
                                <span className={`lj-ann-tag ${meta?.cat || 'let'}`}>
                                  {meta?.label || r.outcome}
                                </span>
                                <span className="lj-ann-tag">by {r.by_side}</span>
                                {r.winner_side && (
                                  <span className="lj-ann-tag win">win: {r.winner_side}</span>
                                )}
                                <span className="lj-ann-tag">
                                  {r.court_mode} · S{r.serve_number} ({r.server_side}/{r.serve_box})
                                </span>
                                {r.bounces.length > 0 && (
                                  <span className="lj-ann-tag">
                                    {r.bounces.length} bounce{r.bounces.length === 1 ? '' : 's'}
                                  </span>
                                )}
                              </div>
                              {r.notes && <div className="lj-ann-muted-xs">{r.notes}</div>}
                            </div>
                          );
                        })
                      )}
                    </div>
                  </>
                );
              })()}
            </div>
            </>
            )}
          </div>
        </main>
      </div>
      {localToast && <div className="lj-ann-toast">{localToast}</div>}
    </div>
  );
}

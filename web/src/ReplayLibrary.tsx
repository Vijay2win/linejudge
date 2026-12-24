import React, { useMemo, useRef, useState } from 'react';
import type { ArchiveStorageStats, StreamArchiveItem } from './types';

interface ReplayPreviewState {
  recording_id: string;
  session_id?: string;
  filename: string;
  url: string;
  mode: string;
}

interface ReplayLibraryProps {
  archives: StreamArchiveItem[];
  storage: ArchiveStorageStats | null;
  loading: boolean;
  cachedSessionIds: string[];
  loadingReplayFor: { key: string; label: string } | null;
  analyzingRecordingId: string | null;
  preview: ReplayPreviewState | null;
  onRefresh: () => void;
  onClearCache: () => void;
  onWatch: (arch: StreamArchiveItem, mode: 'full' | 'highlights') => void;
  onAnalyze: (arch: StreamArchiveItem) => void;
  onStopLive: (arch: StreamArchiveItem) => void;
  onUpdate: (
    arch: StreamArchiveItem,
    patch: { title?: string; starred?: boolean; notes?: string; tags?: string[]; court_mode?: string }
  ) => void;
  onDelete: (arch: StreamArchiveItem, deleteSession: boolean) => void;
  onOpenReport: (sessionId: string) => void;
  onCopyScp: (arch: StreamArchiveItem) => void;
  onClosePreview: () => void;
  onBookmarkHighlight?: (recordingId: string, timestampSec: number, title: string) => void;
}

type FilterKey = 'all' | 'live' | 'link' | 'starred' | 'analyzed' | 'unanalyzed';
type SortKey = 'newest' | 'largest' | 'longest';

function fmtBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
  if (bytes >= 1024 * 1024 * 1024 * 1024) return `${(bytes / 1024 ** 4).toFixed(2)} TB`;
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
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

export default function ReplayLibrary({
  archives,
  storage,
  loading,
  cachedSessionIds,
  loadingReplayFor,
  analyzingRecordingId,
  preview,
  onRefresh,
  onClearCache,
  onWatch,
  onAnalyze,
  onStopLive,
  onUpdate,
  onDelete,
  onOpenReport,
  onCopyScp,
  onClosePreview,
  onBookmarkHighlight,
}: ReplayLibraryProps) {
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState<FilterKey>('all');
  const [sortBy, setSortBy] = useState<SortKey>('newest');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState('');
  const [editNotes, setEditNotes] = useState('');
  const [editTags, setEditTags] = useState('');
  const [editMode, setEditMode] = useState<'singles' | 'doubles'>('doubles');
  const [previewRate, setPreviewRate] = useState<0.25 | 0.5 | 1 | 1.5>(1);
  const previewVideoRef = useRef<HTMLVideoElement | null>(null);

  const cachedSet = useMemo(() => new Set(cachedSessionIds), [cachedSessionIds]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = archives.filter((a) => {
      if (filter === 'live' && a.source_kind !== 'live_camera') return false;
      if (filter === 'link' && a.source_kind === 'live_camera') return false;
      if (filter === 'starred' && !a.starred) return false;
      if (filter === 'analyzed' && !a.analyzed) return false;
      if (filter === 'unanalyzed' && a.analyzed) return false;
      if (!q) return true;
      const hay = [a.title, a.filename, a.notes, ...(a.tags || [])].join(' ').toLowerCase();
      return hay.includes(q);
    });
    return [...list].sort((a, b) => {
      if (sortBy === 'largest') return (b.size_bytes || 0) - (a.size_bytes || 0);
      if (sortBy === 'longest') return (b.duration_sec || 0) - (a.duration_sec || 0);
      return (b.started_at || b.filename).localeCompare(a.started_at || a.filename);
    });
  }, [archives, search, filter, sortBy]);

  const totalBytes = storage?.total_bytes ?? archives.reduce((s, a) => s + (a.size_bytes || 0), 0);
  const totalFiles = storage?.total_files ?? archives.length;

  const beginEdit = (arch: StreamArchiveItem) => {
    setEditingId(arch.recording_id);
    setEditTitle(arch.title || '');
    setEditNotes(arch.notes || '');
    setEditTags((arch.tags || []).join(', '));
    setEditMode(arch.court_mode === 'singles' ? 'singles' : 'doubles');
  };

  const stepPreviewFrame = (deltaSec: number) => {
    const v = previewVideoRef.current;
    if (!v) return;
    v.pause();
    v.currentTime = Math.max(0, Math.min(v.duration || 1e6, v.currentTime + deltaSec));
  };

  const applyRate = (r: 0.25 | 0.5 | 1 | 1.5) => {
    setPreviewRate(r);
    if (previewVideoRef.current) previewVideoRef.current.playbackRate = r;
  };

  return (
    <div className="tennis-trends-card">
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 8,
          marginBottom: 8,
        }}
      >
        <div>
          <div className="section-label" style={{ margin: 0 }}>
            💾 Replay Library &amp; File Manager ({totalFiles})
          </div>
          <div className="muted" style={{ fontSize: 11 }}>
            {fmtBytes(totalBytes)} on Spark
            {storage && storage.disk_free_bytes > 0 ? ` • ${fmtBytes(storage.disk_free_bytes)} free` : ''}
            {cachedSessionIds.length > 0 ? ` • ${cachedSessionIds.length} cached on device` : ''}
          </div>
        </div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {cachedSessionIds.length > 0 && (
            <button type="button" className="tennis-mini-ctrl" onClick={onClearCache}>
              🧹 Clear Cache
            </button>
          )}
          <button type="button" className="tennis-mini-ctrl" disabled={loading} onClick={onRefresh}>
            {loading ? 'Refreshing…' : '↻ Refresh'}
          </button>
        </div>
      </div>

      {archives.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginBottom: 8 }}>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search title, filename, tags, notes…"
              style={{
                flex: '1 1 180px',
                padding: '6px 10px',
                borderRadius: 8,
                border: '1px solid rgba(255,255,255,0.14)',
                background: 'rgba(0,0,0,0.22)',
                color: 'inherit',
                fontSize: 12,
              }}
            />
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as SortKey)}
              aria-label="Sort recordings"
              style={{
                padding: '6px 8px',
                borderRadius: 8,
                border: '1px solid rgba(255,255,255,0.14)',
                background: 'rgba(0,0,0,0.22)',
                color: 'inherit',
                fontSize: 12,
              }}
            >
              <option value="newest">Sort: Newest</option>
              <option value="largest">Sort: Largest</option>
              <option value="longest">Sort: Longest</option>
            </select>
          </div>
          <div className="cam-filter-row" style={{ margin: 0 }}>
            {(
              [
                ['all', 'All'],
                ['live', '📷 Live'],
                ['link', '🔗 Link'],
                ['starred', '⭐ Starred'],
                ['analyzed', '✅ Analyzed'],
                ['unanalyzed', '⏳ Unanalyzed'],
              ] as Array<[FilterKey, string]>
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={`cam-filter-chip ${filter === key ? 'is-active' : ''}`}
                onClick={() => setFilter(key)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      )}

      {archives.length === 0 ? (
        <div className="muted" style={{ fontSize: 12 }}>
          {loading
            ? 'Checking saved MP4 archives on vijay@spark…'
            : 'No Live Camera or Shared Link recordings saved yet. Uploaded files are intentionally excluded.'}
        </div>
      ) : filtered.length === 0 ? (
        <div className="muted" style={{ fontSize: 12 }}>
          No recordings match this filter.
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {filtered.map((arch) => {
            const isConfirming = confirmDeleteId === arch.recording_id;
            const isEditing = editingId === arch.recording_id;
            const isAnalyzing = analyzingRecordingId === arch.recording_id;
            const isCached = cachedSet.has(arch.session_id);
            return (
              <div
                key={arch.recording_id}
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 6,
                  padding: '8px 10px',
                  borderRadius: 10,
                  background: 'rgba(255,255,255,0.04)',
                  border: arch.starred ? '1px solid rgba(250,204,21,0.45)' : '1px solid rgba(255,255,255,0.06)',
                  fontSize: 12,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8 }}>
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                      <button
                        type="button"
                        aria-label={arch.starred ? 'Unstar recording' : 'Star recording'}
                        onClick={() => onUpdate(arch, { starred: !arch.starred })}
                        style={{
                          background: 'transparent',
                          border: 'none',
                          cursor: 'pointer',
                          padding: 0,
                          fontSize: 14,
                        }}
                      >
                        {arch.starred ? '⭐' : '☆'}
                      </button>
                      <strong style={{ wordBreak: 'break-word' }}>
                        {arch.active ? '🔴 LIVE • ' : ''}
                        {arch.title || arch.filename}
                      </strong>
                      {arch.analyzed && arch.overall_grade && (
                        <button
                          type="button"
                          className="chat-action-pill"
                          style={{ cursor: 'pointer', fontSize: 10, padding: '1px 6px' }}
                          onClick={() => onOpenReport(arch.session_id)}
                        >
                          ✅ {arch.overall_grade}
                        </button>
                      )}
                      {isCached && (
                        <span className="chat-action-pill" style={{ fontSize: 10, padding: '1px 6px' }}>
                          📱 Cached
                        </span>
                      )}
                    </div>
                    <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
                      {arch.source_kind === 'live_camera' ? '📷 LIVE' : '🔗 LINK'} • {fmtBytes(arch.size_bytes)}
                      {arch.duration_sec > 0 ? ` • ${fmtDur(arch.duration_sec)}` : ''}
                      {arch.court_mode ? ` • ${arch.court_mode}` : ''}
                      {typeof arch.line_call_count === 'number' && arch.line_call_count > 0
                        ? ` • ${arch.line_call_count} calls`
                        : ''}
                      {typeof arch.highlight_count === 'number' && arch.highlight_count > 0
                        ? ` • ${arch.highlight_count} highlights`
                        : ''}
                    </div>
                    {arch.notes && (
                      <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
                        📝 {arch.notes}
                      </div>
                    )}
                    {arch.tags && arch.tags.length > 0 && (
                      <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', marginTop: 3 }}>
                        {arch.tags.map((t) => (
                          <span
                            key={t}
                            style={{
                              fontSize: 10,
                              padding: '1px 6px',
                              borderRadius: 999,
                              background: 'rgba(59,130,246,0.18)',
                            }}
                          >
                            #{t}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

                {isEditing ? (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6, paddingTop: 4 }}>
                    <input
                      type="text"
                      value={editTitle}
                      onChange={(e) => setEditTitle(e.target.value)}
                      placeholder="Match title"
                      style={{
                        padding: '5px 8px',
                        borderRadius: 6,
                        border: '1px solid rgba(255,255,255,0.2)',
                        background: 'rgba(0,0,0,0.3)',
                        color: 'inherit',
                        fontSize: 12,
                      }}
                    />
                    <input
                      type="text"
                      value={editNotes}
                      onChange={(e) => setEditNotes(e.target.value)}
                      placeholder="Notes (opponent, court, wind…)"
                      style={{
                        padding: '5px 8px',
                        borderRadius: 6,
                        border: '1px solid rgba(255,255,255,0.2)',
                        background: 'rgba(0,0,0,0.3)',
                        color: 'inherit',
                        fontSize: 12,
                      }}
                    />
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                      <input
                        type="text"
                        value={editTags}
                        onChange={(e) => setEditTags(e.target.value)}
                        placeholder="Tags (comma-separated)"
                        style={{
                          flex: '1 1 140px',
                          padding: '5px 8px',
                          borderRadius: 6,
                          border: '1px solid rgba(255,255,255,0.2)',
                          background: 'rgba(0,0,0,0.3)',
                          color: 'inherit',
                          fontSize: 12,
                        }}
                      />
                      <select
                        value={editMode}
                        onChange={(e) => setEditMode(e.target.value as 'singles' | 'doubles')}
                        style={{
                          padding: '5px 8px',
                          borderRadius: 6,
                          border: '1px solid rgba(255,255,255,0.2)',
                          background: 'rgba(0,0,0,0.3)',
                          color: 'inherit',
                          fontSize: 12,
                        }}
                      >
                        <option value="doubles">Doubles</option>
                        <option value="singles">Singles</option>
                      </select>
                      <button
                        type="button"
                        className="tennis-mini-ctrl"
                        onClick={() => {
                          onUpdate(arch, {
                            title: editTitle.trim(),
                            notes: editNotes.trim(),
                            tags: editTags
                              .split(',')
                              .map((s) => s.trim())
                              .filter(Boolean),
                            court_mode: editMode,
                          });
                          setEditingId(null);
                        }}
                      >
                        Save
                      </button>
                      <button type="button" className="tennis-mini-ctrl" onClick={() => setEditingId(null)}>
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : (
                  <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap', alignItems: 'center' }}>
                    {arch.active ? (
                      <button
                        type="button"
                        className="tennis-mini-ctrl"
                        onClick={() => onStopLive(arch)}
                      >
                        ⏹ Stop Recording
                      </button>
                    ) : (
                      <>
                        {arch.size_bytes > 0 && (
                          <>
                            <button
                              type="button"
                              className="tennis-mini-ctrl"
                              disabled={Boolean(loadingReplayFor)}
                              onClick={() => onWatch(arch, 'full')}
                            >
                              ▶ Watch
                            </button>
                            <button
                              type="button"
                              className="tennis-mini-ctrl"
                              disabled={Boolean(loadingReplayFor)}
                              onClick={() => onWatch(arch, 'highlights')}
                            >
                              ✨ Highlights
                            </button>
                            <button
                              type="button"
                              className="tennis-mini-ctrl"
                              disabled={Boolean(analyzingRecordingId)}
                              onClick={() => onAnalyze(arch)}
                            >
                              {isAnalyzing
                                ? '⏳ Analyzing…'
                                : arch.analyzed
                                  ? '↻ Re-Analyze'
                                  : '🧠 Analyze'}
                            </button>
                          </>
                        )}
                      </>
                    )}
                    <button type="button" className="tennis-mini-ctrl" onClick={() => beginEdit(arch)}>
                      ✎ Edit
                    </button>
                    <button type="button" className="tennis-mini-ctrl" onClick={() => onCopyScp(arch)}>
                      Copy scp
                    </button>
                    {isConfirming ? (
                      <>
                        <span className="muted" style={{ fontSize: 11 }}>Delete permanently?</span>
                        <button
                          type="button"
                          className="tennis-mini-ctrl"
                          style={{ background: 'rgba(239,68,68,0.35)', borderColor: 'rgba(239,68,68,0.65)' }}
                          onClick={() => {
                            onDelete(arch, Boolean(arch.analyzed));
                            setConfirmDeleteId(null);
                          }}
                        >
                          Confirm Delete
                        </button>
                        <button
                          type="button"
                          className="tennis-mini-ctrl"
                          onClick={() => setConfirmDeleteId(null)}
                        >
                          Cancel
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className="tennis-mini-ctrl"
                        style={{ color: '#fca5a5' }}
                        onClick={() => setConfirmDeleteId(arch.recording_id)}
                      >
                        🗑 Delete
                      </button>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {loadingReplayFor && (
        <div className="muted" style={{ fontSize: 12, padding: '6px 2px' }}>
          ⏳ {loadingReplayFor.label}
        </div>
      )}

      {preview && (
        <div
          style={{
            marginTop: 10,
            padding: 8,
            borderRadius: 10,
            background: 'rgba(0,0,0,0.38)',
          }}
        >
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: 6,
              marginBottom: 6,
              fontSize: 12,
            }}
          >
            <strong>
              {preview.mode === 'highlights' ? '✨ Highlight Reel: ' : '🎬 Replay: '}
              {preview.filename}
            </strong>
            <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
              <a href={preview.url} download={preview.filename} className="tennis-mini-ctrl">
                ⬇ Save MP4
              </a>
              <button type="button" className="tennis-mini-ctrl" onClick={onClosePreview}>
                ✕ Close
              </button>
            </div>
          </div>
          <video
            ref={previewVideoRef}
            src={preview.url}
            controls
            playsInline
            style={{ width: '100%', borderRadius: 8, maxHeight: 360 }}
          />
          <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', marginTop: 6 }}>
            <button type="button" className="tennis-mini-ctrl" onClick={() => stepPreviewFrame(-5)}>
              -5s
            </button>
            <button type="button" className="tennis-mini-ctrl" onClick={() => stepPreviewFrame(-1 / 30)}>
              ◀ -1f
            </button>
            <button type="button" className="tennis-mini-ctrl" onClick={() => stepPreviewFrame(1 / 30)}>
              +1f ▶
            </button>
            <button type="button" className="tennis-mini-ctrl" onClick={() => stepPreviewFrame(5)}>
              +5s
            </button>
            {([0.25, 0.5, 1, 1.5] as const).map((r) => (
              <button
                key={r}
                type="button"
                className="tennis-mini-ctrl"
                style={previewRate === r ? { background: 'rgba(59,130,246,0.35)' } : undefined}
                onClick={() => applyRate(r)}
              >
                {r}×
              </button>
            ))}
            {onBookmarkHighlight && preview.mode === 'full' && (
              <button
                type="button"
                className="tennis-mini-ctrl"
                onClick={() => {
                  const t = previewVideoRef.current?.currentTime || 0;
                  onBookmarkHighlight(
                    preview.recording_id,
                    Number(t.toFixed(1)),
                    `Highlight @ ${fmtDur(t)}`
                  );
                }}
              >
                ⭐ +Highlight
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

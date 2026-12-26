import type { RallyAnnotation, RallyBounceAnnotation, RallyOutcome } from './types';

const STORAGE_KEY = 'linejudge.rally_annotations.v1';

const VALID_OUTCOMES: ReadonlySet<RallyOutcome> = new Set([
  'serve_fault_net',
  'serve_fault_long',
  'serve_fault_wide',
  'serve_fault_wrong_box',
  'double_fault',
  'let',
  'rally_net',
  'rally_out_long',
  'rally_out_wide',
  'double_bounce',
  'winner',
  'other',
]);

function readAllBuckets(): Record<string, RallyAnnotation[]> {
  if (typeof window === 'undefined') return {};
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    return parsed as Record<string, RallyAnnotation[]>;
  } catch {
    return {};
  }
}

function writeAllBuckets(buckets: Record<string, RallyAnnotation[]>): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(buckets));
  } catch {
    // ignore storage quota errors
  }
}

function normalizeBounce(raw: unknown): RallyBounceAnnotation | null {
  if (!raw || typeof raw !== 'object') return null;
  const b = raw as Partial<RallyBounceAnnotation>;
  const ts = Number(b.ts_sec);
  if (!Number.isFinite(ts) || ts < 0) return null;
  const side: 'near' | 'far' | 'net' =
    b.side === 'far' ? 'far' : b.side === 'net' ? 'net' : 'near';
  const call: 'IN' | 'OUT' | 'FAULT' | 'NET' =
    b.call === 'OUT'
      ? 'OUT'
      : b.call === 'FAULT'
        ? 'FAULT'
        : b.call === 'NET'
          ? 'NET'
          : 'IN';
  return { ts_sec: Math.round(ts * 10) / 10, side, call };
}

export function normalizeRallyAnnotation(raw: unknown): RallyAnnotation | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Partial<RallyAnnotation>;
  const startSec = Number(r.start_sec);
  const endSec = Number(r.end_sec);
  if (!Number.isFinite(startSec) || !Number.isFinite(endSec) || endSec <= startSec) {
    return null;
  }
  const outcome: RallyOutcome = VALID_OUTCOMES.has(r.outcome as RallyOutcome)
    ? (r.outcome as RallyOutcome)
    : 'other';
  const bySide: 'near' | 'far' | 'unknown' =
    r.by_side === 'near' ? 'near' : r.by_side === 'far' ? 'far' : 'unknown';
  const winnerSide: 'near' | 'far' | null =
    r.winner_side === 'near' ? 'near' : r.winner_side === 'far' ? 'far' : null;
  const serverSide: 'near' | 'far' | 'unknown' =
    r.server_side === 'near' ? 'near' : r.server_side === 'far' ? 'far' : 'unknown';
  const serveBox: 'deuce' | 'ad' | 'unknown' =
    r.serve_box === 'deuce' ? 'deuce' : r.serve_box === 'ad' ? 'ad' : 'unknown';
  const serveNumber: 1 | 2 = r.serve_number === 2 ? 2 : 1;
  const courtMode: 'singles' | 'doubles' = r.court_mode === 'singles' ? 'singles' : 'doubles';
  const bounces = Array.isArray(r.bounces)
    ? r.bounces
        .map(normalizeBounce)
        .filter((x): x is RallyBounceAnnotation => Boolean(x))
        .sort((a, b) => a.ts_sec - b.ts_sec)
        .slice(0, 30)
    : [];
  const id =
    typeof r.id === 'string' && r.id.trim()
      ? r.id.trim().slice(0, 80)
      : `r_${Date.now()}_${Math.floor(Math.random() * 1000)}`;

  return {
    id,
    video_file: typeof r.video_file === 'string' ? r.video_file.slice(0, 160) : undefined,
    start_sec: Math.round(startSec * 10) / 10,
    end_sec: Math.round(endSec * 10) / 10,
    court_mode: courtMode,
    server_side: serverSide,
    serve_number: serveNumber,
    serve_box: serveBox,
    outcome,
    by_side: bySide,
    winner_side: winnerSide,
    bounces,
    notes: typeof r.notes === 'string' ? r.notes.trim().slice(0, 300) : '',
    created_at:
      typeof r.created_at === 'string' && r.created_at.trim()
        ? r.created_at.trim()
        : new Date().toISOString(),
    ...(r.source === 'auto_draft' || r.source === 'human' ? { source: r.source } : {}),
    ...(typeof r.verified === 'boolean' ? { verified: r.verified } : {}),
  };
}

/**
 * Strips `undefined` keys so Firestore `addDoc` / `updateDoc` never throws
 * `Unsupported field value: undefined`.
 */
export function sanitizeRallyAnnotationsForFirestore(
  rallies: RallyAnnotation[]
): Array<Record<string, unknown>> {
  return rallies.slice(0, 200).map((r) => {
    const out: Record<string, unknown> = {
      id: r.id,
      start_sec: Math.round(r.start_sec * 10) / 10,
      end_sec: Math.round(r.end_sec * 10) / 10,
      court_mode: r.court_mode,
      server_side: r.server_side,
      serve_number: r.serve_number,
      serve_box: r.serve_box,
      outcome: r.outcome,
      by_side: r.by_side,
      winner_side: r.winner_side ?? null,
      bounces: (r.bounces || []).slice(0, 30).map((b) => ({
        ts_sec: Math.round(b.ts_sec * 10) / 10,
        side: b.side,
        call: b.call,
      })),
      notes: (r.notes || '').trim().slice(0, 300),
      created_at: r.created_at || new Date().toISOString(),
    };
    if (r.video_file) out.video_file = r.video_file.slice(0, 160);
    if (r.source === 'auto_draft' || r.source === 'human') out.source = r.source;
    if (typeof r.verified === 'boolean') out.verified = r.verified;
    return out;
  });
}

export function loadRallyAnnotations(videoKey: string): RallyAnnotation[] {
  if (!videoKey) return [];
  const buckets = readAllBuckets();
  const list = buckets[videoKey];
  if (!Array.isArray(list)) return [];
  return list
    .map(normalizeRallyAnnotation)
    .filter((x): x is RallyAnnotation => Boolean(x))
    .sort((a, b) => a.start_sec - b.start_sec);
}

export function saveRallyAnnotations(videoKey: string, rallies: RallyAnnotation[]): void {
  if (!videoKey) return;
  const buckets = readAllBuckets();
  const sorted = rallies
    .map(normalizeRallyAnnotation)
    .filter((x): x is RallyAnnotation => Boolean(x))
    .sort((a, b) => a.start_sec - b.start_sec)
    .slice(0, 200);
  buckets[videoKey] = sorted;
  writeAllBuckets(buckets);
}

export function mergeRallyAnnotations(
  local: RallyAnnotation[],
  remote?: RallyAnnotation[]
): RallyAnnotation[] {
  const byId = new Map<string, RallyAnnotation>();
  for (const r of remote || []) {
    const n = normalizeRallyAnnotation(r);
    if (n) byId.set(n.id, n);
  }
  for (const r of local) {
    const n = normalizeRallyAnnotation(r);
    if (n) byId.set(n.id, n);
  }
  return Array.from(byId.values()).sort((a, b) => a.start_sec - b.start_sec);
}

export function buildAnnotationsExportPayload(
  videoName: string,
  rallies: RallyAnnotation[]
): {
  version: number;
  updated_at: string;
  videos: Array<{ file_name: string }>;
  rallies: RallyAnnotation[];
} {
  return {
    version: 1,
    updated_at: new Date().toISOString(),
    videos: videoName ? [{ file_name: videoName }] : [],
    rallies: [...rallies].sort((a, b) => a.start_sec - b.start_sec),
  };
}

export function parseImportedAnnotations(jsonText: string): RallyAnnotation[] | null {
  try {
    const parsed = JSON.parse(jsonText) as unknown;
    const rawList = Array.isArray(parsed)
      ? parsed
      : parsed && typeof parsed === 'object' && Array.isArray((parsed as { rallies?: unknown[] }).rallies)
        ? (parsed as { rallies: unknown[] }).rallies
        : null;
    if (!rawList) return null;
    return rawList
      .map(normalizeRallyAnnotation)
      .filter((x): x is RallyAnnotation => Boolean(x))
      .sort((a, b) => a.start_sec - b.start_sec);
  } catch {
    return null;
  }
}

export function downloadAnnotationsJson(videoName: string, rallies: RallyAnnotation[]): void {
  const payload = buildAnnotationsExportPayload(videoName, rallies);
  const blob = new Blob([`${JSON.stringify(payload, null, 2)}\n`], {
    type: 'application/json',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const safeBase = (videoName || 'linejudge').replace(/[^a-zA-Z0-9._-]+/g, '_').replace(/\.[^.]+$/, '');
  a.href = url;
  a.download = `${safeBase || 'linejudge'}_annotations.json`;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

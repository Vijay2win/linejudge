import type { Timestamp } from 'firebase/firestore';

export interface BridgeStatus {
  online: boolean;
  worker_connected?: boolean;
  hostname?: string;
  version?: string;
  apns_enabled?: boolean;
  last_seen?: Timestamp | null;
}

export interface ChatMessageRecord {
  id: string;
  text: string;
  status: 'pending' | 'processing' | 'answered' | 'error';
  requested_by: string;
  channel?: 'web' | 'telegram' | 'tennis_web';
  created_at?: Timestamp | null;
  reply?: string;
  actions?: string[];
  snapshot_data_url?: string;
  error?: string;
  latency_ms?: number;
}

export interface OutSequenceFrame {
  frame_index: number;
  label: string;
  is_bounce: boolean;
  bbox?: [number, number, number, number] | null;
  image_data_url: string;
}

export interface TennisLineCall {
  verdict: 'IN' | 'OUT' | 'FAULT' | 'LET' | 'UNCLEAR';
  is_fault?: boolean;
  is_net?: boolean;
  call_label?: 'FAULT' | 'OUT' | 'NET' | 'IN' | 'UNCLEAR';
  court_side?: 'near' | 'far' | 'net' | 'unknown';
  confidence: number;
  line_name?: string;
  margin?: string;
  explanation: string;
  coaching_tip?: string;
  watch_message?: string;
  snapshot_data_url?: string;
  key_frame_data_url?: string;
  zoom_crop_data_url?: string;
  bounce_bbox?: [number, number, number, number] | null;
  out_sequence?: OutSequenceFrame[];
  timestamp_sec?: number;
  bounce_sec?: number;
  analysis_mode?: string;
  captured_at_ms?: number;
  source_kind?: 'auto' | 'manual' | 'watch' | 'scoreboard';
  shot_type?: string;
  est_speed_mph?: number;
  court_xy?: [number, number] | null;
}

export interface ResolvedStreamResult {
  ok?: boolean;
  stream_url: string;
  stream_type: 'hls' | 'video' | 'mjpeg';
  source_url: string;
  embed_url?: string;
  snapshot_url?: string;
  page_title?: string;
  single_court_note?: string;
}

export interface StoragePolicy {
  max_storage_gb: number;
  max_training_gb: number;
  auto_transcode_proxy: boolean;
  auto_harvest_training: boolean;
  protect_starred: boolean;
  hard_max_cap_gb: number;
  updated_at?: string;
}

export interface TrainingHarvestSummary {
  harvested_matches: number;
  total_rallies: number;
  verified_rallies: number;
  total_clips: number;
  total_frames: number;
  total_line_calls: number;
  training_bytes: number;
  longest_rally_sec: number;
  longest_rally_shots: number;
  fastest_shot_mph: number;
  updated_at?: string;
}

export interface ArchiveStorageStats {
  total_files: number;
  total_bytes: number;
  masters_bytes?: number;
  proxies_bytes?: number;
  training_bytes?: number;
  other_bytes?: number;
  cap_bytes?: number;
  training_cap_bytes?: number;
  hard_max_cap_gb?: number;
  used_pct?: number;
  remaining_bytes?: number;
  disk_free_bytes: number;
  disk_total_bytes: number;
  active_count: number;
  policy?: StoragePolicy;
  training_summary?: TrainingHarvestSummary;
}

export type RallyOutcome =
  | 'serve_fault_net'
  | 'serve_fault_long'
  | 'serve_fault_wide'
  | 'serve_fault_wrong_box'
  | 'double_fault'
  | 'let'
  | 'rally_net'
  | 'rally_out_long'
  | 'rally_out_wide'
  | 'double_bounce'
  | 'winner'
  | 'other';

export interface RallyBounceAnnotation {
  ts_sec: number;
  side: 'near' | 'far' | 'net';
  call: 'IN' | 'OUT' | 'FAULT' | 'NET';
}

export type RallyTimelineKind =
  | 'serve_start'
  | 'rally_start'
  | 'serve_in'
  | 'racket'
  | 'bounce_in'
  | 'out'
  | 'fault'
  | 'net'
  | 'point_end'
  | 'dead_ball'
  | 'spark_call';

export interface RallyTimelineEvent {
  id: string;
  timestampSec: number;
  wallMs: number;
  pointNumber: number;
  kind: RallyTimelineKind;
  badge: string;
  detail: string;
  side?: 'near' | 'far' | 'net';
  courtXY?: [number, number];
}

export interface RallyAnnotation {
  id: string;
  video_file?: string;
  start_sec: number;
  end_sec: number;
  court_mode: 'singles' | 'doubles';
  server_side: 'near' | 'far' | 'unknown';
  serve_number: 1 | 2;
  serve_box: 'deuce' | 'ad' | 'unknown';
  outcome: RallyOutcome;
  by_side: 'near' | 'far' | 'unknown';
  winner_side: 'near' | 'far' | null;
  bounces: RallyBounceAnnotation[];
  notes: string;
  created_at: string;
  source?: 'human' | 'auto_draft';
  verified?: boolean;
}

export interface StreamArchiveItem {
  recording_id: string;
  session_id: string;
  filename: string;
  host_path: string;
  size_bytes: number;
  duration_sec: number;
  status: string;
  active: boolean;
  source_kind?: string;
  court_mode?: string;
  title?: string;
  started_at?: string;
  ended_at?: string;
  line_call_count?: number;
  starred?: boolean;
  protected?: boolean;
  notes?: string;
  tags?: string[];
  analyzed?: boolean;
  overall_grade?: string;
  highlight_count?: number;
  lowlight_count?: number;
  rally_annotations?: RallyAnnotation[];
  rally_annotation_count?: number;
  has_proxy?: boolean;
  proxy_size_bytes?: number;
  proxy_status?: string;
  harvested?: boolean;
  harvest_clip_count?: number;
  harvest_frame_count?: number;
  harvest_bytes?: number;
  harvested_at?: string;
  longest_rally_sec?: number;
  longest_rally_shots?: number;
  longest_rally_start_sec?: number;
  fastest_shot_mph?: number;
  thumbnail_data_url?: string;
}

export interface TennisShotPlacement {
  x: number;
  y: number;
  shot_type: string;
  outcome: 'in' | 'out' | 'winner' | 'error';
  speed_mph?: number;
}

export interface TennisShotBreakdown {
  forehands?: number;
  backhands?: number;
  serves?: number;
  volleys?: number;
  overheads?: number;
  avg_forehand_mph?: number;
  avg_backhand_mph?: number;
  max_serve_mph?: number;
  deep_shot_pct?: number;
  net_approaches?: number;
}

export interface TennisHighlightItem {
  timestamp_sec?: number;
  frame_index?: number;
  shot_type?: string;
  speed_mph?: number;
  title: string;
  note: string;
  fix?: string;
  thumbnail_data_url?: string;
}

export interface TennisSessionRecord {
  session_id: string;
  title: string;
  overall_grade: string;
  summary: string;
  metrics?: {
    consistency_score?: number;
    footwork_score?: number;
    positioning_score?: number;
    estimated_rallies?: number;
    avg_rally_shots?: number;
  };
  shot_breakdown?: TennisShotBreakdown;
  shot_placements?: TennisShotPlacement[];
  highlights?: TennisHighlightItem[];
  lowlights?: TennisHighlightItem[];
  drills?: string[];
  strategy_insights?: {
    winning_patterns?: string[];
    losing_patterns?: string[];
    estimated_level?: string;
    play_style?: string;
  };
  line_calls?: TennisLineCall[];
  match_score?: {
    summary: string;
    sets_me?: number;
    sets_opp?: number;
    games_me?: number;
    games_opp?: number;
    completed_sets?: Array<{ me: number; opp: number }>;
  };
  live_stats?: {
    firstServesIn?: number;
    firstServesTotal?: number;
    secondServesIn?: number;
    secondServesTotal?: number;
    aces?: number;
    doubleFaults?: number;
    winnersMe?: number;
    winnersOpp?: number;
    unforcedErrorsMe?: number;
    unforcedErrorsOpp?: number;
    pointsPlayed?: number;
  };
  duration_sec?: number;
  source?: string;
  archive_recording_id?: string;
  archive_filename?: string;
  archive_host_path?: string;
  archive_size_bytes?: number;
  starred?: boolean;
  notes?: string;
  created_at?: Timestamp | null;
}

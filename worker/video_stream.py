"""Native video clip capture & keyframe extraction helpers for Qwen4 video understanding.

Supports:
- Decoding `data:video/mp4;base64,...` / `data:video/webm;base64,...` clips sent from iPhone/Chrome
- Direct server-side HLS `.m3u8` clip capture on DGX Spark via `ffmpeg` (zero client frame upload!)
- Extracting chronological JPEG keyframes from a video clip for PIL bounding-box & OUT sequence rendering
"""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

from stream_resolver import validate_public_http_url

logger = logging.getLogger("linejudge.video_stream")

MAX_VIDEO_CLIP_BYTES = 1_400_000  # ~1.4 MB raw (~1.85 MB b64) safely fast for loopback Qwen4
HARD_MAX_STORAGE_CAP_GB = 200.0
DEFAULT_STORAGE_CAP_GB = 200.0
DEFAULT_TRAINING_CAP_GB = 40.0
MIN_STORAGE_CAP_GB = 10.0
MIN_TRAINING_CAP_GB = 2.0
PROTECTED_RECORDING_IDS = frozenset(
    {
        "20261224_164722_tennis_1798130841553",
        "20261224_165114_tennis_1798131074116",
        "20261224_193909_tennis_1798141149062",
    }
)
_GIB = 1024 * 1024 * 1024


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    continue
    except OSError:
        return total
    return total


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def decode_video_data_url(data_url: str) -> tuple[bytes, str]:
    """Decode `data:video/<mime>;base64,...` into (raw_bytes, ext)."""
    raw = (data_url or "").strip()
    if not raw:
        raise ValueError("Empty video_data_url")
    ext = "mp4"
    payload = raw
    if raw.startswith("data:") and "," in raw:
        header, payload = raw.split(",", 1)
        low_h = header.lower()
        if "webm" in low_h:
            ext = "webm"
        elif "quicktime" in low_h or "mov" in low_h:
            ext = "mov"
        else:
            ext = "mp4"
    video_bytes = base64.b64decode(payload)
    if not video_bytes:
        raise ValueError("Decoded empty video clip")
    if len(video_bytes) > 6 * 1024 * 1024:
        raise ValueError("Video clip exceeds 6 MiB safety limit")
    return video_bytes, ext


def encode_video_data_url(video_bytes: bytes, mime: str = "video/mp4") -> str:
    return f"data:{mime};base64," + base64.b64encode(video_bytes).decode("ascii")


async def normalize_video_to_mp4_data_url(data_url: str, *, slowmo_factor: float = 1.0) -> str:
    """Convert any client-recorded clip (WebM/MP4) into a clean faststart H.264 MP4 for Qwen4 video_url."""
    raw = (data_url or "").strip()
    if not raw or not has_ffmpeg():
        return raw
    video_bytes, ext = decode_video_data_url(raw)
    factor = max(1.0, min(4.0, float(slowmo_factor)))
    if ext == "mp4" and factor <= 1.01:
        return raw
    with tempfile.TemporaryDirectory(prefix="lj_mp4_") as td:
        td_path = Path(td)
        in_path = td_path / f"in.{ext}"
        out_path = td_path / "out.mp4"
        in_path.write_bytes(video_bytes)
        vf_parts = ["scale='min(768,iw)':-2"]
        if factor > 1.01:
            vf_parts.append(f"setpts={factor:.2f}*PTS")
        args = [
            "-y",
            "-i",
            str(in_path),
            "-vf",
            ",".join(vf_parts),
            "-r",
            "10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(out_path),
        ]
        rc, err = await _run_ffmpeg(args, timeout_sec=12.0)
        if rc != 0 or not out_path.exists():
            logger.warning("Video MP4 normalize skipped (rc=%d): %s", rc, err.decode("utf-8", "ignore")[:140])
            return raw
        mp4_bytes = out_path.read_bytes()
        if not mp4_bytes:
            return raw
        return encode_video_data_url(mp4_bytes, "video/mp4")


async def extract_bounce_triplet_from_video_bytes(
    video_bytes: bytes,
    *,
    ext: str = "mp4",
    fps: int = 10,
    hint_bounce_sec: Optional[float] = None,
) -> list[tuple[bytes, str]]:
    """Extract high-speed 10fps frames from a short clip and return a 5-frame bounce burst
    centered on the final lowest-Y moving yellow ball cluster!

    Why: SGLang's default QwenVL video processor samples video_url at 2.0 FPS (every 500ms), which
    routinely steps over a 66-100ms ground bounce. Pairing video_url with this exact 10fps burst
    guarantees Qwen4 ALWAYS sees the true ground-contact frame regardless of clip phase offset,
    while keeping inference ultra-fast!
    """
    if not video_bytes or not has_ffmpeg():
        return []
    try:
        from PIL import Image
    except ImportError:
        return []

    with tempfile.TemporaryDirectory(prefix="lj_btrip_") as td:
        td_path = Path(td)
        in_path = td_path / f"clip.{ext}"
        in_path.write_bytes(video_bytes)
        out_pattern = str(td_path / "f_%03d.jpg")

        args = [
            "-y",
            "-i",
            str(in_path),
            "-vf",
            f"fps={fps},scale='min(768,iw)':-2",
            "-frames:v",
            "64",
            "-q:v",
            "3",
            out_pattern,
        ]
        rc, _err = await _run_ffmpeg(args, timeout_sec=10.0)
        if rc != 0:
            return []

        files = sorted(td_path.glob("f_*.jpg"))
        if len(files) < 3:
            return []

        def _hint_fallback_burst() -> list[tuple[bytes, str]]:
            if hint_bounce_sec is None or hint_bounce_sec < 0.0:
                return []
            center_idx = max(0, min(len(files) - 1, int(round(hint_bounce_sec * fps))))
            burst: list[tuple[bytes, str]] = []
            # Asymmetric lookback captures slightly late client bounce hints before rebound
            for seq_i, offset in enumerate((-4, -2, -1, 0, 1), 1):
                fi = max(0, min(len(files) - 1, center_idx + offset))
                raw = files[fi].read_bytes()
                if raw:
                    burst.append((raw, f"bounce_seq_{seq_i} (t={fi / fps:.2f}s)"))
            return burst

        imgs = []
        valid_files = []
        for fp in files:
            try:
                imgs.append(Image.open(fp).convert("RGB").resize((256, 144)))
                valid_files.append(fp)
            except Exception:
                continue
        if len(imgs) < 3:
            return _hint_fallback_burst()

        pxs = [im.load() for im in imgs]
        cands: list[tuple[int, float, float, int]] = []
        for idx in range(1, len(imgs) - 1):
            ppx = pxs[idx - 1]
            cpx = pxs[idx]
            npx = pxs[idx + 1]

            # 3-frame differencing: a moving yellow tennis ball is present at (x, y) in cur
            # and ABSENT in both prev and next (eliminates static green surround revealed behind walking legs!).
            bins: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for y in range(24, 144):
                for x in range(6, 250):
                    r, g, b = cpx[x, y]
                    if g > 132 and r > 116 and g - b > 40 and r - b > 22 and g >= r - 18:
                        pr, pg, pb = ppx[x, y]
                        if abs(r - pr) + abs(g - pg) + abs(b - pb) > 38:
                            nr, ng, nb = npx[x, y]
                            if abs(r - nr) + abs(g - ng) + abs(b - nb) > 38:
                                key = (x // 12, y // 12)
                                bins.setdefault(key, []).append((x, y))

            if bins:
                visited: set[tuple[int, int]] = set()
                for seed in list(bins.keys()):
                    if seed in visited:
                        continue
                    stack = [seed]
                    visited.add(seed)
                    pts: list[tuple[int, int]] = []
                    while stack:
                        cx_b, cy_b = stack.pop()
                        pts.extend(bins[(cx_b, cy_b)])
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                nb = (cx_b + dx, cy_b + dy)
                                if nb in bins and nb not in visited:
                                    visited.add(nb)
                                    stack.append(nb)
                    if 2 <= len(pts) <= 220:
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        span_x = max(xs) - min(xs)
                        span_y = max(ys) - min(ys)
                        if span_x <= 42 and span_y <= 42:
                            cands.append(
                                (
                                    idx,
                                    (sum(xs) / len(xs)) / 256.0,
                                    (sum(ys) / len(ys)) / 144.0,
                                    len(pts),
                                )
                            )

        if not cands:
            return _hint_fallback_burst()

        # Remove persistent/static player spots (yellow shirts, shoes, walking shadows):
        # a real moving tennis ball never stays inside the same 6%x6% grid cell for >= 4 frames.
        cell_frames: dict[tuple[int, int], set[int]] = {}
        for idx_i, cx_i, cy_i, _n_i in cands:
            gx, gy = int(cx_i * 16), int(cy_i * 16)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cell_frames.setdefault((gx + dx, gy + dy), set()).add(idx_i)
        moving = [c for c in cands if len(cell_frames[(int(c[1] * 16), int(c[2] * 16))]) <= 3]
        if not moving:
            return _hint_fallback_burst()

        # Prefer candidates that belong to a real multi-frame moving ball trajectory
        # (at least 1 other moving detection within 1..6 frames and dx <= 0.38).
        strong_moving = [c for c in moving if c[3] >= 4] or moving
        traj_cands = [
            c for c in strong_moving
            if any(
                o[0] != c[0] and 1 <= abs(o[0] - c[0]) <= 6 and abs(o[1] - c[1]) <= 0.38
                for o in strong_moving
            )
        ]
        pool = traj_cands or strong_moving

        # When hint_bounce_sec is provided, snap to the true local lowest-Y moving ball
        # in [hint - 0.85s, hint + 0.45s] so late client hints never miss the ground bounce.
        using_local_hint = False
        if hint_bounce_sec is not None and hint_bounce_sec >= 0.0:
            lo_f = (hint_bounce_sec - 0.85) * fps
            hi_f = (hint_bounce_sec + 0.45) * fps
            local_pool = [c for c in pool if lo_f <= c[0] <= hi_f]
            if not local_pool:
                return _hint_fallback_burst()
            pool = local_pool
            using_local_hint = True

        # Pick the lowest moving-ball observation in the active trajectory (works for BOTH far-side
        # shots where all observations are in the far half AND near-side shots!); if an adjacent
        # moving observation within 2..6 frames brackets a ground bounce (descent -> rebound),
        # center right between them so the exact ground touch is captured!
        lowest = max(pool, key=lambda c: c[2])
        best_idx = lowest[0]
        bracket = [
            c for c in pool
            if c[0] != lowest[0] and 2 <= abs(c[0] - lowest[0]) <= 6 and abs(c[1] - lowest[1]) <= 0.38
        ]
        if bracket:
            before = [c for c in bracket if c[0] < lowest[0]]
            partner = max(before, key=lambda c: c[2]) if before else max(bracket, key=lambda c: c[2])
            if partner[2] >= 0.45 and lowest[2] >= 0.55:
                best_idx = (lowest[0] + partner[0]) // 2

        # Return a 5-frame high-speed sequence around best_idx
        # so Qwen4 sees: descent -> exact ground touch -> immediate upward rebound!
        offsets = (-2, -1, 0, 1, 2) if using_local_hint else (-2, -1, 0, 1, 3)
        burst: list[tuple[bytes, str]] = []
        for seq_i, offset in enumerate(offsets, 1):
            fi = max(0, min(len(valid_files) - 1, best_idx + offset))
            raw = valid_files[fi].read_bytes()
            if raw:
                burst.append((raw, f"bounce_seq_{seq_i} (t={fi / fps:.2f}s)"))
        return burst


async def _run_ffmpeg(args: list[str], timeout_sec: float = 15.0) -> tuple[int, bytes]:
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        return int(proc.returncode or 0), err
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        await proc.communicate()
        return 124, b"ffmpeg timed out"


async def extract_frames_from_video_bytes(
    video_bytes: bytes,
    *,
    ext: str = "mp4",
    max_frames: int = 6,
    focus_sec: Optional[float] = None,
) -> list[tuple[bytes, str]]:
    """Extract chronological JPEG frames from a short video clip for CV bounce box & OUT feed."""
    if not video_bytes or not has_ffmpeg():
        return []
    with tempfile.TemporaryDirectory(prefix="lj_vframes_") as td:
        td_path = Path(td)
        in_path = td_path / f"clip.{ext}"
        in_path.write_bytes(video_bytes)
        out_pattern = str(td_path / "f_%02d.jpg")

        # Extract ~2 fps (or centered around focus_sec) scaled to 860px wide for crisp ball detection
        args = ["-y"]
        if focus_sec is not None and focus_sec > 0.6:
            args += ["-ss", f"{max(0.0, focus_sec - 0.6):.2f}", "-t", "1.4"]
        args += [
            "-i",
            str(in_path),
            "-vf",
            f"fps=2.5,scale='min(860,iw)':-2",
            "-frames:v",
            str(max(1, min(10, max_frames))),
            "-q:v",
            "4",
            out_pattern,
        ]
        rc, err = await _run_ffmpeg(args, timeout_sec=12.0)
        if rc != 0:
            logger.debug("ffmpeg frame extract returned rc=%d: %s", rc, err.decode("utf-8", "ignore")[:180])
            return []

        frames: list[tuple[bytes, str]] = []
        for idx, jpg in enumerate(sorted(td_path.glob("f_*.jpg")), 1):
            raw = jpg.read_bytes()
            if raw:
                t_est = (max(0.0, (focus_sec or 0.4) - 0.6) if focus_sec else 0.0) + (idx - 1) * 0.4
                frames.append((raw, f"t={t_est:.1f}s"))
        return frames


async def capture_hls_clip_and_frames(
    stream_url: str,
    *,
    duration_sec: float = 3.5,
    max_frames: int = 6,
) -> tuple[str, list[tuple[bytes, str]]]:
    """Capture a live MP4 clip + chronological keyframes straight from a public HLS stream on Spark."""
    clean_url = validate_public_http_url(stream_url, resolve_dns=True)
    if not has_ffmpeg():
        raise RuntimeError("ffmpeg is not installed in linejudge-worker container")

    dur = max(1.5, min(6.0, float(duration_sec)))
    with tempfile.TemporaryDirectory(prefix="lj_hls_") as td:
        td_path = Path(td)
        mp4_path = td_path / "live_clip.mp4"
        args = [
            "-y",
            "-live_start_index",
            "-2",
            "-i",
            clean_url,
            "-t",
            f"{dur:.1f}",
            "-vf",
            "scale='min(768,iw)':-2",
            "-r",
            "10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "27",
            "-movflags",
            "+faststart",
            "-an",
            str(mp4_path),
        ]
        rc, err = await _run_ffmpeg(args, timeout_sec=14.0)
        if rc != 0 or not mp4_path.exists():
            raise RuntimeError(
                f"Could not capture live HLS video clip ({err.decode('utf-8', 'ignore')[:160]})"
            )
        clip_bytes = mp4_path.read_bytes()
        if not clip_bytes:
            raise RuntimeError("Captured empty HLS clip")
        frames = await extract_frames_from_video_bytes(clip_bytes, ext="mp4", max_frames=max_frames)
        return encode_video_data_url(clip_bytes, "video/mp4"), frames


def _sanitize_url_for_meta(url: str) -> str:
    """Strip credentials, query string, and fragment before saving stream URLs to metadata."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{host}:{parts.port}" if parts.port else host
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except Exception:
        return raw.split("?", 1)[0].split("#", 1)[0]


def _safe_slug(val: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (val or "").strip()).strip("_")
    return (cleaned or "session")[:64]


def _summarize_line_calls_for_meta(
    line_calls: Optional[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Keep compact training labels from line calls without storing base64 media payloads."""
    if not isinstance(line_calls, list):
        return []
    keep_keys = (
        "verdict",
        "call_label",
        "confidence",
        "court_side",
        "line_name",
        "margin",
        "shot_type",
        "est_speed_mph",
        "court_xy",
        "bounce_bbox",
        "timestamp_sec",
        "bounce_sec",
        "explanation",
    )
    out: list[dict[str, Any]] = []
    for item in line_calls[:500]:
        if not isinstance(item, dict):
            continue
        slim: dict[str, Any] = {}
        for k in keep_keys:
            if k in item and item[k] is not None:
                slim[k] = item[k]
        if slim:
            out.append(slim)
    return out


class StreamArchiveManager:
    """Background zero-reencode MP4 archiver for remote court links with JSON training sidecars."""

    def __init__(
        self,
        recordings_dir: Path,
        host_recordings_dir: str = "/home/vijay/linejudge-worker/data/recordings",
        default_max_duration_sec: int = 7200,
        max_concurrent: int = 2,
        training_dir: Optional[Path] = None,
    ) -> None:
        self.recordings_dir = Path(recordings_dir)
        self.training_dir = Path(training_dir) if training_dir is not None else self.recordings_dir.parent / "training_harvest"
        self.host_recordings_dir = str(host_recordings_dir).rstrip("/")
        self.default_max_duration_sec = int(default_max_duration_sec)
        self.max_concurrent = max(1, int(max_concurrent))
        self._active: dict[str, dict[str, Any]] = {}
        self._upload_active: set[str] = set()
        self._replays: dict[str, dict[str, Any]] = {}
        self._replay_dir = Path(tempfile.gettempdir()) / "linejudge_replays"
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._pipeline_active: set[str] = set()
        self._policy_path = self.recordings_dir / ".storage_policy.json"

    def get_storage_policy(self) -> dict[str, Any]:
        defaults = {
            "max_storage_gb": DEFAULT_STORAGE_CAP_GB,
            "max_training_gb": DEFAULT_TRAINING_CAP_GB,
            "auto_transcode_proxy": True,
            "auto_harvest_training": True,
            "protect_starred": True,
            "hard_max_cap_gb": HARD_MAX_STORAGE_CAP_GB,
        }
        try:
            if self._policy_path.exists():
                raw = json.loads(self._policy_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cap_gb = max(
                        MIN_STORAGE_CAP_GB,
                        min(HARD_MAX_STORAGE_CAP_GB, float(raw.get("max_storage_gb", DEFAULT_STORAGE_CAP_GB))),
                    )
                    max_tr_allowed = min(100.0, cap_gb * 0.5)
                    tr_gb = max(
                        MIN_TRAINING_CAP_GB,
                        min(max_tr_allowed, float(raw.get("max_training_gb", DEFAULT_TRAINING_CAP_GB))),
                    )
                    return {
                        "max_storage_gb": round(cap_gb, 1),
                        "max_training_gb": round(tr_gb, 1),
                        "auto_transcode_proxy": bool(raw.get("auto_transcode_proxy", True)),
                        "auto_harvest_training": bool(raw.get("auto_harvest_training", True)),
                        "protect_starred": bool(raw.get("protect_starred", True)),
                        "hard_max_cap_gb": HARD_MAX_STORAGE_CAP_GB,
                    }
        except Exception as exc:
            logger.debug("Using default storage policy: %s", exc)
        return defaults

    def update_storage_policy(
        self,
        *,
        max_storage_gb: Optional[float] = None,
        max_training_gb: Optional[float] = None,
        auto_transcode_proxy: Optional[bool] = None,
        auto_harvest_training: Optional[bool] = None,
        protect_starred: Optional[bool] = None,
    ) -> dict[str, Any]:
        cur = self.get_storage_policy()
        cap_gb = (
            float(max_storage_gb) if max_storage_gb is not None else float(cur["max_storage_gb"])
        )
        cap_gb = max(MIN_STORAGE_CAP_GB, min(HARD_MAX_STORAGE_CAP_GB, cap_gb))
        max_tr_allowed = min(100.0, cap_gb * 0.5)
        tr_gb = (
            float(max_training_gb) if max_training_gb is not None else float(cur["max_training_gb"])
        )
        tr_gb = max(MIN_TRAINING_CAP_GB, min(max_tr_allowed, tr_gb))
        updated = {
            "max_storage_gb": round(cap_gb, 1),
            "max_training_gb": round(tr_gb, 1),
            "auto_transcode_proxy": (
                bool(auto_transcode_proxy)
                if auto_transcode_proxy is not None
                else bool(cur["auto_transcode_proxy"])
            ),
            "auto_harvest_training": (
                bool(auto_harvest_training)
                if auto_harvest_training is not None
                else bool(cur["auto_harvest_training"])
            ),
            "protect_starred": (
                bool(protect_starred)
                if protect_starred is not None
                else bool(cur["protect_starred"])
            ),
            "hard_max_cap_gb": HARD_MAX_STORAGE_CAP_GB,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self.recordings_dir.mkdir(parents=True, exist_ok=True)
            tmp = self._policy_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(updated, indent=2), encoding="utf-8")
            tmp.replace(self._policy_path)
        except Exception as exc:
            logger.warning("Failed persisting storage policy: %s", exc)
        return updated

    def _schedule_post_save_pipeline(self, recording_id: str, *, include_proxy: bool = True) -> None:
        rid = _safe_slug(recording_id)
        if not rid or rid in self._pipeline_active:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        policy = self.get_storage_policy()
        want_proxy = include_proxy and bool(policy.get("auto_transcode_proxy", True))
        want_harvest = bool(policy.get("auto_harvest_training", True))
        if not want_proxy and not want_harvest:
            return

        async def _runner() -> None:
            self._pipeline_active.add(rid)
            try:
                if want_proxy:
                    await self.transcode_proxy(recording_id=rid)
                if want_harvest:
                    await self.harvest_training_data(recording_id=rid)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Post-save pipeline failed for %s: %s", rid, exc)
            finally:
                self._pipeline_active.discard(rid)

        task = loop.create_task(_runner(), name=f"lj_pipeline_{rid[:20]}")
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    @staticmethod
    def _compute_superlatives(meta: dict[str, Any]) -> dict[str, Any]:
        longest_rally_sec = float(meta.get("longest_rally_sec", 0.0) or 0.0)
        longest_rally_shots = int(meta.get("longest_rally_shots", 0) or 0)
        longest_rally_start_sec = float(meta.get("longest_rally_start_sec", 0.0) or 0.0)
        fastest_shot_mph = int(round(float(meta.get("fastest_shot_mph", 0) or 0)))

        for r in meta.get("rally_annotations") or []:
            if not isinstance(r, dict):
                continue
            try:
                s0 = float(r.get("start_sec", 0.0) or 0.0)
                s1 = float(r.get("end_sec", 0.0) or 0.0)
                dur = round(max(0.0, s1 - s0), 1)
                if dur > longest_rally_sec:
                    longest_rally_sec = dur
                    longest_rally_start_sec = round(max(0.0, s0), 1)
                b_cnt = len(r.get("bounces") or [])
                if b_cnt > longest_rally_shots:
                    longest_rally_shots = b_cnt
            except (TypeError, ValueError):
                continue

        for grp_key in ("line_calls", "highlights"):
            for item in meta.get(grp_key) or []:
                if not isinstance(item, dict):
                    continue
                spd = item.get("est_speed_mph") if grp_key == "line_calls" else item.get("speed_mph")
                try:
                    si = int(round(float(spd or 0)))
                    if 20 <= si <= 165 and si > fastest_shot_mph:
                        fastest_shot_mph = si
                except (TypeError, ValueError):
                    continue

        return {
            "longest_rally_sec": round(longest_rally_sec, 1),
            "longest_rally_shots": int(longest_rally_shots),
            "longest_rally_start_sec": round(longest_rally_start_sec, 1),
            "fastest_shot_mph": int(fastest_shot_mph),
        }

    def _source_video_for_processing(self, rid: str, mp4_path: Path) -> Path:
        proxy_path = self.recordings_dir / f"{rid}.proxy.mp4"
        try:
            if proxy_path.exists() and proxy_path.stat().st_size > 0:
                return proxy_path
        except OSError:
            pass
        return mp4_path

    def _apply_superlatives_patch(
        self,
        meta: dict[str, Any],
        *,
        longest_rally_sec: Optional[float] = None,
        longest_rally_shots: Optional[int] = None,
        longest_rally_start_sec: Optional[float] = None,
        fastest_shot_mph: Optional[int] = None,
    ) -> None:
        if longest_rally_sec is not None:
            try:
                val = round(max(0.0, float(longest_rally_sec)), 1)
                if val > float(meta.get("longest_rally_sec", 0.0) or 0.0):
                    meta["longest_rally_sec"] = val
                    if longest_rally_start_sec is not None:
                        meta["longest_rally_start_sec"] = round(max(0.0, float(longest_rally_start_sec)), 1)
            except (TypeError, ValueError):
                pass
        elif longest_rally_start_sec is not None and not meta.get("longest_rally_start_sec"):
            try:
                meta["longest_rally_start_sec"] = round(max(0.0, float(longest_rally_start_sec)), 1)
            except (TypeError, ValueError):
                pass
        if longest_rally_shots is not None:
            try:
                val_i = max(0, int(longest_rally_shots))
                if val_i > int(meta.get("longest_rally_shots", 0) or 0):
                    meta["longest_rally_shots"] = val_i
            except (TypeError, ValueError):
                pass
        if fastest_shot_mph is not None:
            try:
                val_s = max(0, min(165, int(round(float(fastest_shot_mph)))))
                if val_s > int(meta.get("fastest_shot_mph", 0) or 0):
                    meta["fastest_shot_mph"] = val_s
            except (TypeError, ValueError):
                pass

    @property
    def active_count(self) -> int:
        return len(self._active) + len(self._upload_active)

    def _host_path(self, filename: str) -> str:
        return f"{self.host_recordings_dir}/{filename}"

    def _write_meta(self, meta_path: Path, meta: dict[str, Any]) -> None:
        try:
            self.recordings_dir.mkdir(parents=True, exist_ok=True)
            tmp = meta_path.with_suffix(".meta.json.tmp")
            tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(meta_path)
        except Exception as exc:
            logger.warning("Failed writing archive meta %s: %s", meta_path, exc)

    def _read_meta(self, meta_path: Path) -> dict[str, Any]:
        try:
            if meta_path.exists():
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {}

    async def start(
        self,
        *,
        session_id: str,
        stream_url: str,
        court_mode: str = "doubles",
        title: str = "",
        max_duration_sec: Optional[int] = None,
    ) -> dict[str, Any]:
        clean_url = validate_public_http_url(stream_url, resolve_dns=True)
        if not has_ffmpeg():
            raise RuntimeError("ffmpeg is not installed in linejudge-worker container")

        max_sec = max(60, min(14400, int(max_duration_sec or self.default_max_duration_sec)))
        safe_sid = _safe_slug(session_id)

        # Stop any existing recording for the same session_id first
        for rid, rec in list(self._active.items()):
            if rec.get("session_id") == safe_sid:
                await self.stop(recording_id=rid)

        # Enforce max concurrent archive limit by stopping the oldest active recording
        while len(self._active) >= self.max_concurrent:
            oldest_rid = min(self._active.keys(), key=lambda k: float(self._active[k].get("started_mono", 0.0)))
            await self.stop(recording_id=oldest_rid)

        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        recording_id = f"{stamp}_{safe_sid}"
        filename = f"{recording_id}.mp4"
        mp4_path = self.recordings_dir / filename
        meta_path = self.recordings_dir / f"{recording_id}.meta.json"
        host_path = self._host_path(filename)
        started_at = datetime.now(timezone.utc).isoformat()
        started_mono = time.monotonic()

        meta: dict[str, Any] = {
            "recording_id": recording_id,
            "session_id": str(session_id).strip() or safe_sid,
            "filename": filename,
            "host_path": host_path,
            "source_kind": "remote_stream",
            "court_mode": "singles" if str(court_mode).strip().lower() == "singles" else "doubles",
            "title": str(title or "").strip()[:120],
            "source_url": _sanitize_url_for_meta(clean_url),
            "started_at": started_at,
            "max_duration_sec": max_sec,
            "status": "recording",
            "size_bytes": 0,
            "duration_sec": 0.0,
            "line_calls": [],
            "line_call_count": 0,
        }
        self._write_meta(meta_path, meta)

        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-y",
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_delay_max",
            "5",
            "-i",
            clean_url,
            "-t",
            str(max_sec),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-an",
            "-movflags",
            "+frag_keyframe+empty_moov+default_base_moof",
            str(mp4_path),
        ]
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        rec_entry: dict[str, Any] = {
            "recording_id": recording_id,
            "session_id": meta["session_id"],
            "safe_session_id": safe_sid,
            "filename": filename,
            "mp4_path": mp4_path,
            "meta_path": meta_path,
            "host_path": host_path,
            "started_mono": started_mono,
            "proc": proc,
            "meta": meta,
            "watch_task": None,
        }
        self._active[recording_id] = rec_entry
        rec_entry["watch_task"] = asyncio.create_task(self._watch_recording(recording_id))
        logger.info("Started stream archive %s -> %s (max %ds)", recording_id, mp4_path, max_sec)
        return {
            "ok": True,
            "recording_id": recording_id,
            "session_id": meta["session_id"],
            "filename": filename,
            "host_path": host_path,
            "status": "recording",
            "max_duration_sec": max_sec,
        }

    async def _watch_recording(self, recording_id: str) -> None:
        rec = self._active.get(recording_id)
        if not rec:
            return
        proc = rec["proc"]
        mp4_path: Path = rec["mp4_path"]
        meta_path: Path = rec["meta_path"]
        meta: dict[str, Any] = rec["meta"]
        started_mono: float = rec["started_mono"]
        try:
            _out, err = await proc.communicate()
            err_text = (err or b"").decode("utf-8", "ignore").strip()
            size_bytes = mp4_path.stat().st_size if mp4_path.exists() else 0
            dur_sec = round(max(0.0, time.monotonic() - started_mono), 1)
            latest_meta = self._read_meta(meta_path) or dict(meta)
            latest_meta["ended_at"] = datetime.now(timezone.utc).isoformat()
            latest_meta["duration_sec"] = dur_sec
            latest_meta["size_bytes"] = size_bytes
            latest_meta["status"] = "saved" if size_bytes > 0 else "error"
            if size_bytes == 0 and err_text:
                latest_meta["error"] = err_text[-400:]
            self._write_meta(meta_path, latest_meta)
            logger.info(
                "Finalized stream archive %s status=%s size=%d dur=%.1fs",
                recording_id,
                latest_meta["status"],
                size_bytes,
                dur_sec,
            )
        except Exception as exc:
            logger.warning("Archive watcher failed for %s: %s", recording_id, exc)
        finally:
            self._active.pop(recording_id, None)

    async def stop(
        self,
        *,
        recording_id: str = "",
        session_id: str = "",
        line_calls: Optional[list[dict[str, Any]]] = None,
        longest_rally_sec: Optional[float] = None,
        longest_rally_shots: Optional[int] = None,
        longest_rally_start_sec: Optional[float] = None,
        fastest_shot_mph: Optional[int] = None,
    ) -> dict[str, Any]:
        target_rid = (recording_id or "").strip()
        target_sid = (session_id or "").strip()
        rec = self._active.get(target_rid) if target_rid else None
        if rec is None and target_sid:
            safe_sid = _safe_slug(target_sid)
            for rid, candidate in list(self._active.items()):
                if candidate.get("session_id") == target_sid or candidate.get("safe_session_id") == safe_sid:
                    rec = candidate
                    target_rid = rid
                    break

        if rec is not None:
            proc = rec["proc"]
            watch_task = rec.get("watch_task")
            if proc.returncode is None:
                try:
                    proc.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    try:
                        proc.terminate()
                        await asyncio.wait_for(proc.wait(), timeout=3.0)
                    except (asyncio.TimeoutError, ProcessLookupError):
                        try:
                            proc.kill()
                        except ProcessLookupError:
                            pass
            if watch_task is not None:
                try:
                    await asyncio.wait_for(watch_task, timeout=6.0)
                except Exception:
                    pass
            meta_path: Path = rec["meta_path"]
            mp4_path: Path = rec["mp4_path"]
        else:
            existing = None
            if target_rid:
                p = self.recordings_dir / f"{_safe_slug(target_rid)}.meta.json"
                if p.exists():
                    existing = self._read_meta(p)
            elif target_sid:
                existing = self.find_for_session(target_sid)
            if not existing:
                return {"ok": False, "error": "Recording not found", "status": "not_found"}
            target_rid = str(existing.get("recording_id") or "")
            filename = str(existing.get("filename") or f"{target_rid}.mp4")
            mp4_path = self.recordings_dir / filename
            meta_path = self.recordings_dir / f"{Path(filename).stem}.meta.json"

        meta = self._read_meta(meta_path)
        if line_calls is not None:
            slim_calls = _summarize_line_calls_for_meta(line_calls)
            meta["line_calls"] = slim_calls
            meta["line_call_count"] = len(slim_calls)
        self._apply_superlatives_patch(
            meta,
            longest_rally_sec=longest_rally_sec,
            longest_rally_shots=longest_rally_shots,
            longest_rally_start_sec=longest_rally_start_sec,
            fastest_shot_mph=fastest_shot_mph,
        )
        sup = self._compute_superlatives(meta)
        meta.update(sup)
        size_bytes = mp4_path.stat().st_size if mp4_path.exists() else int(meta.get("size_bytes", 0) or 0)
        meta["size_bytes"] = size_bytes
        if not meta.get("ended_at"):
            meta["ended_at"] = datetime.now(timezone.utc).isoformat()
        if meta.get("status") == "recording":
            meta["status"] = "saved" if size_bytes > 0 else "error"
        self._write_meta(meta_path, meta)

        rec_id_out = str(meta.get("recording_id") or target_rid)
        if size_bytes > 0:
            self._schedule_post_save_pipeline(rec_id_out, include_proxy=True)

        filename = str(meta.get("filename") or mp4_path.name)
        return {
            "ok": True,
            "recording_id": rec_id_out,
            "session_id": str(meta.get("session_id") or target_sid),
            "filename": filename,
            "host_path": str(meta.get("host_path") or self._host_path(filename)),
            "size_bytes": size_bytes,
            "duration_sec": float(meta.get("duration_sec", 0.0) or 0.0),
            "status": str(meta.get("status") or ("saved" if size_bytes > 0 else "error")),
            "line_call_count": int(meta.get("line_call_count", 0) or 0),
            **sup,
        }

    async def stop_all(self) -> None:
        for t in list(self._bg_tasks):
            t.cancel()
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
        for rid in list(self._active.keys()):
            try:
                await self.stop(recording_id=rid)
            except Exception as exc:
                logger.warning("Failed stopping archive %s on shutdown: %s", rid, exc)

    def find_for_session(self, session_id: str) -> Optional[dict[str, Any]]:
        clean_sid = (session_id or "").strip()
        if not clean_sid:
            return None
        safe_sid = _safe_slug(clean_sid)
        for item in self.list_archives(limit=100):
            if item.get("session_id") == clean_sid or _safe_slug(str(item.get("session_id") or "")) == safe_sid:
                return item
        return None

    def _ensure_thumbnail_bytes(self, mp4_path: Path) -> Optional[bytes]:
        """Return a compact JPEG poster (<= 24 KB) cached alongside the MP4."""
        if not mp4_path.exists():
            return None
        thumb_path = mp4_path.with_suffix(".thumb.jpg")
        try:
            if thumb_path.exists() and 0 < thumb_path.stat().st_size <= 24_000:
                return thumb_path.read_bytes()
        except OSError:
            pass
        if not has_ffmpeg():
            return None
        try:
            if mp4_path.stat().st_size == 0:
                return None
        except OSError:
            return None

        for ss in ("2", "0"):
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-ss",
                        ss,
                        "-i",
                        str(mp4_path),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=320:-2",
                        "-q:v",
                        "6",
                        str(thumb_path),
                    ],
                    timeout=8,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if thumb_path.exists() and 0 < thumb_path.stat().st_size <= 24_000:
                    return thumb_path.read_bytes()
                if thumb_path.exists() and thumb_path.stat().st_size > 24_000:
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-ss",
                            ss,
                            "-i",
                            str(mp4_path),
                            "-frames:v",
                            "1",
                            "-vf",
                            "scale=240:-2",
                            "-q:v",
                            "9",
                            str(thumb_path),
                        ],
                        timeout=8,
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    if thumb_path.exists() and 0 < thumb_path.stat().st_size <= 24_000:
                        return thumb_path.read_bytes()
            except Exception:
                continue
        return None

    def list_archives(self, limit: int = 30) -> list[dict[str, Any]]:
        if not self.recordings_dir.exists():
            return []
        mp4_files = sorted(
            self.recordings_dir.glob("*.mp4"),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            reverse=True,
        )
        items: list[dict[str, Any]] = []
        thumb_count = 0
        for mp4_path in mp4_files[: max(1, min(200, int(limit)))]:
            if ".raw." in mp4_path.name or mp4_path.name.endswith(".proxy.mp4"):
                continue
            stem = mp4_path.stem
            meta_path = self.recordings_dir / f"{stem}.meta.json"
            meta = self._read_meta(meta_path)
            try:
                size_bytes = mp4_path.stat().st_size
            except OSError:
                size_bytes = int(meta.get("size_bytes", 0) or 0)
            rec_id = str(meta.get("recording_id") or stem)
            proxy_path = self.recordings_dir / f"{stem}.proxy.mp4"
            has_proxy = False
            proxy_size_bytes = 0
            try:
                if proxy_path.exists() and proxy_path.stat().st_size > 0:
                    has_proxy = True
                    proxy_size_bytes = int(proxy_path.stat().st_size)
            except OSError:
                pass
            sup = self._compute_superlatives(meta)
            is_active = rec_id in self._active or rec_id in self._upload_active
            entry: dict[str, Any] = {
                "recording_id": rec_id,
                "session_id": str(meta.get("session_id") or stem),
                "filename": mp4_path.name,
                "host_path": str(meta.get("host_path") or self._host_path(mp4_path.name)),
                "size_bytes": size_bytes,
                "duration_sec": float(meta.get("duration_sec", 0.0) or 0.0),
                "status": "recording" if is_active else str(meta.get("status") or ("saved" if size_bytes > 0 else "error")),
                "active": is_active,
                "source_kind": str(meta.get("source_kind") or "remote_stream"),
                "court_mode": str(meta.get("court_mode") or ""),
                "title": str(meta.get("title") or ""),
                "started_at": str(meta.get("started_at") or ""),
                "ended_at": str(meta.get("ended_at") or ""),
                "line_call_count": int(meta.get("line_call_count", len(meta.get("line_calls") or [])) or 0),
                "starred": bool(meta.get("starred", False)),
                "protected": rec_id in PROTECTED_RECORDING_IDS,
                "notes": str(meta.get("notes") or ""),
                "tags": list(meta.get("tags") or []) if isinstance(meta.get("tags"), list) else [],
                "analyzed": bool(meta.get("analyzed", False)),
                "overall_grade": str(meta.get("overall_grade") or ""),
                "highlight_count": int(meta.get("highlight_count", len(meta.get("highlights") or [])) or 0),
                "lowlight_count": int(meta.get("lowlight_count", len(meta.get("lowlights") or [])) or 0),
                "rally_annotations": list(meta.get("rally_annotations") or []) if isinstance(meta.get("rally_annotations"), list) else [],
                "rally_annotation_count": int(meta.get("rally_annotation_count", len(meta.get("rally_annotations") or [])) or 0),
                "has_proxy": has_proxy,
                "proxy_size_bytes": proxy_size_bytes,
                "proxy_status": "ready" if has_proxy else str(meta.get("proxy_status") or "none"),
                "harvested": bool(meta.get("harvested", False)) and (self.training_dir / rec_id / "manifest.json").exists(),
                "harvest_clip_count": int(meta.get("harvest_clip_count", 0) or 0),
                "harvest_frame_count": int(meta.get("harvest_frame_count", 0) or 0),
                "harvest_bytes": int(meta.get("harvest_bytes", 0) or 0),
                "harvested_at": str(meta.get("harvested_at") or ""),
                **sup,
            }
            if not is_active and thumb_count < 16:
                thumb_bytes = self._ensure_thumbnail_bytes(mp4_path)
                if thumb_bytes:
                    b64 = base64.b64encode(thumb_bytes).decode("ascii")
                    entry["thumbnail_data_url"] = f"data:image/jpeg;base64,{b64}"
                    thumb_count += 1
            items.append(entry)
        return items

    def _read_training_summary(self) -> dict[str, Any]:
        summary_path = self.training_dir / "summary.json"
        if summary_path.exists():
            try:
                data = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {
            "harvested_matches": 0,
            "total_rallies": 0,
            "verified_rallies": 0,
            "total_clips": 0,
            "total_frames": 0,
            "total_line_calls": 0,
            "training_bytes": _dir_size_bytes(self.training_dir),
            "longest_rally_sec": 0.0,
            "longest_rally_shots": 0,
            "fastest_shot_mph": 0,
            "updated_at": "",
        }

    def _rebuild_training_index(self) -> dict[str, Any]:
        self.training_dir.mkdir(parents=True, exist_ok=True)
        manifests: list[dict[str, Any]] = []
        for mf in sorted(self.training_dir.glob("*/manifest.json")):
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    manifests.append(data)
            except Exception:
                continue

        index_path = self.training_dir / "dataset_index.jsonl"
        tmp_idx = index_path.with_suffix(".jsonl.tmp")
        lines = [json.dumps(m, ensure_ascii=False) for m in manifests]
        tmp_idx.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        tmp_idx.replace(index_path)

        total_rallies = 0
        verified_rallies = 0
        total_clips = 0
        total_frames = 0
        total_calls = 0
        longest_rally_sec = 0.0
        longest_rally_shots = 0
        fastest_shot_mph = 0
        for m in manifests:
            rallies = m.get("rally_annotations") or []
            total_rallies += len(rallies)
            verified_rallies += sum(1 for r in rallies if isinstance(r, dict) and r.get("verified"))
            total_clips += len(m.get("clips") or [])
            total_frames += len(m.get("frames") or [])
            total_calls += len(m.get("line_calls") or [])
            sup = m.get("superlatives") or {}
            longest_rally_sec = max(longest_rally_sec, float(sup.get("longest_rally_sec", 0.0) or 0.0))
            longest_rally_shots = max(longest_rally_shots, int(sup.get("longest_rally_shots", 0) or 0))
            fastest_shot_mph = max(fastest_shot_mph, int(sup.get("fastest_shot_mph", 0) or 0))

        summary = {
            "harvested_matches": len(manifests),
            "total_rallies": total_rallies,
            "verified_rallies": verified_rallies,
            "total_clips": total_clips,
            "total_frames": total_frames,
            "total_line_calls": total_calls,
            "training_bytes": _dir_size_bytes(self.training_dir),
            "longest_rally_sec": round(longest_rally_sec, 1),
            "longest_rally_shots": longest_rally_shots,
            "fastest_shot_mph": fastest_shot_mph,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp_sum = (self.training_dir / "summary.json").with_suffix(".json.tmp")
        tmp_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp_sum.replace(self.training_dir / "summary.json")
        return summary

    def get_training_manifest(self) -> dict[str, Any]:
        summary = self._rebuild_training_index()
        items: list[dict[str, Any]] = []
        if self.training_dir.exists():
            for mf in sorted(self.training_dir.glob("*/manifest.json"), reverse=True):
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        items.append(
                            {
                                "recording_id": data.get("recording_id", ""),
                                "session_id": data.get("session_id", ""),
                                "title": data.get("title", ""),
                                "court_mode": data.get("court_mode", ""),
                                "source_kind": data.get("source_kind", ""),
                                "duration_sec": data.get("duration_sec", 0),
                                "harvested_at": data.get("harvested_at", ""),
                                "superlatives": data.get("superlatives", {}),
                                "rally_count": len(data.get("rally_annotations") or []),
                                "line_call_count": len(data.get("line_calls") or []),
                                "clip_count": len(data.get("clips") or []),
                                "frame_count": len(data.get("frames") or []),
                                "harvest_bytes": data.get("harvest_bytes", 0),
                            }
                        )
                except Exception:
                    continue
        return {
            "ok": True,
            "training_dir": str(self.training_dir),
            "summary": summary,
            "items": items[:100],
        }

    def storage_stats(self) -> dict[str, Any]:
        """Compute unified 200 GB capped storage stats across masters, proxies, and training data."""
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        policy = self.get_storage_policy()
        total_files = 0
        masters_bytes = 0
        proxies_bytes = 0
        other_bytes = 0
        for p in self.recordings_dir.iterdir():
            if not p.is_file() or p.name.startswith("."):
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if p.name.endswith(".proxy.mp4"):
                proxies_bytes += sz
            elif p.name.endswith(".mp4") and ".raw." not in p.name:
                masters_bytes += sz
                total_files += 1
            else:
                other_bytes += sz
        training_bytes = _dir_size_bytes(self.training_dir)
        total_bytes = masters_bytes + proxies_bytes + training_bytes + other_bytes
        cap_bytes = int(round(float(policy["max_storage_gb"]) * _GIB))
        training_cap_bytes = int(round(float(policy["max_training_gb"]) * _GIB))
        used_pct = round(min(100.0, (total_bytes / cap_bytes) * 100.0), 2) if cap_bytes > 0 else 0.0
        disk_free = 0
        disk_total = 0
        try:
            usage = shutil.disk_usage(self.recordings_dir)
            disk_free = int(usage.free)
            disk_total = int(usage.total)
        except OSError:
            pass
        return {
            "total_files": total_files,
            "total_bytes": total_bytes,
            "masters_bytes": masters_bytes,
            "proxies_bytes": proxies_bytes,
            "training_bytes": training_bytes,
            "other_bytes": other_bytes,
            "cap_bytes": cap_bytes,
            "training_cap_bytes": training_cap_bytes,
            "hard_max_cap_gb": HARD_MAX_STORAGE_CAP_GB,
            "used_pct": used_pct,
            "remaining_bytes": max(0, cap_bytes - total_bytes),
            "disk_free_bytes": disk_free,
            "disk_total_bytes": disk_total,
            "active_count": self.active_count,
            "policy": policy,
            "training_summary": self._read_training_summary(),
        }

    def enforce_storage_cap(self) -> dict[str, Any]:
        """Enforce the unified <=200 GB storage cap with least-destructive LRU eviction."""
        self._cleanup_expired_replays()
        policy = self.get_storage_policy()
        cap_bytes = int(round(float(policy["max_storage_gb"]) * _GIB))
        training_cap_bytes = int(round(float(policy["max_training_gb"]) * _GIB))
        protect_starred = bool(policy.get("protect_starred", True))
        stats = self.storage_stats()
        evicted: list[dict[str, Any]] = []
        freed_bytes = 0

        # Priority 1: trim oldest harvested training folders if over training cap OR total cap
        if self.training_dir.exists() and (
            stats["training_bytes"] > training_cap_bytes or stats["total_bytes"] > cap_bytes
        ):
            folders = [
                d
                for d in self.training_dir.iterdir()
                if d.is_dir() and d.name not in self._pipeline_active
            ]
            folders.sort(key=lambda d: d.stat().st_mtime if d.exists() else 0.0)
            for folder in folders:
                if stats["training_bytes"] <= training_cap_bytes and stats["total_bytes"] <= cap_bytes:
                    break
                sz = _dir_size_bytes(folder)
                try:
                    shutil.rmtree(folder, ignore_errors=True)
                    freed_bytes += sz
                    stats["training_bytes"] = max(0, stats["training_bytes"] - sz)
                    stats["total_bytes"] = max(0, stats["total_bytes"] - sz)
                    meta_p = self.recordings_dir / f"{folder.name}.meta.json"
                    if meta_p.exists():
                        meta = self._read_meta(meta_p)
                        meta["harvested"] = False
                        meta["harvest_bytes"] = 0
                        meta["harvest_clip_count"] = 0
                        meta["harvest_frame_count"] = 0
                        self._write_meta(meta_p, meta)
                    evicted.append({"kind": "training_harvest", "recording_id": folder.name, "freed_bytes": sz})
                except OSError:
                    continue
            self._rebuild_training_index()

        # Priority 2: remove oldest non-starred lower-quality proxies if still over total cap
        if stats["total_bytes"] > cap_bytes:
            proxies = sorted(
                self.recordings_dir.glob("*.proxy.mp4"),
                key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            )
            for pp in proxies:
                if stats["total_bytes"] <= cap_bytes:
                    break
                rid = pp.name[: -len(".proxy.mp4")]
                if rid in self._active or rid in self._upload_active or rid in self._pipeline_active:
                    continue
                meta_p = self.recordings_dir / f"{rid}.meta.json"
                meta = self._read_meta(meta_p)
                if protect_starred and bool(meta.get("starred", False)):
                    continue
                try:
                    sz = pp.stat().st_size
                    pp.unlink()
                    freed_bytes += sz
                    stats["total_bytes"] = max(0, stats["total_bytes"] - sz)
                    if meta_p.exists():
                        meta["proxy_status"] = "evicted"
                        meta["proxy_size_bytes"] = 0
                        self._write_meta(meta_p, meta)
                    evicted.append({"kind": "proxy", "recording_id": rid, "freed_bytes": sz})
                except OSError:
                    continue

        # Priority 3: evict oldest non-active, non-starred, non-protected master recordings
        if stats["total_bytes"] > cap_bytes:
            masters = [
                p
                for p in self.recordings_dir.glob("*.mp4")
                if ".raw." not in p.name and not p.name.endswith(".proxy.mp4")
            ]
            masters.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0)
            for mp in masters:
                if stats["total_bytes"] <= cap_bytes:
                    break
                rid = mp.stem
                if (
                    rid in PROTECTED_RECORDING_IDS
                    or rid in self._active
                    or rid in self._upload_active
                    or rid in self._pipeline_active
                ):
                    continue
                meta_p = self.recordings_dir / f"{rid}.meta.json"
                meta = self._read_meta(meta_p)
                if protect_starred and bool(meta.get("starred", False)):
                    continue
                sz = 0
                for target in (mp, mp.with_suffix(".thumb.jpg"), self.recordings_dir / f"{rid}.proxy.mp4", meta_p):
                    try:
                        if target.exists():
                            sz += target.stat().st_size
                            target.unlink()
                    except OSError:
                        continue
                tr_dir = self.training_dir / rid
                if tr_dir.exists():
                    sz += _dir_size_bytes(tr_dir)
                    shutil.rmtree(tr_dir, ignore_errors=True)
                freed_bytes += sz
                stats["total_bytes"] = max(0, stats["total_bytes"] - sz)
                evicted.append({"kind": "master", "recording_id": rid, "freed_bytes": sz})

        final_stats = self.storage_stats()
        return {
            "ok": True,
            "evicted_items": evicted,
            "freed_bytes": freed_bytes,
            "storage": final_stats,
        }

    async def transcode_proxy(
        self, *, recording_id: str = "", session_id: str = "", force: bool = False
    ) -> dict[str, Any]:
        """Generate a lightweight 720p CRF 25 faststart proxy MP4 for replay & ML models while keeping HQ master."""
        rid, mp4_p, meta_p, meta = self._resolve_meta_and_mp4(recording_id, session_id)
        if not rid or mp4_p is None or not mp4_p.exists() or mp4_p.stat().st_size == 0:
            return {"ok": False, "error": "Master MP4 not found"}
        if not has_ffmpeg():
            return {"ok": False, "error": "ffmpeg is unavailable"}
        proxy_path = self.recordings_dir / f"{rid}.proxy.mp4"
        if proxy_path.exists() and proxy_path.stat().st_size > 0 and not force:
            return {
                "ok": True,
                "recording_id": rid,
                "proxy_filename": proxy_path.name,
                "proxy_size_bytes": proxy_path.stat().st_size,
                "status": "ready",
                "skipped": True,
            }
        tmp_path = self.recordings_dir / f"{rid}.proxy.mp4.tmp"
        rc, err = await _run_ffmpeg(
            [
                "-y",
                "-i",
                str(mp4_p),
                "-vf",
                "scale='min(1280,iw)':-2",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "25",
                "-maxrate",
                "1800k",
                "-bufsize",
                "3600k",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(tmp_path),
            ],
            timeout_sec=240.0,
        )
        if rc != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            if meta_p is not None:
                meta["proxy_status"] = "error"
                self._write_meta(meta_p, meta)
            return {
                "ok": False,
                "recording_id": rid,
                "error": (err or b"").decode("utf-8", "ignore")[-200:] or "Proxy transcode failed",
            }
        tmp_path.replace(proxy_path)
        psz = int(proxy_path.stat().st_size)
        if meta_p is not None:
            meta["proxy_filename"] = proxy_path.name
            meta["proxy_size_bytes"] = psz
            meta["proxy_status"] = "ready"
            meta["proxy_created_at"] = datetime.now(timezone.utc).isoformat()
            self._write_meta(meta_p, meta)
        self.enforce_storage_cap()
        return {
            "ok": True,
            "recording_id": rid,
            "proxy_filename": proxy_path.name,
            "proxy_size_bytes": psz,
            "status": "ready",
            "storage": self.storage_stats(),
        }

    async def transcode_missing_proxies(self) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        created = 0
        for item in self.list_archives(limit=100):
            if item.get("active") or item.get("has_proxy"):
                continue
            r = await self.transcode_proxy(recording_id=str(item["recording_id"]))
            results.append({"recording_id": item["recording_id"], "ok": bool(r.get("ok"))})
            if r.get("ok") and not r.get("skipped"):
                created += 1
        return {
            "ok": True,
            "created": created,
            "processed": len(results),
            "results": results,
            "storage": self.storage_stats(),
        }

    async def harvest_training_data(
        self, *, recording_id: str = "", session_id: str = ""
    ) -> dict[str, Any]:
        """Extract reusable training manifest, compact rally clips, and bounce keyframes for a match."""
        rid, mp4_p, meta_p, meta = self._resolve_meta_and_mp4(recording_id, session_id)
        if not rid or meta_p is None:
            return {"ok": False, "error": "Recording not found"}

        out_dir = self.training_dir / rid
        clips_dir = out_dir / "clips"
        frames_dir = out_dir / "frames"
        clips_dir.mkdir(parents=True, exist_ok=True)
        frames_dir.mkdir(parents=True, exist_ok=True)

        sup = self._compute_superlatives(meta)
        meta.update(sup)
        rallies = list(meta.get("rally_annotations") or []) if isinstance(meta.get("rally_annotations"), list) else []
        line_calls = list(meta.get("line_calls") or []) if isinstance(meta.get("line_calls"), list) else []
        highlights = list(meta.get("highlights") or []) if isinstance(meta.get("highlights"), list) else []
        src_video = self._source_video_for_processing(rid, mp4_p) if mp4_p is not None else None

        clip_records: list[dict[str, Any]] = []
        frame_records: list[dict[str, Any]] = []

        if src_video is not None and src_video.exists() and src_video.stat().st_size > 0 and has_ffmpeg():
            # Build clip windows from annotated rallies first, else line calls / highlights
            windows: list[tuple[float, float, str]] = []
            for r in rallies[:16]:
                if isinstance(r, dict):
                    s0 = max(0.0, float(r.get("start_sec", 0.0) or 0.0))
                    s1 = float(r.get("end_sec", 0.0) or 0.0)
                    if s1 > s0 + 0.5:
                        windows.append((s0, min(s1, s0 + 30.0), str(r.get("outcome") or "rally")))
            if not windows:
                seen_ts: list[float] = []
                for item in (line_calls + highlights)[:40]:
                    if not isinstance(item, dict):
                        continue
                    t = item.get("timestamp_sec")
                    if not isinstance(t, (int, float)) or t < 0:
                        continue
                    tv = float(t)
                    if any(abs(tv - prev) < 4.0 for prev in seen_ts):
                        continue
                    seen_ts.append(tv)
                    lbl = str(item.get("call_label") or item.get("verdict") or item.get("shot_type") or "event").lower()
                    windows.append((max(0.0, tv - 3.5), tv + 3.5, lbl))
                    if len(windows) >= 12:
                        break

            for idx, (s0, s1, lbl) in enumerate(windows[:16]):
                cname = f"clip_{idx:02d}_{_safe_slug(lbl)[:16]}.mp4"
                cpath = clips_dir / cname
                dur = max(0.8, s1 - s0)
                rc, _err = await _run_ffmpeg(
                    [
                        "-y",
                        "-ss",
                        f"{s0:.2f}",
                        "-i",
                        str(src_video),
                        "-t",
                        f"{dur:.2f}",
                        "-vf",
                        "scale='min(1280,iw)':-2",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "24",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        "-an",
                        str(cpath),
                    ],
                    timeout_sec=45.0,
                )
                if rc == 0 and cpath.exists() and cpath.stat().st_size > 500:
                    clip_records.append(
                        {
                            "file": f"clips/{cname}",
                            "start_sec": round(s0, 1),
                            "end_sec": round(s1, 1),
                            "label": lbl,
                            "size_bytes": int(cpath.stat().st_size),
                        }
                    )

            # Extract up to 24 keyframes from line calls and rally bounce timestamps
            frame_pts: list[tuple[float, str]] = []
            for c in line_calls[:24]:
                if isinstance(c, dict) and isinstance(c.get("timestamp_sec"), (int, float)):
                    tv = max(0.0, float(c["timestamp_sec"]))
                    if all(abs(tv - p[0]) >= 0.4 for p in frame_pts):
                        lbl = str(c.get("call_label") or c.get("verdict") or "call").upper()
                        frame_pts.append((tv, lbl))
            for r in rallies[:24]:
                if isinstance(r, dict):
                    for b in (r.get("bounces") or [])[:4]:
                        if isinstance(b, dict) and isinstance(b.get("ts_sec"), (int, float)):
                            tv = max(0.0, float(b["ts_sec"]))
                            if all(abs(tv - p[0]) >= 0.4 for p in frame_pts):
                                frame_pts.append((tv, str(b.get("call") or "IN").upper()))
                        if len(frame_pts) >= 24:
                            break
                if len(frame_pts) >= 24:
                    break

            for idx, (tv, lbl) in enumerate(sorted(frame_pts)[:24]):
                fname = f"frame_{idx:02d}_{_safe_slug(lbl)[:10]}.jpg"
                fpath = frames_dir / fname
                rc, _err = await _run_ffmpeg(
                    [
                        "-y",
                        "-ss",
                        f"{tv:.2f}",
                        "-i",
                        str(src_video),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale='min(860,iw)':-2",
                        "-q:v",
                        "4",
                        str(fpath),
                    ],
                    timeout_sec=15.0,
                )
                if rc == 0 and fpath.exists() and fpath.stat().st_size > 200:
                    frame_records.append(
                        {
                            "file": f"frames/{fname}",
                            "timestamp_sec": round(tv, 1),
                            "label": lbl,
                            "size_bytes": int(fpath.stat().st_size),
                        }
                    )

        harvested_at = datetime.now(timezone.utc).isoformat()
        manifest = {
            "recording_id": rid,
            "session_id": str(meta.get("session_id") or rid),
            "title": str(meta.get("title") or ""),
            "court_mode": str(meta.get("court_mode") or "doubles"),
            "source_kind": str(meta.get("source_kind") or "remote_stream"),
            "duration_sec": float(meta.get("duration_sec", 0.0) or 0.0),
            "master_path": str(meta.get("host_path") or (self._host_path(mp4_p.name) if mp4_p else "")),
            "proxy_path": (
                self._host_path(f"{rid}.proxy.mp4")
                if (self.recordings_dir / f"{rid}.proxy.mp4").exists()
                else ""
            ),
            "superlatives": sup,
            "rally_annotations": rallies,
            "line_calls": line_calls,
            "clips": clip_records,
            "frames": frame_records,
            "harvested_at": harvested_at,
        }
        manifest_path = out_dir / "manifest.json"
        tmp_mf = manifest_path.with_suffix(".json.tmp")
        tmp_mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_mf.replace(manifest_path)

        harvest_bytes = _dir_size_bytes(out_dir)
        manifest["harvest_bytes"] = harvest_bytes
        tmp_mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_mf.replace(manifest_path)

        meta["harvested"] = True
        meta["harvest_clip_count"] = len(clip_records)
        meta["harvest_frame_count"] = len(frame_records)
        meta["harvest_bytes"] = harvest_bytes
        meta["harvested_at"] = harvested_at
        self._write_meta(meta_p, meta)

        summary = self._rebuild_training_index()
        self.enforce_storage_cap()
        return {
            "ok": True,
            "recording_id": rid,
            "clip_count": len(clip_records),
            "frame_count": len(frame_records),
            "harvest_bytes": harvest_bytes,
            "superlatives": sup,
            "summary": summary,
            "storage": self.storage_stats(),
        }

    async def harvest_all_training_data(self) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for item in self.list_archives(limit=100):
            if item.get("active"):
                continue
            r = await self.harvest_training_data(recording_id=str(item["recording_id"]))
            results.append(
                {
                    "recording_id": item["recording_id"],
                    "ok": bool(r.get("ok")),
                    "clip_count": int(r.get("clip_count", 0) or 0),
                    "frame_count": int(r.get("frame_count", 0) or 0),
                }
            )
        summary = self._rebuild_training_index()
        return {
            "ok": True,
            "processed": len(results),
            "results": results,
            "summary": summary,
            "storage": self.storage_stats(),
        }

    def _resolve_meta_and_mp4(
        self, recording_id: str = "", session_id: str = ""
    ) -> tuple[str, Optional[Path], Optional[Path], dict[str, Any]]:
        rid = _safe_slug(recording_id) if (recording_id or "").strip() else ""
        if rid:
            mp4_p = self.recordings_dir / f"{rid}.mp4"
            meta_p = self.recordings_dir / f"{rid}.meta.json"
            if mp4_p.exists() or meta_p.exists():
                return rid, mp4_p, meta_p, self._read_meta(meta_p)
        clean_sid = (session_id or "").strip()
        if clean_sid:
            found = self.find_for_session(clean_sid)
            if found:
                frid = str(found.get("recording_id") or "")
                fname = str(found.get("filename") or f"{frid}.mp4")
                mp4_p = self.recordings_dir / fname
                meta_p = self.recordings_dir / f"{mp4_p.stem}.meta.json"
                return frid, mp4_p, meta_p, self._read_meta(meta_p)
        return "", None, None, {}

    @staticmethod
    def _strip_moment_list(items: Optional[list[dict[str, Any]]]) -> list[dict[str, Any]]:
        if not isinstance(items, list):
            return []
        keep = ("timestamp_sec", "frame_index", "shot_type", "speed_mph", "title", "note", "fix")
        out: list[dict[str, Any]] = []
        for it in items[:100]:
            if not isinstance(it, dict):
                continue
            slim = {k: it[k] for k in keep if k in it and it[k] is not None}
            if slim:
                out.append(slim)
        return out

    @staticmethod
    def _strip_rally_annotations(items: Optional[list[dict[str, Any]]]) -> list[dict[str, Any]]:
        if not isinstance(items, list):
            return []
        valid_outcomes = {
            "serve_fault_net",
            "serve_fault_long",
            "serve_fault_wide",
            "serve_fault_wrong_box",
            "double_fault",
            "let",
            "rally_net",
            "rally_out_long",
            "rally_out_wide",
            "double_bounce",
            "winner",
            "other",
        }
        out: list[dict[str, Any]] = []
        for it in items[:200]:
            if not isinstance(it, dict):
                continue
            try:
                start_sec = round(max(0.0, float(it.get("start_sec", 0.0))), 1)
                end_sec = round(max(0.0, float(it.get("end_sec", 0.0))), 1)
            except (TypeError, ValueError):
                continue
            if end_sec <= start_sec:
                continue
            outcome = str(it.get("outcome") or "other").strip().lower()
            if outcome not in valid_outcomes:
                outcome = "other"
            by_side = str(it.get("by_side") or "unknown").strip().lower()
            if by_side not in ("near", "far", "unknown"):
                by_side = "unknown"
            winner_raw = it.get("winner_side")
            winner_side = str(winner_raw).strip().lower() if winner_raw in ("near", "far") else None
            server_side = str(it.get("server_side") or "unknown").strip().lower()
            if server_side not in ("near", "far", "unknown"):
                server_side = "unknown"
            serve_box = str(it.get("serve_box") or "unknown").strip().lower()
            if serve_box not in ("deuce", "ad", "unknown"):
                serve_box = "unknown"
            court_mode = "singles" if str(it.get("court_mode") or "doubles").strip().lower() == "singles" else "doubles"
            serve_number = 2 if it.get("serve_number") == 2 else 1
            bounces_out: list[dict[str, Any]] = []
            raw_bounces = it.get("bounces")
            if isinstance(raw_bounces, list):
                for b in raw_bounces[:30]:
                    if not isinstance(b, dict):
                        continue
                    try:
                        ts = round(max(0.0, float(b.get("ts_sec", 0.0))), 1)
                    except (TypeError, ValueError):
                        continue
                    b_side = str(b.get("side") or "near").strip().lower()
                    if b_side not in ("near", "far", "net"):
                        b_side = "near"
                    b_call = str(b.get("call") or "IN").strip().upper()
                    if b_call not in ("IN", "OUT", "FAULT", "NET"):
                        b_call = "IN"
                    bounces_out.append({"ts_sec": ts, "side": b_side, "call": b_call})
            clean_id = str(it.get("id") or "").strip()[:80]
            if not clean_id:
                clean_id = f"r_{len(out) + 1}_{int(start_sec * 10)}"
            entry: dict[str, Any] = {
                "id": clean_id,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "court_mode": court_mode,
                "server_side": server_side,
                "serve_number": serve_number,
                "serve_box": serve_box,
                "outcome": outcome,
                "by_side": by_side,
                "winner_side": winner_side,
                "bounces": bounces_out,
                "notes": str(it.get("notes") or "").strip()[:300],
                "created_at": str(it.get("created_at") or "").strip()[:64],
            }
            if it.get("video_file"):
                entry["video_file"] = str(it.get("video_file"))[:160]
            if it.get("source") in ("human", "auto_draft"):
                entry["source"] = str(it.get("source"))
            if isinstance(it.get("verified"), bool):
                entry["verified"] = it["verified"]
            out.append(entry)
        return out

    def update_archive(
        self,
        *,
        recording_id: str = "",
        session_id: str = "",
        title: Optional[str] = None,
        starred: Optional[bool] = None,
        notes: Optional[str] = None,
        tags: Optional[list[str]] = None,
        court_mode: Optional[str] = None,
        highlights: Optional[list[dict[str, Any]]] = None,
        lowlights: Optional[list[dict[str, Any]]] = None,
        rally_annotations: Optional[list[dict[str, Any]]] = None,
        analyzed: Optional[bool] = None,
        overall_grade: Optional[str] = None,
        longest_rally_sec: Optional[float] = None,
        longest_rally_shots: Optional[int] = None,
        longest_rally_start_sec: Optional[float] = None,
        fastest_shot_mph: Optional[int] = None,
    ) -> dict[str, Any]:
        """Update archive metadata sidecar (rename, star, notes, tags, highlights, superlatives, analysis state)."""
        rid, mp4_p, meta_p, meta = self._resolve_meta_and_mp4(recording_id, session_id)
        if not rid or meta_p is None:
            return {"ok": False, "error": "Recording not found"}

        if title is not None:
            meta["title"] = str(title).strip()[:120]
        if starred is not None:
            meta["starred"] = bool(starred)
        if notes is not None:
            meta["notes"] = str(notes).strip()[:1000]
        if tags is not None and isinstance(tags, list):
            meta["tags"] = [str(t).strip()[:32] for t in tags[:12] if str(t).strip()]
        if court_mode is not None:
            meta["court_mode"] = "singles" if str(court_mode).strip().lower() == "singles" else "doubles"
        if highlights is not None:
            slim_hi = self._strip_moment_list(highlights)
            meta["highlights"] = slim_hi
            meta["highlight_count"] = len(slim_hi)
        if lowlights is not None:
            slim_lo = self._strip_moment_list(lowlights)
            meta["lowlights"] = slim_lo
            meta["lowlight_count"] = len(slim_lo)
        if rally_annotations is not None:
            slim_ra = self._strip_rally_annotations(rally_annotations)
            meta["rally_annotations"] = slim_ra
            meta["rally_annotation_count"] = len(slim_ra)
        if analyzed is not None:
            meta["analyzed"] = bool(analyzed)
        if overall_grade is not None:
            meta["overall_grade"] = str(overall_grade).strip()[:8]
        self._apply_superlatives_patch(
            meta,
            longest_rally_sec=longest_rally_sec,
            longest_rally_shots=longest_rally_shots,
            longest_rally_start_sec=longest_rally_start_sec,
            fastest_shot_mph=fastest_shot_mph,
        )
        meta.update(self._compute_superlatives(meta))

        meta.setdefault("recording_id", rid)
        if mp4_p is not None:
            meta.setdefault("filename", mp4_path.name if (mp4_path := mp4_p) else "")
            meta.setdefault("host_path", self._host_path(mp4_p.name))
        self._write_meta(meta_p, meta)

        if rally_annotations is not None:
            self._schedule_post_save_pipeline(rid, include_proxy=False)

        updated = next((a for a in self.list_archives(limit=100) if a["recording_id"] == rid), None)
        return {"ok": True, "recording_id": rid, "archive": updated or meta}

    async def delete_archive(
        self,
        *,
        recording_id: str = "",
        session_id: str = "",
    ) -> dict[str, Any]:
        """Stop (if live) and permanently delete a recording MP4, sidecar, raw chunks, and temp replays."""
        rid, mp4_p, meta_p, meta = self._resolve_meta_and_mp4(recording_id, session_id)
        if not rid:
            clean_rid = _safe_slug(recording_id) if (recording_id or "").strip() else ""
            if clean_rid and clean_rid in self._active:
                rid = clean_rid
                mp4_p = self.recordings_dir / f"{rid}.mp4"
                meta_p = self.recordings_dir / f"{rid}.meta.json"
            else:
                return {"ok": False, "error": "Recording not found"}

        if rid in self._active:
            await self.stop(recording_id=rid)
        self._upload_active.discard(rid)

        freed_bytes = 0
        sid = str(meta.get("session_id") or session_id or rid)
        targets: list[Path] = []
        if mp4_p is not None:
            targets.append(mp4_p)
            targets.append(mp4_p.with_suffix(".thumb.jpg"))
            targets.append(self.recordings_dir / f"{rid}.proxy.mp4")
        if meta_p is not None:
            targets.append(meta_p)
        if self.recordings_dir.exists():
            targets.extend(self.recordings_dir.glob(f"{rid}.raw.*"))
        for p in targets:
            try:
                if p.exists():
                    freed_bytes += p.stat().st_size
                    p.unlink()
            except OSError as exc:
                logger.warning("Failed deleting %s: %s", p, exc)

        tr_dir = self.training_dir / rid
        if tr_dir.exists():
            try:
                freed_bytes += _dir_size_bytes(tr_dir)
                shutil.rmtree(tr_dir, ignore_errors=True)
                self._rebuild_training_index()
            except OSError:
                pass

        # Clean up any prepared replay temp files referencing this recording
        for tid, entry in list(self._replays.items()):
            if entry.get("recording_id") == rid:
                tp = entry.get("path")
                if isinstance(tp, Path):
                    try:
                        if tp.exists():
                            tp.unlink()
                    except OSError:
                        pass
                self._replays.pop(tid, None)

        logger.info("Deleted archive %s (freed %d bytes)", rid, freed_bytes)
        return {"ok": True, "recording_id": rid, "session_id": sid, "freed_bytes": freed_bytes}

    async def extract_keyframes_for_analysis(
        self,
        *,
        recording_id: str = "",
        session_id: str = "",
        max_frames: int = 12,
    ) -> tuple[list[tuple[bytes, float, str]], float, dict[str, Any]]:
        """Extract chronological keyframes from an archived MP4 for on-demand Spark match analysis."""
        rid, mp4_p, _meta_p, meta = self._resolve_meta_and_mp4(recording_id, session_id)
        if not rid or mp4_p is None or not mp4_p.exists() or mp4_p.stat().st_size == 0:
            raise ValueError("Saved MP4 archive not found on Spark")
        if not has_ffmpeg():
            raise RuntimeError("ffmpeg is not installed in linejudge-worker container")
        mp4_p = self._source_video_for_processing(rid, mp4_p)

        dur = float(meta.get("duration_sec", 0.0) or 0.0)
        if shutil.which("ffprobe"):
            try:
                proc = await asyncio.create_subprocess_exec(
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(mp4_p),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, _err = await asyncio.wait_for(proc.communicate(), timeout=10.0)
                if proc.returncode == 0:
                    probed = float((out or b"").decode("utf-8", "ignore").strip() or 0.0)
                    if probed > 0.5:
                        dur = probed
            except Exception:
                pass
        if dur <= 0.5:
            dur = 60.0

        count = max(4, min(12, int(max_frames)))
        # Prioritize up to 4 timestamps where live line calls fired, then spread evenly across match
        picked: list[tuple[float, str]] = []
        for c in (meta.get("line_calls") or [])[:200]:
            if isinstance(c, dict):
                t = c.get("timestamp_sec")
                if isinstance(t, (int, float)) and 0.0 <= float(t) <= dur:
                    tv = round(float(t), 1)
                    if all(abs(tv - p[0]) >= 2.0 for p in picked):
                        lbl = str(c.get("call_label") or c.get("verdict") or "CALL").upper()
                        picked.append((tv, f"line_call:{lbl}"))
            if len(picked) >= 4:
                break

        slots = max(0, count - len(picked))
        if slots > 0:
            lo = min(dur * 0.05, max(0.0, dur - 0.5))
            hi = max(lo + 0.2, dur * 0.95)
            for i in range(slots):
                frac = i / max(1, slots - 1) if slots > 1 else 0.5
                tv = round(lo + frac * (hi - lo), 1)
                if all(abs(tv - p[0]) >= 0.8 for p in picked):
                    picked.append((tv, f"t={tv:.1f}s"))
        picked.sort(key=lambda x: x[0])

        frames: list[tuple[bytes, float, str]] = []
        with tempfile.TemporaryDirectory(prefix="lj_ana_") as td:
            td_path = Path(td)
            for idx, (tv, tag) in enumerate(picked[:count]):
                jpg = td_path / f"kf_{idx:02d}.jpg"
                rc, _err = await _run_ffmpeg(
                    [
                        "-y",
                        "-ss",
                        f"{tv:.2f}",
                        "-i",
                        str(mp4_p),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale='min(860,iw)':-2",
                        "-q:v",
                        "4",
                        str(jpg),
                    ],
                    timeout_sec=20.0,
                )
                if rc == 0 and jpg.exists() and jpg.stat().st_size > 200:
                    frames.append((jpg.read_bytes(), tv, tag))

        meta.setdefault("recording_id", rid)
        meta.setdefault("filename", mp4_p.name)
        meta.setdefault("host_path", self._host_path(mp4_p.name))
        return frames, round(dur, 1), meta

    def append_upload_chunk(
        self,
        *,
        recording_id: str,
        session_id: str,
        chunk_index: int,
        data_b64: str,
        mime_type: str = "video/mp4",
        court_mode: str = "doubles",
        title: str = "",
    ) -> dict[str, Any]:
        """Append one base64 video chunk from live camera MediaRecorder (idempotent by chunk_index)."""
        rid = _safe_slug(recording_id or session_id)
        safe_sid = _safe_slug(session_id)
        if not data_b64 or not str(data_b64).strip():
            raise ValueError("data_b64 is required")
        try:
            raw_bytes = base64.b64decode(str(data_b64).strip(), validate=False)
        except Exception as exc:
            raise ValueError(f"Invalid base64 chunk: {exc}") from exc
        if not raw_bytes or len(raw_bytes) > 750_000:
            raise ValueError(f"Chunk byte size out of range: {len(raw_bytes)}")

        raw_ext = "webm" if "webm" in str(mime_type or "").lower() else "mp4"
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        raw_path = self.recordings_dir / f"{rid}.raw.{raw_ext}"
        mp4_path = self.recordings_dir / f"{rid}.mp4"
        meta_path = self.recordings_dir / f"{rid}.meta.json"
        host_path = self._host_path(mp4_path.name)

        meta = self._read_meta(meta_path)
        expected_idx = int(meta.get("next_chunk_index", 0) or 0)
        if int(chunk_index) < expected_idx:
            return {
                "ok": True,
                "duplicate": True,
                "recording_id": rid,
                "session_id": str(meta.get("session_id") or session_id or safe_sid),
                "chunk_index": int(chunk_index),
                "size_bytes": raw_path.stat().st_size if raw_path.exists() else int(meta.get("size_bytes", 0) or 0),
                "filename": mp4_path.name,
                "host_path": host_path,
                "status": str(meta.get("status") or "recording"),
            }

        with raw_path.open("ab") as fh:
            fh.write(raw_bytes)
        size_bytes = raw_path.stat().st_size
        self._upload_active.add(rid)

        meta.update(
            {
                "recording_id": rid,
                "session_id": str(session_id or meta.get("session_id") or safe_sid),
                "filename": mp4_path.name,
                "raw_filename": raw_path.name,
                "host_path": host_path,
                "source_kind": "live_camera",
                "court_mode": "singles" if str(court_mode or meta.get("court_mode") or "").strip().lower() == "singles" else "doubles",
                "title": str(title or meta.get("title") or "Live Camera Match").strip()[:120],
                "started_at": str(meta.get("started_at") or datetime.now(timezone.utc).isoformat()),
                "status": "recording",
                "next_chunk_index": int(chunk_index) + 1,
                "size_bytes": size_bytes,
            }
        )
        self._write_meta(meta_path, meta)
        return {
            "ok": True,
            "recording_id": rid,
            "session_id": meta["session_id"],
            "chunk_index": int(chunk_index),
            "size_bytes": size_bytes,
            "filename": mp4_path.name,
            "host_path": host_path,
            "status": "recording",
        }

    async def finalize_upload(
        self,
        *,
        recording_id: str = "",
        session_id: str = "",
        line_calls: Optional[list[dict[str, Any]]] = None,
        longest_rally_sec: Optional[float] = None,
        longest_rally_shots: Optional[int] = None,
        longest_rally_start_sec: Optional[float] = None,
        fastest_shot_mph: Optional[int] = None,
    ) -> dict[str, Any]:
        """Finalize a chunked live camera upload into a playable faststart MP4 + training sidecar."""
        rid = _safe_slug(recording_id) if (recording_id or "").strip() else ""
        meta_path: Optional[Path] = None
        meta: dict[str, Any] = {}
        if rid:
            cand = self.recordings_dir / f"{rid}.meta.json"
            if cand.exists():
                meta_path = cand
                meta = self._read_meta(cand)
        if meta_path is None and (session_id or "").strip() and self.recordings_dir.exists():
            safe_sid = _safe_slug(session_id)
            for cand in sorted(self.recordings_dir.glob("*.meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                data = self._read_meta(cand)
                dsid = str(data.get("session_id") or "")
                if dsid == session_id or _safe_slug(dsid) == safe_sid:
                    meta_path = cand
                    meta = data
                    rid = str(data.get("recording_id") or cand.name.replace(".meta.json", ""))
                    break
        if meta_path is None or not rid:
            return {"ok": False, "error": "Upload recording not found", "status": "not_found"}

        mp4_path = self.recordings_dir / f"{rid}.mp4"
        raw_filename = str(meta.get("raw_filename") or "")
        raw_path = self.recordings_dir / raw_filename if raw_filename else None

        if raw_path is not None and raw_path.exists() and raw_path.stat().st_size > 0:
            if raw_path.suffix.lower() == ".mp4":
                remux_ok = False
                if has_ffmpeg():
                    rc, _err = await _run_ffmpeg(
                        ["-y", "-i", str(raw_path), "-c", "copy", "-movflags", "+faststart", str(mp4_path)],
                        timeout_sec=60.0,
                    )
                    remux_ok = rc == 0 and mp4_path.exists() and mp4_path.stat().st_size > 0
                if not remux_ok:
                    shutil.copy2(raw_path, mp4_path)
            else:
                if has_ffmpeg():
                    # Keep HQ archival master (CRF 18 + audio); lower-quality proxy is built separately for replay/models.
                    rc, err = await _run_ffmpeg(
                        [
                            "-y",
                            "-i",
                            str(raw_path),
                            "-c:v",
                            "libx264",
                            "-preset",
                            "veryfast",
                            "-crf",
                            "18",
                            "-pix_fmt",
                            "yuv420p",
                            "-c:a",
                            "aac",
                            "-b:a",
                            "128k",
                            "-movflags",
                            "+faststart",
                            str(mp4_path),
                        ],
                        timeout_sec=180.0,
                    )
                    if rc != 0 or not mp4_path.exists() or mp4_path.stat().st_size == 0:
                        rc, err = await _run_ffmpeg(
                            [
                                "-y",
                                "-i",
                                str(raw_path),
                                "-c:v",
                                "libx264",
                                "-preset",
                                "veryfast",
                                "-crf",
                                "18",
                                "-pix_fmt",
                                "yuv420p",
                                "-movflags",
                                "+faststart",
                                "-an",
                                str(mp4_path),
                            ],
                            timeout_sec=180.0,
                        )
                    if rc != 0 or not mp4_path.exists() or mp4_path.stat().st_size == 0:
                        logger.warning(
                            "WebM->MP4 finalize failed for %s (rc=%d): %s",
                            rid,
                            rc,
                            (err or b"").decode("utf-8", "ignore")[:180],
                        )
                        shutil.copy2(raw_path, mp4_path)
                else:
                    shutil.copy2(raw_path, mp4_path)
            if mp4_path.exists() and mp4_path.stat().st_size > 0:
                try:
                    raw_path.unlink()
                except OSError:
                    pass

        size_bytes = mp4_path.stat().st_size if mp4_path.exists() else 0
        duration_sec = float(meta.get("duration_sec", 0.0) or 0.0)
        if size_bytes > 0 and shutil.which("ffprobe"):
            try:
                proc = await asyncio.create_subprocess_exec(
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(mp4_path),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, _err = await asyncio.wait_for(proc.communicate(), timeout=10.0)
                if proc.returncode == 0:
                    val = float((out or b"").decode("utf-8", "ignore").strip() or 0.0)
                    if val > 0:
                        duration_sec = round(val, 1)
            except Exception:
                pass
        ended_at = datetime.now(timezone.utc).isoformat()
        if duration_sec <= 0.0 and meta.get("started_at"):
            try:
                t0 = datetime.fromisoformat(str(meta["started_at"]))
                t1 = datetime.fromisoformat(ended_at)
                duration_sec = round(max(0.0, (t1 - t0).total_seconds()), 1)
            except Exception:
                pass

        if line_calls is not None:
            slim_calls = _summarize_line_calls_for_meta(line_calls)
            meta["line_calls"] = slim_calls
            meta["line_call_count"] = len(slim_calls)
        self._apply_superlatives_patch(
            meta,
            longest_rally_sec=longest_rally_sec,
            longest_rally_shots=longest_rally_shots,
            longest_rally_start_sec=longest_rally_start_sec,
            fastest_shot_mph=fastest_shot_mph,
        )
        sup = self._compute_superlatives(meta)
        meta.update(sup)
        meta["recording_id"] = rid
        meta["filename"] = mp4_path.name
        meta["host_path"] = self._host_path(mp4_path.name)
        meta["source_kind"] = "live_camera"
        meta["ended_at"] = ended_at
        meta["duration_sec"] = duration_sec
        meta["size_bytes"] = size_bytes
        meta["status"] = "saved" if size_bytes > 0 else "error"
        self._write_meta(meta_path, meta)
        self._upload_active.discard(rid)

        if size_bytes > 0:
            self._schedule_post_save_pipeline(rid, include_proxy=True)

        return {
            "ok": True,
            "recording_id": rid,
            "session_id": str(meta.get("session_id") or session_id),
            "filename": mp4_path.name,
            "host_path": meta["host_path"],
            "size_bytes": size_bytes,
            "duration_sec": duration_sec,
            "status": meta["status"],
            "line_call_count": int(meta.get("line_call_count", 0) or 0),
            **sup,
        }

    def _cleanup_expired_replays(self, ttl_sec: float = 1800.0) -> None:
        now = time.monotonic()
        for tid, entry in list(self._replays.items()):
            if now - float(entry.get("created_mono", now)) > ttl_sec:
                p = entry.get("path")
                if isinstance(p, Path):
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
                self._replays.pop(tid, None)

    async def prepare_replay(
        self,
        *,
        recording_id: str = "",
        session_id: str = "",
        mode: str = "full",
        timestamps: Optional[list[float]] = None,
        max_bytes: int = 36_000_000,
    ) -> dict[str, Any]:
        """Prepare a compact full-match replay MP4 or highlight-reel MP4 for chunked Firestore streaming."""
        self._cleanup_expired_replays()
        rid = _safe_slug(recording_id) if (recording_id or "").strip() else ""
        meta: dict[str, Any] = {}
        mp4_path: Optional[Path] = None

        if rid:
            cand_mp4 = self.recordings_dir / f"{rid}.mp4"
            if cand_mp4.exists() and cand_mp4.stat().st_size > 0:
                mp4_path = cand_mp4
                meta = self._read_meta(self.recordings_dir / f"{rid}.meta.json")
        if mp4_path is None and (session_id or "").strip():
            found = self.find_for_session(session_id)
            if found:
                rid = str(found.get("recording_id") or "")
                fname = str(found.get("filename") or f"{rid}.mp4")
                cand_mp4 = self.recordings_dir / fname
                if cand_mp4.exists() and cand_mp4.stat().st_size > 0:
                    mp4_path = cand_mp4
                    meta = self._read_meta(self.recordings_dir / f"{cand_mp4.stem}.meta.json")
        if mp4_path is None or not mp4_path.exists() or mp4_path.stat().st_size == 0:
            return {"ok": False, "error": "Saved MP4 archive not found on Spark"}

        # Prefer lower-quality proxy MP4 for replay & highlight cutting (leaves HQ master untouched)
        master_name = mp4_path.name
        master_stem = mp4_path.stem
        mp4_path = self._source_video_for_processing(rid or master_stem, mp4_path)

        self._replay_dir.mkdir(parents=True, exist_ok=True)
        transfer_id = f"rp_{int(time.time() * 1000)}_{_safe_slug(rid)[:24]}"
        out_path = self._replay_dir / f"{transfer_id}.mp4"
        effective_mode = "full"
        segments_count = 0
        trimmed_pct = 0.0

        # Gather valid highlight or rally timestamps from caller or metadata sidecar
        req_mode = str(mode or "full").strip().lower()
        clean_ts: list[float] = []
        if req_mode == "highlights":
            raw_list = list(timestamps) if isinstance(timestamps, list) else []
            if not raw_list:
                for h in meta.get("highlights") or []:
                    if isinstance(h, dict):
                        t = h.get("timestamp_sec")
                        if isinstance(t, (int, float)) and t >= 0:
                            raw_list.append(float(t))
            if not raw_list:
                for c in meta.get("line_calls") or []:
                    if isinstance(c, dict):
                        t = c.get("timestamp_sec")
                        if isinstance(t, (int, float)) and t >= 0:
                            raw_list.append(float(t))
            for t in sorted(raw_list):
                if not isinstance(t, (int, float)) or t < 0:
                    continue
                tv = float(t)
                if not clean_ts or tv - clean_ts[-1] >= 4.0:
                    clean_ts.append(tv)
                if len(clean_ts) >= 10:
                    break

        if req_mode == "rallies" and has_ffmpeg():
            src_dur = float(meta.get("duration_sec", 0.0) or 0.0)
            if src_dur <= 0.5 and shutil.which("ffprobe"):
                try:
                    proc = await asyncio.create_subprocess_exec(
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        str(mp4_path),
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    out_d, _err_d = await asyncio.wait_for(proc.communicate(), timeout=10.0)
                    if proc.returncode == 0:
                        probed = float((out_d or b"").decode("utf-8", "ignore").strip() or 0.0)
                        if probed > 0.5:
                            src_dur = probed
                except Exception:
                    pass

            if src_dur <= 0.0 or src_dur > 30.0:
                raw_rally_ts: list[float] = []
                if isinstance(timestamps, list):
                    for t in timestamps:
                        if isinstance(t, (int, float)) and t >= 0:
                            raw_rally_ts.append(float(t))
                for key in ("highlights", "lowlights", "line_calls"):
                    for item in meta.get(key) or []:
                        if isinstance(item, dict):
                            t = item.get("timestamp_sec")
                            if isinstance(t, (int, float)) and t >= 0:
                                raw_rally_ts.append(float(t))

                if len(raw_rally_ts) < 4:
                    try:
                        proc = await asyncio.create_subprocess_exec(
                            "ffmpeg",
                            "-hide_banner",
                            "-i",
                            str(mp4_path),
                            "-vf",
                            "fps=1,scale=160:-2,select='gt(scene,0.035)',showinfo",
                            "-f",
                            "null",
                            "-",
                            stdout=asyncio.subprocess.DEVNULL,
                            stderr=asyncio.subprocess.PIPE,
                        )
                        try:
                            _o, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=35.0)
                        except asyncio.TimeoutError:
                            proc.kill()
                            _o, stderr_b = await proc.communicate()
                        stderr_txt = (stderr_b or b"").decode("utf-8", "ignore")
                        for m in re.findall(r"pts_time:([0-9]+(?:\.[0-9]+)?)", stderr_txt):
                            try:
                                raw_rally_ts.append(float(m))
                            except ValueError:
                                continue
                    except Exception as exc:
                        logger.warning("Scene scan for rallies failed on %s: %s", mp4_path.name, exc)

                intervals: list[list[float]] = []
                for tv in sorted(raw_rally_ts):
                    if src_dur > 0.0 and tv > src_dur:
                        continue
                    s0 = max(0.0, tv - 3.5)
                    s1 = min(src_dur, tv + 4.0) if src_dur > 0.0 else tv + 4.0
                    if s1 - s0 < 0.8:
                        continue
                    if intervals and s0 - intervals[-1][1] < 2.5:
                        intervals[-1][1] = max(intervals[-1][1], s1)
                    else:
                        intervals.append([s0, s1])
                    if len(intervals) >= 14 and intervals[-1][1] - intervals[-1][0] > 0:
                        continue

                # Cap to 14 intervals and ~180s total
                capped_intervals: list[tuple[float, float]] = []
                kept_dur = 0.0
                for s0, s1 in intervals[:14]:
                    dur_seg = s1 - s0
                    if kept_dur >= 180.0:
                        break
                    if kept_dur + dur_seg > 180.0:
                        dur_seg = 180.0 - kept_dur
                        if dur_seg < 1.5:
                            break
                        s1 = s0 + dur_seg
                    capped_intervals.append((s0, s1))
                    kept_dur += dur_seg

                if capped_intervals:
                    seg_dir = self._replay_dir / f"{transfer_id}_rallies"
                    seg_dir.mkdir(parents=True, exist_ok=True)
                    seg_paths: list[Path] = []
                    actual_kept = 0.0
                    try:
                        for idx, (s0, s1) in enumerate(capped_intervals):
                            seg_p = seg_dir / f"seg_{idx:02d}.mp4"
                            seg_dur = max(1.0, s1 - s0)
                            rc, _err = await _run_ffmpeg(
                                [
                                    "-y",
                                    "-ss",
                                    f"{s0:.2f}",
                                    "-i",
                                    str(mp4_path),
                                    "-t",
                                    f"{seg_dur:.2f}",
                                    "-vf",
                                    "scale='min(1280,iw)':-2",
                                    "-c:v",
                                    "libx264",
                                    "-preset",
                                    "veryfast",
                                    "-crf",
                                    "20",
                                    "-pix_fmt",
                                    "yuv420p",
                                    "-movflags",
                                    "+faststart",
                                    "-an",
                                    str(seg_p),
                                ],
                                timeout_sec=45.0,
                            )
                            if rc == 0 and seg_p.exists() and seg_p.stat().st_size > 1000:
                                seg_paths.append(seg_p)
                                actual_kept += seg_dur
                        if seg_paths:
                            list_file = seg_dir / "concat.txt"
                            list_file.write_text(
                                "\n".join(f"file '{p}'" for p in seg_paths) + "\n",
                                encoding="utf-8",
                            )
                            rc, _err = await _run_ffmpeg(
                                [
                                    "-y",
                                    "-f",
                                    "concat",
                                    "-safe",
                                    "0",
                                    "-i",
                                    str(list_file),
                                    "-c",
                                    "copy",
                                    "-movflags",
                                    "+faststart",
                                    str(out_path),
                                ],
                                timeout_sec=45.0,
                            )
                            if rc == 0 and out_path.exists() and out_path.stat().st_size > 1000:
                                effective_mode = "rallies"
                                segments_count = len(seg_paths)
                                if src_dur > 0.0:
                                    trimmed_pct = round(max(0.0, min(99.0, (1.0 - actual_kept / src_dur) * 100.0)), 1)
                    finally:
                        shutil.rmtree(seg_dir, ignore_errors=True)

        if req_mode == "highlights" and clean_ts and has_ffmpeg():
            seg_dir = self._replay_dir / f"{transfer_id}_segs"
            seg_dir.mkdir(parents=True, exist_ok=True)
            seg_paths = []
            try:
                for idx, tv in enumerate(clean_ts):
                    seg_p = seg_dir / f"seg_{idx:02d}.mp4"
                    start_s = max(0.0, tv - 3.0)
                    rc, _err = await _run_ffmpeg(
                        [
                            "-y",
                            "-ss",
                            f"{start_s:.2f}",
                            "-i",
                            str(mp4_path),
                            "-t",
                            "5.5",
                            "-vf",
                            "scale='min(1280,iw)':-2",
                            "-c:v",
                            "libx264",
                            "-preset",
                            "veryfast",
                            "-crf",
                            "19",
                            "-pix_fmt",
                            "yuv420p",
                            "-movflags",
                            "+faststart",
                            "-an",
                            str(seg_p),
                        ],
                        timeout_sec=45.0,
                    )
                    if rc == 0 and seg_p.exists() and seg_p.stat().st_size > 1000:
                        seg_paths.append(seg_p)
                if seg_paths:
                    list_file = seg_dir / "concat.txt"
                    list_file.write_text(
                        "\n".join(f"file '{p}'" for p in seg_paths) + "\n",
                        encoding="utf-8",
                    )
                    rc, _err = await _run_ffmpeg(
                        [
                            "-y",
                            "-f",
                            "concat",
                            "-safe",
                            "0",
                            "-i",
                            str(list_file),
                            "-c",
                            "copy",
                            "-movflags",
                            "+faststart",
                            str(out_path),
                        ],
                        timeout_sec=45.0,
                    )
                    if rc == 0 and out_path.exists() and out_path.stat().st_size > 1000:
                        effective_mode = "highlights"
                        segments_count = len(seg_paths)
            finally:
                shutil.rmtree(seg_dir, ignore_errors=True)

        if not out_path.exists() or out_path.stat().st_size == 0:
            src_size = mp4_path.stat().st_size
            if src_size <= max_bytes:
                shutil.copy2(mp4_path, out_path)
            elif has_ffmpeg():
                src_dur = float(meta.get("duration_sec", 0.0) or 0.0)
                if src_dur <= 0.5 and shutil.which("ffprobe"):
                    try:
                        proc = await asyncio.create_subprocess_exec(
                            "ffprobe",
                            "-v",
                            "error",
                            "-show_entries",
                            "format=duration",
                            "-of",
                            "default=noprint_wrappers=1:nokey=1",
                            str(mp4_path),
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                        )
                        out_d, _err_d = await asyncio.wait_for(proc.communicate(), timeout=10.0)
                        if proc.returncode == 0:
                            probed = float((out_d or b"").decode("utf-8", "ignore").strip() or 0.0)
                            if probed > 0.5:
                                src_dur = probed
                    except Exception:
                        pass
                target_kbps = int(
                    max(900, min(2600, (max_bytes * 8 * 0.90) / max(10.0, src_dur) / 1000.0))
                )
                rc, _err = await _run_ffmpeg(
                    [
                        "-y",
                        "-i",
                        str(mp4_path),
                        "-vf",
                        "scale='min(1280,iw)':-2",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "22",
                        "-maxrate",
                        f"{target_kbps}k",
                        "-bufsize",
                        f"{target_kbps * 2}k",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        "-an",
                        "-fs",
                        str(int(max_bytes)),
                        str(out_path),
                    ],
                    timeout_sec=180.0,
                )
                if rc != 0 or not out_path.exists() or out_path.stat().st_size == 0:
                    return {"ok": False, "error": "Failed to prepare compact replay MP4 on Spark"}
            else:
                return {"ok": False, "error": "Archive exceeds max replay size and ffmpeg is unavailable"}

        total_bytes = out_path.stat().st_size
        chunk_size = 400_000
        total_chunks = max(1, (total_bytes + chunk_size - 1) // chunk_size)
        sid = str(meta.get("session_id") or session_id or rid)
        self._replays[transfer_id] = {
            "transfer_id": transfer_id,
            "path": out_path,
            "total_bytes": total_bytes,
            "chunk_size": chunk_size,
            "total_chunks": total_chunks,
            "created_mono": time.monotonic(),
            "recording_id": rid,
            "session_id": sid,
            "mode": effective_mode,
        }
        return {
            "ok": True,
            "transfer_id": transfer_id,
            "recording_id": rid,
            "session_id": sid,
            "mode": effective_mode,
            "filename": (
                master_name
                if effective_mode == "full"
                else f"{master_stem}_{effective_mode}.mp4"
            ),
            "total_bytes": total_bytes,
            "chunk_size": chunk_size,
            "total_chunks": total_chunks,
            "segments_count": segments_count,
            "trimmed_pct": trimmed_pct,
        }

    def fetch_replay_chunk(self, *, transfer_id: str, chunk_index: int) -> dict[str, Any]:
        """Read one base64 chunk from a prepared replay MP4."""
        entry = self._replays.get((transfer_id or "").strip())
        if not entry:
            return {"ok": False, "error": "Replay transfer expired or not found"}
        total_chunks = int(entry["total_chunks"])
        idx = int(chunk_index)
        if idx < 0 or idx >= total_chunks:
            return {"ok": False, "error": f"chunk_index {idx} out of range (0..{total_chunks - 1})"}
        path: Path = entry["path"]
        if not path.exists():
            return {"ok": False, "error": "Prepared replay file missing"}
        chunk_size = int(entry["chunk_size"])
        with path.open("rb") as fh:
            fh.seek(idx * chunk_size)
            data = fh.read(chunk_size)
        return {
            "ok": True,
            "transfer_id": entry["transfer_id"],
            "chunk_index": idx,
            "total_chunks": total_chunks,
            "total_bytes": int(entry["total_bytes"]),
            "data_b64": base64.b64encode(data).decode("ascii"),
        }

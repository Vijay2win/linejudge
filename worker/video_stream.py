"""Native video clip capture & keyframe extraction helpers for Qwen4 video understanding.

Supports:
- Decoding `data:video/mp4;base64,...` / `data:video/webm;base64,...` clips sent from iPhone/Chrome
- Direct server-side HLS `.m3u8` clip capture on DGX Spark via `ffmpeg` (zero client frame upload!)
- Extracting chronological JPEG keyframes from a video clip for PIL bounding-box & OUT sequence rendering
"""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
import shutil
import tempfile
from typing import Optional

from stream_resolver import validate_public_http_url

logger = logging.getLogger("linejudge.video_stream")

MAX_VIDEO_CLIP_BYTES = 1_400_000  # ~1.4 MB raw (~1.85 MB b64) safely fast for loopback Qwen4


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

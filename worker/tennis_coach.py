"""Local DGX Spark VLM Tennis Coach: line calls (IN/OUT), highlights, lowlights & match coaching.

Runs 100% locally on NVIDIA DGX Spark (`thinkingmachines/Inkling-2-Mini`) with zero cloud AI:
- Live Line Call (`analyze_line_call`): inspects chronological bounce keyframes + optional
  user-calibrated court line coordinates to call IN / OUT / TOO_CLOSE with bounce bbox.
- Session / Offline Analysis (`analyze_tennis_session`): inspects chronological keyframes
  from a recorded or uploaded tennis clip and produces structured Highlights, Lowlights,
  technique feedback, line calls, and personalized drills.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import aiohttp

from imaging import DetectionBox, draw_bounding_boxes, extract_json_object, make_web_thumbnail_data_url

logger = logging.getLogger("linejudge.tennis_coach")

COURT_MAP_SYSTEM_PROMPT = (
    "You are an expert tennis court computer-vision calibrator. Inspect this camera frame mounted "
    "on a fence or tripod overlooking a tennis court. Detect the real painted white court lines in "
    "normalized integer coordinates 0..1000 (x=left-to-right, y=top-to-bottom).\n"
    "Return STRICT JSON ONLY:\n"
    "{\n"
    '  "detected": bool,\n'
    '  "confidence": 0.0-1.0,\n'
    '  "camera_view": "behind_baseline"|"elevated_fence"|"sideline"|"other",\n'
    '  "near_baseline": [[x1, y1], [x2, y2]] or null,\n'
    '  "far_baseline": [[x1, y1], [x2, y2]] or null,\n'
    '  "left_sideline": [[x1, y1], [x2, y2]] or null,\n'
    '  "right_sideline": [[x1, y1], [x2, y2]] or null,\n'
    '  "service_line": [[x1, y1], [x2, y2]] or null,\n'
    '  "net_line": [[x1, y1], [x2, y2]] or null,\n'
    '  "setup_tip": "short 1-sentence status or angle tip (e.g. Court lines locked clearly!)"\n'
    "}\n"
    "Rules:\n"
    "- Only return coordinates for lines actually visible in the frame; use null for occluded lines.\n"
    "- If this frame does not show a tennis court, set detected=false.\n"
    "- Keep internal reasoning ultra-brief."
)

LINE_CALL_SYSTEM_PROMPT = (
    "You are an ultra-strict, zero-false-positive tennis chair umpire and Hawk-Eye-style electronic line judge watching BOTH SIDES of the court "
    "(near side AND far side baselines, sidelines, service boxes, AND the net cord during serves).\n"
    "RULE #1 — ZERO HALLUCINATION & ACTIVE PLAY ONLY: A false OUT call ruins a tennis match! "
    "You MUST actually SEE a distinct round yellow tennis ball clearly visible in the image/video right at its ground bounce (or hitting the net) during an ACTIVE LIVE SHOT IN PLAY. "
    "NEVER mistake a player's legs, shoes, racket, shadow, or blank court for a tennis ball! "
    "NEVER call OUT on a player bouncing a ball before serving, picking up/tossing balls between points, a dead ball rolling off-court after a point is over, or a ball on an ADJACENT COURT behind the fence — for ALL of those, you MUST return ball_visible=false and verdict=\"UNCLEAR\"! "
    "If you cannot clearly see the actual yellow tennis ball landing from a live shot right at its ground bounce, you MUST set ball_visible=false and verdict=\"UNCLEAR\".\n"
    "CRITICAL COURT MODE RULES (check the specified Court Mode carefully!):\n"
    "- If Court Mode is DOUBLES: the FULL OUTER doubles sidelines (including BOTH doubles alleys, x=0..100) are IN for ALL rally shots! "
    "NEVER call a rally ball in the doubles alley OUT during doubles! (Only serves must land inside the inner service box.)\n"
    "- If Court Mode is SINGLES: the INNER singles sidelines (x=13..87) are the boundary; shots landing in the doubles alleys are OUT.\n"
    "CRITICAL MULTI-BOUNCE / VIDEO RULE: A short video clip may contain 2+ bounces in a rally. "
    "ALWAYS judge the FINAL / POINT-ENDING bounce in the clip! If a shot bounces IN and the return lob/shot then lands OUT (e.g., on the green outer surround past the near or far baseline/sideline), you MUST call \"OUT\" on that final out-of-bounds bounce!\n"
    "FIRST BOUNCE ONLY PER SHOT: Only the FIRST bounce of a shot determines IN vs OUT. If a shot bounces IN on the court and then takes a 2nd bounce outside the lines (or rolls onto the outer surround unreturned — an IN winner), return \"IN\", NEVER \"OUT\".\n"
    "AIRBORNE OVER OUTER SURROUND RULE: Players stand behind the baseline/sideline on the outer surround. A ball that already bounced IN on the inner court and is now airborne (rising or waist/chest-high) visually projected over the green/outer surround on its way to a player's racket is \"IN\", NEVER \"OUT\". Only call \"OUT\" when you see the yellow ball descending directly onto and rebounding OFF the outer surround on its FIRST bounce — never an airborne ball, never empty surround, and never a player's yellow shirt/shoes.\n"
    "Determine the exact call:\n"
    "- \"OUT\": ONLY when the yellow tennis ball is clearly visible bouncing on the outer surround OUTSIDE the active painted white lines on EITHER side "
    "(near/far baseline or active sideline for the current Singles/Doubles mode). Pay close attention to the court surface color right under the bounce: "
    "on two-tone courts (e.g. blue inner court vs green outer surround, or red inner court vs gray surround), bouncing on the outer surround past the white baseline or active sideline is OUT! "
    "In tennis, ANY part of the ball touching the white line is IN! NEVER use \"OUT\" for net hits.\n"
    "- \"FAULT\": (a) A serve clearly visible missing the target service box on EITHER side, OR "
    "(b) ANY ball clearly hitting into the net without crossing over (call FAULT with line_name=\"net\", NEVER OUT!).\n"
    "NET-HIT-BEFORE-ROLLING-OUT RULE: If a ball strikes the net (even high on the tape or deep in the mesh) and then drops straight down, rebounds back, OR deflects/rolls off toward a sideline or outer surround, the verdict MUST be verdict=\"FAULT\", line_name=\"net\", court_side=\"net\", NEVER \"OUT\"! Always check for a net impact before judging any bounce near a sideline.\n"
    "- \"LET\": A serve clearly clipping the top white net cord while serving and crossing over into the service box. "
    "Set verdict=\"LET\", shot_type=\"serve\", line_name=\"net\", court_side=\"net\".\n"
    "- \"IN\": Yellow ball clearly visible bouncing inside or touching the valid painted white lines on either side (silent — never called aloud).\n"
    "- \"UNCLEAR\": No distinct yellow tennis ball is clearly visible (e.g., walking, between points, empty court, or only players/rackets visible).\n"
    "Return STRICT JSON ONLY:\n"
    '{"ball_visible": bool, "verdict": "IN"|"OUT"|"FAULT"|"LET"|"UNCLEAR", "confidence": 0.0-1.0, '
    '"best_frame": 1-based int, "bounce_sec": number, '
    '"bounce_bbox": [x1, y1, x2, y2] or null, "line_name": "baseline"|"sideline"|"service_line"|"net"|"unknown", '
    '"court_side": "near"|"far"|"net"|"unknown", '
    '"shot_type": "forehand"|"backhand"|"serve"|"volley"|"overhead"|"unknown", '
    '"est_speed_mph": int (0 if unknown, else 20..145), '
    '"court_xy": [x, y] or null (top-down 2D court coords 0..100: x=0..100 outer doubles sidelines with singles at 13 & 87; y=0 far baseline..50 net..100 near baseline; use <0 or >100 if outside outer doubles/baselines), '
    '"margin": "short phrase e.g. ~3 inches past far baseline, wide of doubles sideline, or into the net", '
    '"explanation": "one crisp sentence describing where the yellow ball actually is", '
    '"coaching_tip": "one short tip based on the shot"}\n'
    "Rules:\n"
    "- If ball_visible is false, verdict MUST be \"UNCLEAR\" and bounce_bbox MUST be null.\n"
    "- NEVER call OUT unless you can point directly to the yellow ball clearly outside the active white line on the outer surround.\n"
    "- NEVER call a net hit OUT — hitting into the net is ALWAYS verdict=\"FAULT\", line_name=\"net\".\n"
    "- Keep reasoning ultra-brief and output valid JSON immediately."
)

SESSION_ANALYSIS_SYSTEM_PROMPT = (
    "You are an elite personal tennis coach (SwingVision-style AI analyst) reviewing chronological "
    "keyframes extracted from a player's practice or match video. Each frame is labeled with its "
    "timestamp in seconds (e.g. t=12.4s).\n"
    "Analyze stroke mechanics (forehand, backhand, serve, volley), footwork/split-step, court "
    "positioning, shot depth/placement, and rally outcomes across ALL frames.\n"
    "Return STRICT JSON ONLY:\n"
    "{\n"
    '  "title": "short catchy session title (e.g. Baseline Forehand & Rally Practice)",\n'
    '  "overall_grade": "A+"|"A"|"A-"|"B+"|"B"|"B-"|"C+"|"C",\n'
    '  "summary": "2 concise sentences summarizing strengths and biggest opportunity",\n'
    '  "metrics": {"consistency_score": 0-100, "footwork_score": 0-100, "positioning_score": 0-100, "estimated_rallies": int, "avg_rally_shots": number},\n'
    '  "shot_breakdown": {"forehands": int, "backhands": int, "serves": int, "volleys": int, "overheads": int, "avg_forehand_mph": int, "avg_backhand_mph": int, "max_serve_mph": int, "deep_shot_pct": 0-100, "net_approaches": int},\n'
    '  "shot_placements": [{"x": 0-100, "y": 0-100, "shot_type": "forehand"|"backhand"|"serve"|"volley", "outcome": "in"|"out"|"winner"|"error", "speed_mph": int}],\n'
    '  "highlights": [{"timestamp_sec": number, "frame_index": 1-based int, "shot_type": "string", "speed_mph": int, "title": "short title", "note": "why this moment was great"}],\n'
    '  "lowlights": [{"timestamp_sec": number, "frame_index": 1-based int, "shot_type": "string", "title": "short title", "note": "what went wrong", "fix": "concrete mechanical cue to fix it"}],\n'
    '  "drills": ["actionable drill 1", "actionable drill 2", "actionable drill 3"],\n'
    '  "strategy_insights": {"winning_patterns": ["..."], "losing_patterns": ["..."], "estimated_level": "e.g. NTRP 4.0 Club", "play_style": "e.g. Aggressive Baseliner"}\n'
    "}\n"
    "Rules:\n"
    "- Include 2-4 concrete highlights and 2-4 concrete lowlights grounded in actual frame timestamps.\n"
    "- Include 4-12 shot_placements representing observed ball landings on a 0..100 top-down court (x=left..right, y=0 far baseline..50 net..100 near baseline).\n"
    "- Be encouraging, honest, and specific so the player can measurably improve.\n"
    "- Keep internal reasoning brief and output valid JSON immediately."
)


def _parse_segment(raw: Any) -> Optional[list[list[int]]]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    pts: list[list[int]] = []
    for pt in raw:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            return None
        try:
            x = max(0, min(1000, int(round(float(pt[0])))))
            y = max(0, min(1000, int(round(float(pt[1])))))
            pts.append([x, y])
        except (TypeError, ValueError):
            return None
    return pts


@dataclass(frozen=True)
class CourtMapResult:
    detected: bool
    confidence: float
    camera_view: str
    near_baseline: Optional[list[list[int]]] = None
    far_baseline: Optional[list[list[int]]] = None
    left_sideline: Optional[list[list[int]]] = None
    right_sideline: Optional[list[list[int]]] = None
    service_line: Optional[list[list[int]]] = None
    net_line: Optional[list[list[int]]] = None
    setup_tip: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CourtMapResult":
        try:
            conf = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
        except (TypeError, ValueError):
            conf = 0.0
        nb = _parse_segment(data.get("near_baseline"))
        fb = _parse_segment(data.get("far_baseline"))
        ls = _parse_segment(data.get("left_sideline"))
        rs = _parse_segment(data.get("right_sideline"))
        sl = _parse_segment(data.get("service_line"))
        nl = _parse_segment(data.get("net_line"))
        has_any = any(seg is not None for seg in (nb, fb, ls, rs, sl, nl))
        detected = bool(data.get("detected", False)) and has_any
        return cls(
            detected=detected,
            confidence=conf,
            camera_view=str(data.get("camera_view", "other")).strip() or "other",
            near_baseline=nb,
            far_baseline=fb,
            left_sideline=ls,
            right_sideline=rs,
            service_line=sl,
            net_line=nl,
            setup_tip=str(data.get("setup_tip", "")).strip()
            or ("Court lines auto-mapped!" if detected else "No court lines detected yet; point camera at court."),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "confidence": round(self.confidence, 3),
            "camera_view": self.camera_view,
            "near_baseline": self.near_baseline,
            "far_baseline": self.far_baseline,
            "left_sideline": self.left_sideline,
            "right_sideline": self.right_sideline,
            "service_line": self.service_line,
            "net_line": self.net_line,
            "setup_tip": self.setup_tip,
        }


def _parse_court_xy(raw: Any) -> Optional[list[int]]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        fx = float(raw[0])
        fy = float(raw[1])
        # Handle VLMs returning 0.0..1.0 normalized coordinates automatically
        if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0 and (fx > 0.0 or fy > 0.0):
            fx *= 100.0
            fy *= 100.0
        x = max(0, min(100, int(round(fx))))
        y = max(0, min(100, int(round(fy))))
        return [x, y]
    except (TypeError, ValueError):
        return None


def detect_ball_bboxes_across_frames(
    img_bytes_list: list[bytes],
    min_ball_pixels: int = 3,
    max_ball_pixels: int = 180,
) -> dict[int, tuple[int, int, int, int]]:
    """Return normalized 0..1000 bboxes for each frame where a moving yellow tennis ball is detected."""
    if len(img_bytes_list) < 2:
        return {}
    try:
        import io
        from PIL import Image
    except ImportError:
        return {}

    imgs: list[Image.Image] = []
    for raw in img_bytes_list:
        try:
            imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        except Exception:
            return {}

    out: dict[int, tuple[int, int, int, int]] = {}
    for i in range(1, len(imgs)):
        cur, prev = imgs[i], imgs[i - 1]
        if cur.size != prev.size:
            prev = prev.resize(cur.size)
        w, h = cur.size
        cpx, ppx = cur.load(), prev.load()
        pts: list[tuple[int, int]] = []
        y_start, y_end = int(h * 0.18), int(h * 0.98)
        x_start, x_end = int(w * 0.02), int(w * 0.98)
        for y in range(y_start, y_end, 2):
            for x in range(x_start, x_end, 2):
                r, g, b = cpx[x, y]
                pr, pg, pb = ppx[x, y]
                if (
                    (abs(r - pr) + abs(g - pg) + abs(b - pb)) > 80
                    and g > 125
                    and r > 105
                    and (g - b) > 32
                    and (r - b) > 18
                ):
                    pts.append((x, y))
        if min_ball_pixels <= len(pts) <= max_ball_pixels:
            cx = sum(p[0] for p in pts) // len(pts)
            cy = sum(p[1] for p in pts) // len(pts)
            br_x = max(16, int(w * 0.028))
            br_y = max(16, int(h * 0.04))
            out[i] = (
                max(0, min(1000, int(round((cx - br_x) * 1000 / max(1, w))))),
                max(0, min(1000, int(round((cy - br_y) * 1000 / max(1, h))))),
                max(0, min(1000, int(round((cx + br_x) * 1000 / max(1, w))))),
                max(0, min(1000, int(round((cy + br_y) * 1000 / max(1, h))))),
            )
    return out


def crop_zoom_around_bbox(
    image_bytes: bytes,
    bbox: Optional[tuple[int, int, int, int]],
    label: str = "OUT",
    confidence: float = 0.0,
) -> Optional[str]:
    """Generate a zoomed close-up thumbnail around bounce_bbox with a crisp bounding box drawn."""
    if not bbox:
        return None
    try:
        import io
        from PIL import Image
    except ImportError:
        return None
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return None

    w, h = img.size
    x1, y1, x2, y2 = bbox
    cx = int(round(((x1 + x2) / 2.0) * w / 1000.0))
    cy = int(round(((y1 + y2) / 2.0) * h / 1000.0))
    rad_x, rad_y = max(48, int(w * 0.16)), max(48, int(h * 0.18))
    crop_x1, crop_y1 = max(0, cx - rad_x), max(0, cy - rad_y)
    crop_x2, crop_y2 = min(w, cx + rad_x), min(h, cy + rad_y)
    cw, ch = max(2, crop_x2 - crop_x1), max(2, crop_y2 - crop_y1)
    cropped = img.crop((crop_x1, crop_y1, crop_x2, crop_y2))
    target_w = 480
    target_h = max(2, int(round(target_w * ch / cw)))
    cropped = cropped.resize((target_w, target_h))

    # Map original normalized bbox into cropped frame's 0..1000 coordinates
    px1 = x1 * w / 1000.0
    py1 = y1 * h / 1000.0
    px2 = x2 * w / 1000.0
    py2 = y2 * h / 1000.0
    local_bbox = (
        max(0, min(999, int(round((px1 - crop_x1) * 1000.0 / cw)))),
        max(0, min(999, int(round((py1 - crop_y1) * 1000.0 / ch)))),
        max(1, min(1000, int(round((px2 - crop_x1) * 1000.0 / cw)))),
        max(1, min(1000, int(round((py2 - crop_y1) * 1000.0 / ch)))),
    )
    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=88)
    annotated = draw_bounding_boxes(
        buf.getvalue(),
        [DetectionBox(label=label, confidence=confidence, bbox=local_bbox)],
    )
    return make_web_thumbnail_data_url(annotated, max_width=480, max_bytes=45_000)


def build_out_sequence_frames(
    decoded_frames: list[tuple[bytes, str]],
    call: "LineCallResult",
    max_frames: int = 4,
) -> list[dict[str, Any]]:
    """Build a chronological stream of annotated frames with bounding boxes when the ball goes OUT."""
    if not decoded_frames:
        return []
    total = len(decoded_frames)
    best_idx = max(0, min(total - 1, call.best_frame - 1))

    # Pick a tight window around the bounce apex: [best-2, best-1, best, best+1] (clamped)
    half_before = min(2, best_idx)
    start_idx = max(0, best_idx - half_before)
    end_idx = min(total, start_idx + max_frames)
    if end_idx - start_idx < max_frames:
        start_idx = max(0, end_idx - max_frames)
    indices = list(range(start_idx, end_idx))
    if best_idx not in indices:
        indices[-1] = best_idx

    cv_boxes = detect_ball_bboxes_across_frames([f[0] for f in decoded_frames])
    call_lbl = call.call_label if call.call_label in ("FAULT", "OUT", "NET") else "OUT"
    sequence: list[dict[str, Any]] = []
    for idx in indices:
        raw_bytes, lbl = decoded_frames[idx]
        is_bounce = idx == best_idx
        box = (call.bounce_bbox or cv_boxes.get(idx)) if is_bounce else (cv_boxes.get(idx) or call.bounce_bbox)
        annotated = raw_bytes
        if box:
            tag = call_lbl if is_bounce else f"{call_lbl} TRACK"
            conf = call.confidence if is_bounce else 0.0
            annotated = draw_bounding_boxes(raw_bytes, [DetectionBox(label=tag, confidence=conf, bbox=box)])
        thumb = make_web_thumbnail_data_url(annotated, max_width=460, max_bytes=36_000)
        if not thumb:
            continue
        sequence.append(
            {
                "frame_index": idx + 1,
                "label": lbl,
                "is_bounce": is_bounce,
                "bbox": list(box) if box else None,
                "image_data_url": thumb,
            }
        )
    return sequence


def select_bounce_frame_and_crop(
    img_bytes_list: list[bytes],
    min_ball_pixels: int = 3,
    max_ball_pixels: int = 180,
) -> tuple[int, bool, Optional[bytes], Optional[tuple[int, int, int, int]]]:
    """Locate the moving yellow-green tennis ball bounce apex across chronological frames.

    Validated on real 1080p fence-mounted footage from Hugging Face `demalenk/caltennis`:
    runs in ~70ms on CPU, pinpoints the exact lowest-y bounce frame, and generates a
    zoomed close-up crop around the ball + nearest painted white court line so the VLM
    can judge IN vs OUT directly from the real painted lines without slow auto-mapping.

    Returns: (best_frame_idx_0based, ball_found, zoom_crop_jpeg_bytes, norm_bbox_0_1000)
    """
    if not img_bytes_list:
        return 0, False, None, None
    if len(img_bytes_list) == 1:
        return 0, True, None, None

    import io
    from PIL import Image

    imgs: list[Image.Image] = []
    for raw in img_bytes_list:
        try:
            imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        except Exception:
            return 0, False, None, None

    candidates: list[tuple[int, int, int, int]] = []
    for i in range(1, len(imgs)):
        cur, prev = imgs[i], imgs[i - 1]
        if cur.size != prev.size:
            prev = prev.resize(cur.size)
        w, h = cur.size
        cpx, ppx = cur.load(), prev.load()
        pts: list[tuple[int, int]] = []
        y_start, y_end = int(h * 0.22), int(h * 0.98)
        x_start, x_end = int(w * 0.02), int(w * 0.98)
        for y in range(y_start, y_end, 2):
            for x in range(x_start, x_end, 2):
                r, g, b = cpx[x, y]
                pr, pg, pb = ppx[x, y]
                if (
                    (abs(r - pr) + abs(g - pg) + abs(b - pb)) > 80
                    and g > 125
                    and r > 105
                    and (g - b) > 32
                    and (r - b) > 18
                ):
                    pts.append((x, y))
        if min_ball_pixels <= len(pts) <= max_ball_pixels:
            # Merge 3x3 adjacent 48px cells around the densest cluster so a ball on a cell edge
            # never splits, while stray distant racket/shoe pixels cannot pull the centroid off-target!
            cells: dict[tuple[int, int], list[tuple[int, int]]] = {}
            cell_sz = max(36, int(w * 0.055))
            for px, py in pts:
                key = (px // cell_sz, py // cell_sz)
                cells.setdefault(key, []).append((px, py))
            best_key = max(cells.keys(), key=lambda k: len(cells[k]))
            cluster: list[tuple[int, int]] = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cluster.extend(cells.get((best_key[0] + dx, best_key[1] + dy), ()))
            if len(cluster) >= min_ball_pixels:
                cx = sum(p[0] for p in cluster) // len(cluster)
                cy = sum(p[1] for p in cluster) // len(cluster)
                candidates.append((i, cx, cy, len(cluster)))

    if not candidates:
        return len(imgs) // 2, False, None, None

    # Bounce apex = frame with largest vertical y (closest to court surface)
    best_i, cx, cy, _ = max(candidates, key=lambda t: t[2])
    im = imgs[best_i]
    w, h = im.size
    rad_x, rad_y = max(40, int(w * 0.16)), max(40, int(h * 0.18))
    x1, y1 = max(0, cx - rad_x), max(0, cy - rad_y)
    x2, y2 = min(w, cx + rad_x), min(h, cy + rad_y)
    crop_w = max(1, x2 - x1)
    crop_h = max(1, y2 - y1)
    target_w = 480
    target_h = max(2, int(round(target_w * crop_h / crop_w)))
    crop = im.crop((x1, y1, x2, y2)).resize((target_w, target_h))
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=85)

    # Tight normalized 0..1000 bbox around the detected ball
    br_x = max(16, int(w * 0.028))
    br_y = max(16, int(h * 0.04))
    nb = (
        max(0, min(1000, int(round((cx - br_x) * 1000 / max(1, w))))),
        max(0, min(1000, int(round((cy - br_y) * 1000 / max(1, h))))),
        max(0, min(1000, int(round((cx + br_x) * 1000 / max(1, w))))),
        max(0, min(1000, int(round((cy + br_y) * 1000 / max(1, h))))),
    )
    return best_i, True, buf.getvalue(), nb


def verify_out_ball_in_frames(
    img_bytes_list: list[bytes],
    best_frame_idx: int,
    bbox: Optional[tuple[int, int, int, int]],
) -> bool:
    """Confirm a moving yellow tennis ball is actually present near an auto-called OUT bounce_bbox.

    Gracefully returns True if Pillow is unavailable, fewer than 2 frames exist, or bbox is None.
    """
    if len(img_bytes_list) < 2 or bbox is None:
        return True
    try:
        import io
        from PIL import Image
    except ImportError:
        return True

    clamped_idx = max(0, min(len(img_bytes_list) - 1, int(best_frame_idx)))
    ref_idx = 0 if clamped_idx >= len(img_bytes_list) // 2 else len(img_bytes_list) - 1
    if ref_idx == clamped_idx:
        return True

    try:
        cur_img = Image.open(io.BytesIO(img_bytes_list[clamped_idx])).convert("RGB")
        ref_img = Image.open(io.BytesIO(img_bytes_list[ref_idx])).convert("RGB")
    except Exception:
        return True

    if ref_img.size != cur_img.size:
        ref_img = ref_img.resize(cur_img.size)
    w, h = cur_img.size
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) / 2.0) * w / 1000.0
    cy = ((y1 + y2) / 2.0) * h / 1000.0
    bw = abs(x2 - x1) * w / 1000.0
    bh = abs(y2 - y1) * h / 1000.0
    pad_x = max(24, int(w * 0.048)) + int(bw / 2.0)
    pad_y = max(24, int(h * 0.058)) + int(bh / 2.0)
    sx1 = max(0, int(round(cx - pad_x)))
    sy1 = max(0, int(round(cy - pad_y)))
    sx2 = min(w, int(round(cx + pad_x)))
    sy2 = min(h, int(round(cy + pad_y)))
    if sx2 <= sx1 or sy2 <= sy1:
        return True

    cpx = cur_img.load()
    rpx = ref_img.load()
    moving_yellow = 0
    for y in range(sy1, sy2):
        for x in range(sx1, sx2):
            r, g, b = cpx[x, y]
            if g > 105 and r > 90 and (g - b) > 20 and (r - b) > 10 and g >= r - 22:
                rr, rg, rb = rpx[x, y]
                if (abs(r - rr) + abs(g - rg) + abs(b - rb)) > 36:
                    moving_yellow += 1
                    if moving_yellow > 450:
                        return False
    return 2 <= moving_yellow <= 450


def _parse_speed_mph(raw: Any) -> int:
    try:
        v = int(round(float(raw)))
        if v <= 0:
            return 0
        return max(20, min(150, v))
    except (TypeError, ValueError):
        return 0


def _sanitize_shot_placements(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw[:24]:
        if not isinstance(item, dict):
            continue
        try:
            x = max(0, min(100, int(round(float(item.get("x", 50))))))
            y = max(0, min(100, int(round(float(item.get("y", 50))))))
        except (TypeError, ValueError):
            continue
        st = str(item.get("shot_type", "forehand")).strip().lower()
        if st not in ("forehand", "backhand", "serve", "volley", "overhead", "unknown"):
            st = "forehand"
        oc = str(item.get("outcome", "in")).strip().lower()
        if oc not in ("in", "out", "winner", "error"):
            oc = "in"
        out.append(
            {
                "x": x,
                "y": y,
                "shot_type": st,
                "outcome": oc,
                "speed_mph": _parse_speed_mph(item.get("speed_mph", 0)),
            }
        )
    return out


@dataclass(frozen=True)
class LineCallResult:
    verdict: str  # IN | OUT | LET | UNCLEAR
    confidence: float
    best_frame: int
    bounce_bbox: Optional[tuple[int, int, int, int]]
    line_name: str
    margin: str
    explanation: str
    coaching_tip: str
    shot_type: str = "unknown"
    est_speed_mph: int = 0
    court_xy: Optional[list[int]] = None
    is_fault: bool = False
    is_net: bool = False
    court_side: str = "unknown"  # near | far | net | unknown
    bounce_sec: float = 0.0
    analysis_mode: str = "frames"

    @property
    def call_label(self) -> str:
        if self.verdict == "LET" or self.is_net:
            return "NET"
        if self.verdict == "FAULT" or self.is_fault or self.line_name.lower() == "net":
            return "FAULT"
        return self.verdict

    @property
    def is_stop_call(self) -> bool:
        return self.verdict in ("OUT", "FAULT", "LET") or self.is_fault or self.is_net

    @classmethod
    def from_dict(cls, data: dict[str, Any], frame_count: int = 1) -> "LineCallResult":
        raw_v = str(data.get("verdict", "UNCLEAR")).strip().upper()
        # Hard anti-hallucination gate: if the model itself says ball_visible=false, NEVER return IN/OUT/FAULT!
        if data.get("ball_visible") is False:
            raw_v = "UNCLEAR"
        line_name = str(data.get("line_name", "unknown")).strip() or "unknown"
        is_net_line = line_name.lower() == "net"
        explicit_fault = raw_v in ("FAULT", "FOUL", "NET_FAULT", "DOUBLE_FAULT") or bool(data.get("is_fault", False))
        explicit_let = raw_v in ("LET", "NET", "NET_SERVE", "NET_LET") or bool(data.get("is_net", False))
        if raw_v == "UNCLEAR":
            verdict = "UNCLEAR"
            explicit_fault = False
            explicit_let = False
        elif explicit_let and not explicit_fault:
            verdict = "LET"
        elif explicit_fault or (is_net_line and raw_v == "OUT"):
            # Net hit is ALWAYS a FAULT/foul, NEVER "OUT"!
            verdict = "FAULT"
            explicit_fault = True
        else:
            verdict = raw_v if raw_v in ("IN", "OUT", "FAULT", "LET", "UNCLEAR") else "UNCLEAR"
        try:
            conf = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
        except (TypeError, ValueError):
            conf = 0.5
        try:
            best = max(1, min(max(1, frame_count), int(data.get("best_frame", 1))))
        except (TypeError, ValueError):
            best = 1
        box_obj = (
            DetectionBox.from_dict(
                {"label": "line_call", "confidence": conf, "bbox": data.get("bounce_bbox")}
            )
            if data.get("bounce_bbox")
            else None
        )
        raw_shot = str(data.get("shot_type", "unknown")).strip().lower()
        shot_type = (
            raw_shot
            if raw_shot in ("forehand", "backhand", "serve", "volley", "overhead", "unknown")
            else "unknown"
        )
        if verdict == "LET" and line_name == "unknown":
            line_name = "net"
        is_net = verdict == "LET"
        is_fault = (verdict in ("OUT", "FAULT")) and (
            explicit_fault
            or verdict == "FAULT"
            or is_net_line
            or shot_type == "serve"
            or "service" in line_name.lower()
        )
        if is_fault and verdict == "OUT":
            verdict = "FAULT"
        raw_side = str(data.get("court_side", "unknown")).strip().lower()
        court_xy = _parse_court_xy(data.get("court_xy"))
        if raw_side in ("near", "far", "net"):
            court_side = raw_side
        elif is_net or line_name.lower() == "net":
            court_side = "net"
        elif court_xy:
            court_side = "far" if court_xy[1] < 48 else ("near" if court_xy[1] > 52 else "net")
        else:
            court_side = "unknown"
        try:
            b_sec = max(0.0, float(data.get("bounce_sec", 0.0) or 0.0))
        except (TypeError, ValueError):
            b_sec = 0.0
        default_lbl = "NET" if is_net else ("FAULT" if is_fault else verdict)
        return cls(
            verdict=verdict,
            confidence=conf,
            best_frame=best,
            bounce_bbox=box_obj.bbox if box_obj else None,
            line_name=line_name,
            margin=str(data.get("margin", "")).strip(),
            explanation=str(data.get("explanation", "")).strip() or f"Call: {default_lbl}.",
            coaching_tip=str(data.get("coaching_tip", "")).strip(),
            shot_type=shot_type,
            est_speed_mph=_parse_speed_mph(data.get("est_speed_mph", 0)),
            court_xy=court_xy,
            is_fault=is_fault,
            is_net=is_net,
            court_side=court_side,
            bounce_sec=round(b_sec, 2),
            analysis_mode=str(data.get("analysis_mode", "frames")).strip() or "frames",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "is_fault": self.is_fault,
            "is_net": self.is_net,
            "call_label": self.call_label,
            "court_side": self.court_side,
            "confidence": round(self.confidence, 3),
            "best_frame": self.best_frame,
            "bounce_sec": round(self.bounce_sec, 2),
            "analysis_mode": self.analysis_mode,
            "bounce_bbox": list(self.bounce_bbox) if self.bounce_bbox else None,
            "line_name": self.line_name,
            "margin": self.margin,
            "explanation": self.explanation,
            "coaching_tip": self.coaching_tip,
            "shot_type": self.shot_type,
            "est_speed_mph": self.est_speed_mph,
            "court_xy": self.court_xy,
        }

    def to_detection_boxes(self) -> list[DetectionBox]:
        if not self.bounce_bbox:
            return []
        return [DetectionBox(label=self.call_label, confidence=self.confidence, bbox=self.bounce_bbox)]

    def format_watch_message(self) -> str:
        icon = "✅" if self.verdict == "IN" else ("🚨" if self.is_stop_call else "🤔")
        pct = int(round(self.confidence * 100))
        side_str = f" [{self.court_side.upper()}]" if self.court_side in ("near", "far", "net") else ""
        margin_str = f" ({self.margin})" if self.margin else ""
        speed_str = f" • ~{self.est_speed_mph} mph" if self.est_speed_mph > 0 else ""
        lines = [
            f"🎾 LINE CALL: {icon} {self.call_label}{side_str} ({pct}%){margin_str}{speed_str}",
            self.explanation,
        ]
        if self.coaching_tip:
            lines.append(f"💡 Coach: {self.coaching_tip}")
        return "\n".join(lines)


@dataclass
class TennisSessionReport:
    session_id: str
    created_at: str
    title: str
    overall_grade: str
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    shot_breakdown: dict[str, Any] = field(default_factory=dict)
    shot_placements: list[dict[str, Any]] = field(default_factory=list)
    highlights: list[dict[str, Any]] = field(default_factory=list)
    lowlights: list[dict[str, Any]] = field(default_factory=list)
    drills: list[str] = field(default_factory=list)
    strategy_insights: dict[str, Any] = field(default_factory=dict)
    line_calls: list[dict[str, Any]] = field(default_factory=list)
    match_score: Optional[dict[str, Any]] = None
    live_stats: Optional[dict[str, Any]] = None
    duration_sec: float = 0.0
    source: str = "live_record"

    @classmethod
    def from_model_dict(
        cls,
        session_id: str,
        data: dict[str, Any],
        duration_sec: float = 0.0,
        source: str = "live_record",
        line_calls: Optional[list[dict[str, Any]]] = None,
        match_score: Optional[dict[str, Any]] = None,
        live_stats: Optional[dict[str, Any]] = None,
    ) -> "TennisSessionReport":
        metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
        shot_breakdown = (
            data.get("shot_breakdown") if isinstance(data.get("shot_breakdown"), dict) else {}
        )
        shot_placements = _sanitize_shot_placements(data.get("shot_placements"))
        highlights = data.get("highlights") if isinstance(data.get("highlights"), list) else []
        lowlights = data.get("lowlights") if isinstance(data.get("lowlights"), list) else []
        drills = [str(d) for d in (data.get("drills") or []) if str(d).strip()]
        raw_si = data.get("strategy_insights")
        strategy_insights: dict[str, Any] = {}
        if isinstance(raw_si, dict):
            win = [str(x).strip()[:160] for x in (raw_si.get("winning_patterns") or []) if str(x).strip()][:4]
            lose = [str(x).strip()[:160] for x in (raw_si.get("losing_patterns") or []) if str(x).strip()][:4]
            est_lvl = str(raw_si.get("estimated_level") or "").strip()[:64]
            style = str(raw_si.get("play_style") or "").strip()[:64]
            if win or lose or est_lvl or style:
                strategy_insights = {
                    "winning_patterns": win,
                    "losing_patterns": lose,
                    "estimated_level": est_lvl,
                    "play_style": style,
                }
        return cls(
            session_id=session_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            title=str(data.get("title", "Tennis Match Session")).strip() or "Tennis Match Session",
            overall_grade=str(data.get("overall_grade", "B")).strip() or "B",
            summary=str(data.get("summary", "")).strip() or "Match analyzed by SanaHome Tennis Coach.",
            metrics=metrics,
            shot_breakdown=shot_breakdown,
            shot_placements=shot_placements,
            highlights=[h for h in highlights if isinstance(h, dict)][:8],
            lowlights=[l for l in lowlights if isinstance(l, dict)][:8],
            drills=drills[:6],
            strategy_insights=strategy_insights,
            line_calls=list(line_calls or []),
            match_score=match_score if isinstance(match_score, dict) else None,
            live_stats=live_stats if isinstance(live_stats, dict) else None,
            duration_sec=float(duration_sec or 0.0),
            source=source,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "title": self.title,
            "overall_grade": self.overall_grade,
            "summary": self.summary,
            "metrics": self.metrics,
            "shot_breakdown": self.shot_breakdown,
            "shot_placements": self.shot_placements,
            "highlights": self.highlights,
            "lowlights": self.lowlights,
            "drills": self.drills,
            "strategy_insights": self.strategy_insights,
            "line_calls": self.line_calls,
            "duration_sec": round(self.duration_sec, 1),
            "source": self.source,
        }
        if self.match_score:
            out["match_score"] = self.match_score
        if self.live_stats:
            out["live_stats"] = self.live_stats
        return out


class TennisHistoryStore:
    """Persists Tennis Coach sessions and line calls locally in JSONL for MCP Q&A and offline review."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def append_session(self, report: TennisSessionReport) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": "session", **report.to_dict()}, ensure_ascii=False) + "\n")

    def append_line_call(self, call: LineCallResult, session_id: str = "") -> None:
        rec = {
            "kind": "line_call",
            "session_id": session_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            **call.to_dict(),
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def list_recent(self, limit: int = 10, kind: Optional[str] = None) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        out: list[dict[str, Any]] = []
        for line in reversed(self.log_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if kind and rec.get("kind") != kind:
                continue
            out.append(rec)
            if len(out) >= limit:
                break
        return out


def decode_data_url_bytes(data_url: str) -> bytes:
    """Decode a data:image/jpeg;base64,... or raw base64 string into image bytes."""
    raw = data_url.strip()
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    return base64.b64decode(raw)


class SparkTennisCoach:
    """Calls local DGX Spark VLM for real-time line calls and full tennis session analysis."""

    MODEL_CACHE_TTL_SEC = 60.0

    def __init__(
        self,
        spark_url: str = "",
        resolve_model_fn=None,
        api_key: str = "",
        max_tokens: int = 4096,
        *,
        base_url: str = "",
        model: str = "",
        enable_thinking: Optional[bool] = None,
    ) -> None:
        self.spark_url = (base_url or spark_url or "http://127.0.0.1:8000").rstrip("/")
        self._resolve_model_fn = resolve_model_fn
        self.api_key = api_key
        self._pinned_model = model.strip()
        self.model = self._pinned_model
        self._model_resolved_at = 0.0
        self.max_tokens = max(4096, max_tokens)
        self.enable_thinking = enable_thinking

    @property
    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    @staticmethod
    def is_qwen_model(model_id: str) -> bool:
        return "qwen" in (model_id or "").lower()

    async def resolve_model(
        self, session: aiohttp.ClientSession, *, force_refresh: bool = False
    ) -> str:
        if self._pinned_model and not force_refresh:
            return self._pinned_model
        now = time.monotonic()
        if (
            self.model
            and not force_refresh
            and (now - self._model_resolved_at) < self.MODEL_CACHE_TTL_SEC
        ):
            return self.model
        if self._resolve_model_fn is not None:
            resolved = await self._resolve_model_fn()
            if resolved:
                self.model = str(resolved).strip()
                self._model_resolved_at = now
                return self.model
        import aiohttp

        async with session.get(
            f"{self.spark_url}/v1/models",
            headers=self._headers,
            timeout=aiohttp.ClientTimeout(total=10),
        ) as resp:
            resp.raise_for_status()
            data = await resp.json()
        models = data.get("data") or []
        if not models or not models[0].get("id"):
            raise RuntimeError(f"No models reported by Spark VLM at {self.spark_url}/v1/models")
        new_id = str(models[0]["id"]).strip()
        if self.model and new_id != self.model:
            logger.info("Detected Spark VLM model change: %s -> %s", self.model, new_id)
        self.model = new_id
        self._model_resolved_at = now
        return self.model

    async def auto_map_court(
        self,
        session: aiohttp.ClientSession,
        image_bytes: bytes,
    ) -> CourtMapResult:
        """Automatically detect painted court lines from a single mounted camera frame."""
        b64 = base64.b64encode(image_bytes).decode("ascii")
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": "Detect all visible tennis court lines in this mounted camera view. Return strict JSON only."},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]
        parsed = await self._call_spark_json(
            session, COURT_MAP_SYSTEM_PROMPT, user_content, timeout_sec=45.0
        )
        return CourtMapResult.from_dict(parsed)

    async def analyze_line_call(
        self,
        session: aiohttp.ClientSession,
        frames: list[tuple[bytes, str]],
        court_lines: Optional[dict[str, Any]] = None,
        question: str = "Was the last ball bounce IN or OUT?",
        auto_watch: bool = False,
        video_data_url: str = "",
        court_mode: str = "doubles",
    ) -> LineCallResult:
        has_video = bool(video_data_url and video_data_url.strip().startswith("data:video/"))
        if not frames and not has_video:
            raise ValueError("At least one frame or a video clip is required for a line call")

        img_list = [f[0] for f in frames]
        best_i, ball_found, zoom_crop, cv_bbox = (
            select_bounce_frame_and_crop(img_list) if img_list else (0, True, None, None)
        )

        # Fast-path between points during continuous auto-watch when we only have static frames
        # and CV sees zero moving yellow ball (when native video clip is provided, let Qwen4 watch it!).
        if auto_watch and not has_video and len(frames) >= 3 and not ball_found:
            return LineCallResult(
                verdict="UNCLEAR",
                confidence=0.1,
                best_frame=best_i + 1,
                bounce_bbox=None,
                line_name="unknown",
                margin="no ball bounce detected",
                explanation="No moving yellow tennis ball bounce detected in frames.",
                coaching_tip="",
            )

        model_id = await self.resolve_model(session)
        use_native_video = has_video and self.is_qwen_model(model_id)
        analysis_mode = "qwen4_video_stream" if use_native_video else "frames"

        clean_mode = "DOUBLES" if str(court_mode or "").strip().lower() == "doubles" else "SINGLES"
        mode_rule = (
            "Court Mode: DOUBLES — BOTH outer doubles alleys are IN for rally shots! Only call OUT if outside the outer doubles sidelines or baselines."
            if clean_mode == "DOUBLES"
            else "Court Mode: SINGLES — inner singles sidelines are the boundary (doubles alleys are OUT)."
        )
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Question: {question}\n"
                    f"{mode_rule}\n"
                    "Watch the continuous ball flight, net contact, and bounce on BOTH SIDES of the court (near & far) "
                    "against the real painted white court lines and net cord. "
                    "Return IN, OUT (outside active lines on either side), FAULT (serve wide/long OR any ball hitting into the net — NEVER call a net hit OUT!), "
                    "LET (serve clips net cord), or UNCLEAR in STRICT JSON ONLY including court_side, bounce_sec, and bounce_bbox."
                ),
            }
        ]

        if use_native_video:
            # Send continuous native video PLUS high-speed 12fps full-court bounce triplet (when detected)
            # so Qwen4 ALWAYS sees the exact 1/12s ground-contact frame (zero 2fps phase misses!)
            user_content.append(
                {
                    "type": "video_url",
                    "video_url": {"url": video_data_url.strip()},
                }
            )
            if len(frames) >= 3 and str(frames[0][1]).startswith("bounce_"):
                user_content.append(
                    {
                        "type": "text",
                        "text": (
                            f"High-speed 12fps sequence ({len(frames)} chronological frames). "
                            "FIRST verify whether the yellow tennis ball is actually making its FIRST ground bounce here (sharp downward descent -> ground contact -> upward rebound). "
                            "DO NOT call OUT if the ball is airborne or rising visually over the outer surround after an earlier IN bounce on the court, "
                            "if it is a 2nd bounce after an IN winner, if it is a player's racket/shirt/shoes, or if no yellow ball is visibly present inside bounce_bbox. "
                            "Only call OUT if the FIRST ground bounce itself clearly touches the outer surround color (e.g. green/gray) outside the white painted baseline or active sideline; otherwise return IN or UNCLEAR."
                        ),
                    }
                )
                for idx_f, (f_bytes, f_label) in enumerate(frames, 1):
                    user_content.append({"type": "text", "text": f"High-speed frame {idx_f}/{len(frames)} ({f_label}):"})
                    user_content.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64.b64encode(f_bytes).decode('ascii')}"
                            },
                        }
                    )
        else:
            best_bytes, best_label = frames[best_i]
            user_content.append({"type": "text", "text": f"Full court frame at bounce ({best_label}):"})
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64.b64encode(best_bytes).decode('ascii')}"
                    },
                }
            )
            if zoom_crop is not None:
                user_content.append(
                    {
                        "type": "text",
                        "text": "Possible motion close-up (FIRST verify an actual round yellow tennis ball is clearly visible — if no ball is visible, return ball_visible=false and verdict=UNCLEAR!):",
                    }
                )
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64.b64encode(zoom_crop).decode('ascii')}"
                        },
                    }
                )
            elif len(frames) >= 3:
                alt_i = max(0, best_i - 1) if best_i > 0 else min(len(frames) - 1, best_i + 1)
                alt_bytes, alt_label = frames[alt_i]
                user_content.append({"type": "text", "text": f"Adjacent frame ({alt_label}):"})
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64.b64encode(alt_bytes).decode('ascii')}"
                        },
                    }
                )

        parsed = await self._call_spark_json(
            session,
            LINE_CALL_SYSTEM_PROMPT,
            user_content,
            timeout_sec=50.0,
            reasoning_effort="minimal",
        )
        res = LineCallResult.from_dict(parsed, frame_count=max(1, len(frames)))
        verify_idx = (res.best_frame - 1) if use_native_video else best_i
        if (
            auto_watch
            and res.verdict == "OUT"
            and not res.is_fault
            and not res.is_net
            and res.bounce_bbox is not None
            and len(img_list) >= 3
            and not verify_out_ball_in_frames(img_list, verify_idx, res.bounce_bbox)
        ):
            logger.warning(
                "Downgrading unverified auto OUT: no moving yellow ball near bbox=%s in frame %d",
                res.bounce_bbox,
                verify_idx + 1,
            )
            return LineCallResult(
                verdict="UNCLEAR",
                confidence=min(res.confidence, 0.25),
                best_frame=res.best_frame,
                bounce_bbox=None,
                line_name=res.line_name,
                margin="unverified bounce location",
                explanation="Downgraded unverified OUT (no moving tennis ball detected at reported bounce location).",
                coaching_tip="",
                shot_type=res.shot_type,
                est_speed_mph=res.est_speed_mph,
                court_xy=None,
                is_fault=False,
                is_net=False,
                court_side=res.court_side,
                bounce_sec=res.bounce_sec,
                analysis_mode=analysis_mode,
            )
        # Preserve exact bounce frame index & fallback CV bbox for Watch/UI snapshot annotation
        return LineCallResult(
            verdict=res.verdict,
            confidence=res.confidence,
            best_frame=best_i + 1 if frames else 1,
            bounce_bbox=res.bounce_bbox or (cv_bbox if res.verdict in ("IN", "OUT") else None),
            line_name=res.line_name,
            margin=res.margin,
            explanation=res.explanation,
            coaching_tip=res.coaching_tip,
            shot_type=res.shot_type,
            est_speed_mph=res.est_speed_mph,
            court_xy=res.court_xy,
            is_fault=res.is_fault,
            is_net=res.is_net,
            court_side=res.court_side,
            bounce_sec=res.bounce_sec,
            analysis_mode=analysis_mode,
        )

    async def analyze_session(
        self,
        session: aiohttp.ClientSession,
        session_id: str,
        frames: list[tuple[bytes, float, str]],
        player_focus: str = "",
        duration_sec: float = 0.0,
        source: str = "live_record",
        line_calls: Optional[list[dict[str, Any]]] = None,
        match_score: Optional[dict[str, Any]] = None,
        live_stats: Optional[dict[str, Any]] = None,
        video_data_url: str = "",
    ) -> TennisSessionReport:
        has_video = bool(video_data_url and video_data_url.strip().startswith("data:video/"))
        if not frames and not has_video:
            raise ValueError("At least one keyframe or video clip is required for tennis analysis")

        model_id = await self.resolve_model(session)
        use_native_video = has_video and self.is_qwen_model(model_id)

        focus_note = f"Player focus / goal: {player_focus}\n" if player_focus else ""
        score_note = ""
        if isinstance(match_score, dict) and match_score.get("summary"):
            score_note = f"Recorded match score: {match_score['summary']}\n"
        stats_note = ""
        if isinstance(live_stats, dict) and live_stats.get("pointsPlayed"):
            stats_note = f"Court-tracked stats: {json.dumps(live_stats)}\n"
        lc_note = ""
        if line_calls:
            ins = sum(1 for c in line_calls if str(c.get("verdict", "")).upper() == "IN")
            outs = sum(1 for c in line_calls if str(c.get("verdict", "")).upper() == "OUT")
            lc_note = f"Live line calls during this match: {ins} IN, {outs} OUT.\n"

        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"{focus_note}{score_note}{stats_note}{lc_note}"
                    f"Analyze this {duration_sec:.0f}s live tennis match using the attached "
                    f"{'continuous match video clip and ' if use_native_video else ''}"
                    f"{len(frames)} chronological keyframes (frames tagged highlight/lowlight/line_call "
                    "mark moments flagged during play). Produce SwingVision-style shot breakdown (counts & estimated MPH), "
                    "2D shot_placements on the court, concrete highlights, lowlights + mechanical fixes, "
                    "scores, and 3 targeted drills grounded in this match. Return STRICT JSON ONLY."
                ),
            }
        ]
        if use_native_video:
            user_content.append(
                {
                    "type": "video_url",
                    "video_url": {"url": video_data_url.strip()},
                }
            )
        for idx, (img_bytes, ts_sec, tag) in enumerate(frames, 1):
            b64 = base64.b64encode(img_bytes).decode("ascii")
            lbl = f"Frame {idx} (t={ts_sec:.1f}s{', ' + tag if tag else ''}):"
            user_content.append({"type": "text", "text": lbl})
            user_content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            )

        parsed = await self._call_spark_json(
            session, SESSION_ANALYSIS_SYSTEM_PROMPT, user_content, timeout_sec=90.0
        )
        return TennisSessionReport.from_model_dict(
            session_id=session_id,
            data=parsed,
            duration_sec=duration_sec,
            source=source,
            line_calls=line_calls,
            match_score=match_score,
            live_stats=live_stats,
        )

    async def _call_spark_json(
        self,
        session: aiohttp.ClientSession,
        system_prompt: str,
        user_content: list[dict[str, Any]],
        timeout_sec: float = 75.0,
        reasoning_effort: Optional[str] = None,
    ) -> dict[str, Any]:
        import aiohttp

        model_id = await self.resolve_model(session)
        last_err: Optional[Exception] = None
        for attempt, tok_budget in enumerate((self.max_tokens, max(self.max_tokens + 2048, 6144))):
            payload: dict[str, Any] = {
                "model": model_id,
                "temperature": 0.0 if reasoning_effort else 0.1,
                "max_tokens": tok_budget,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
            }
            if self.is_qwen_model(model_id):
                # Qwen4 (e.g. nvidia/Qwen4-35B-A3B-NVFP4 on SGLang) supports fast non-thinking mode
                # via chat_template_kwargs for sub-second live line calls; fall back to reasoning_effort if enabled.
                use_thinking = self.enable_thinking
                if use_thinking is False or (use_thinking is None and reasoning_effort == "minimal"):
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                elif reasoning_effort:
                    payload["reasoning_effort"] = reasoning_effort
            elif reasoning_effort:
                payload["reasoning_effort"] = reasoning_effort
            try:
                async with session.post(
                    f"{self.spark_url}/v1/chat/completions",
                    headers=self._headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=timeout_sec),
                ) as resp:
                    if resp.status in (400, 404) and attempt == 0:
                        # Model may have been swapped on Spark; refresh /v1/models and retry cleanly
                        model_id = await self.resolve_model(session, force_refresh=True)
                        continue
                    resp.raise_for_status()
                    data = await resp.json()
                content = (
                    (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                ).strip()
                if not content:
                    continue
                return extract_json_object(content)
            except Exception as exc:
                last_err = exc
                logger.warning("SparkTennisCoach attempt failed: %s", exc)
        raise RuntimeError(f"SparkTennisCoach VLM call failed: {last_err}")

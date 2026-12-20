"""Self-contained JSON extraction & Pillow annotation helpers for LineJudge."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import logging
import re
from typing import Any, Iterable, Optional

logger = logging.getLogger("linejudge.imaging")


@dataclass(frozen=True)
class DetectionBox:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # normalized 0..1000 [x1, y1, x2, y2]

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["DetectionBox"]:
        if not isinstance(raw, dict):
            return None
        label = str(raw.get("label", "")).strip()
        box = raw.get("bbox")
        if not label or not isinstance(box, (list, tuple)) or len(box) != 4:
            return None
        try:
            x1, y1, x2, y2 = (max(0, min(1000, int(round(float(v))))) for v in box)
        except (TypeError, ValueError):
            return None
        if x2 <= x1 or y2 <= y1:
            return None
        try:
            conf = max(0.0, min(1.0, float(raw.get("confidence", 0.0))))
        except (TypeError, ValueError):
            conf = 0.0
        return cls(label=label, confidence=conf, bbox=(x1, y1, x2, y2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "bbox": list(self.bbox),
        }


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON object from VLM response, handling code fences or prose wrappers."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty model response")
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(text[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not extract JSON object from model output: {text[:160]}")


def _scale_bbox_to_pixels(
    bbox: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    px1 = max(0, min(width - 1, int(round(x1 * width / 1000.0))))
    py1 = max(0, min(height - 1, int(round(y1 * height / 1000.0))))
    px2 = max(px1 + 1, min(width - 1, int(round(x2 * width / 1000.0))))
    py2 = max(py1 + 1, min(height - 1, int(round(y2 * height / 1000.0))))
    return px1, py1, px2, py2


def _load_font(size: int):
    from PIL import ImageFont

    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_bounding_boxes(
    image_bytes: bytes,
    detections: Iterable[DetectionBox],
    output_format: str = "JPEG",
) -> bytes:
    """Draw bounce callout boxes (green for IN, red for OUT, amber for UNCLEAR)."""
    det_list = list(detections)
    if not det_list:
        return image_bytes
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return image_bytes
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return image_bytes

    w, h = img.size
    draw = ImageDraw.Draw(img)
    stroke = max(2, int(round(min(w, h) / 240.0)))
    font_size = max(11, int(round(min(w, h) / 44.0)))
    font = _load_font(font_size)

    for det in det_list:
        lbl = det.label.lower()
        if "in" in lbl and "out" not in lbl and "fault" not in lbl:
            color = (34, 197, 94)
        elif "out" in lbl or "fault" in lbl:
            color = (239, 68, 68)
        else:
            color = (245, 158, 11)
        px1, py1, px2, py2 = _scale_bbox_to_pixels(det.bbox, w, h)
        draw.rectangle(
            [max(0, px1 - 1), max(0, py1 - 1), min(w - 1, px2 + 1), min(h - 1, py2 + 1)],
            outline=(10, 12, 16),
            width=stroke + 2,
        )
        draw.rectangle([px1, py1, px2, py2], outline=color, width=stroke)
        tag = f"{det.label.upper()} {int(round(det.confidence * 100))}%" if det.confidence > 0 else det.label.upper()
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad_x, pad_y = max(4, font_size // 3), max(2, font_size // 5)
        pill_x1 = max(0, min(w - (tw + pad_x * 2), px1))
        pill_y1 = max(0, py1 - th - pad_y * 2 - 2)
        draw.rectangle([pill_x1, pill_y1, pill_x1 + tw + pad_x * 2, pill_y1 + th + pad_y * 2], fill=color)
        draw.text((pill_x1 + pad_x, pill_y1 + pad_y - tb[1]), tag, fill=(255, 255, 255), font=font)

    buf = io.BytesIO()
    fmt = "PNG" if output_format.upper() == "PNG" else "JPEG"
    img.save(buf, format=fmt, quality=90) if fmt == "JPEG" else img.save(buf, format=fmt)
    return buf.getvalue()


def make_web_thumbnail_data_url(
    image_bytes: bytes,
    max_width: int = 480,
    max_bytes: int = 65_000,
) -> Optional[str]:
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        if img.width > max_width:
            new_h = max(2, int(round(img.height * (max_width / img.width))))
            img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
        for q in (78, 65, 52, 42):
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q, optimize=True)
            data = buf.getvalue()
            if len(data) <= max_bytes:
                return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        return None
    except Exception:
        return None

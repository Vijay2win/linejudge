"""Unit tests for LineJudge SparkTennisCoach, bounce selection, watch formatting, and history store."""

import base64
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imaging import DetectionBox, extract_json_object
from tennis_coach import (
    CourtMapResult,
    LineCallResult,
    TennisHistoryStore,
    TennisSessionReport,
    decode_data_url_bytes,
    select_bounce_frame_and_crop,
)


def test_line_call_result_parsing_and_watch_format():
    lc = LineCallResult.from_dict(
        {
            "verdict": "in",
            "confidence": 0.91,
            "best_frame": 4,
            "bounce_bbox": [410, 710, 445, 748],
            "line_name": "baseline",
            "margin": "~2 inches inside baseline",
            "explanation": "Ball clipped the inside edge of the baseline.",
            "coaching_tip": "Great depth on that topspin forehand.",
        },
        frame_count=8,
    )
    assert lc.verdict == "IN"
    assert lc.best_frame == 4
    assert lc.bounce_bbox == (410, 710, 445, 748)
    assert len(lc.to_detection_boxes()) == 1
    msg = lc.format_watch_message()
    assert "IN (91%)" in msg
    assert "Great depth" in msg


def test_tennis_history_store_sessions_and_line_calls():
    with tempfile.TemporaryDirectory() as td:
        store = TennisHistoryStore(Path(td) / "tennis.jsonl")
        rep = TennisSessionReport.from_model_dict(
            session_id="ts_1",
            data={
                "title": "Morning Baseline Drill",
                "overall_grade": "A-",
                "summary": "Strong forehand depth; work on split-step timing.",
                "metrics": {"consistency_score": 84, "footwork_score": 76, "positioning_score": 82, "estimated_rallies": 14},
                "highlights": [{"timestamp_sec": 12.0, "frame_index": 2, "title": "Inside-out forehand", "note": "Clean rotation"}],
                "lowlights": [{"timestamp_sec": 35.0, "frame_index": 6, "title": "Late backhand", "note": "Contact behind hip", "fix": "Turn shoulders earlier"}],
                "drills": ["20 cross-court backhands focusing on early unit turn"],
            },
            duration_sec=120.0,
            source="live_record",
        )
        store.append_session(rep)
        lc = LineCallResult.from_dict({"verdict": "OUT", "confidence": 0.88, "explanation": "Wide by 3 inches."})
        store.append_line_call(lc, session_id="ts_1")

        all_items = store.list_recent(limit=10)
        assert len(all_items) == 2
        assert all_items[0]["kind"] == "line_call"
        assert all_items[1]["kind"] == "session"
        assert store.list_recent(kind="session")[0]["overall_grade"] == "A-"


def test_decode_data_url_bytes():
    raw = b"\xff\xd8\xff\xe0hello"
    uri = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
    assert decode_data_url_bytes(uri) == raw


def test_court_map_result_parsing_and_clamping():
    cm = CourtMapResult.from_dict(
        {
            "detected": True,
            "confidence": 0.92,
            "camera_view": "elevated_fence",
            "near_baseline": [[120, 780], [880, 785]],
            "left_sideline": [[260, 220], [120, 780]],
            "right_sideline": [[740, 220], [880, 785]],
            "setup_tip": "Court lines locked clearly.",
        }
    )
    assert cm.detected is True
    assert cm.near_baseline == [[120, 780], [880, 785]]
    assert cm.far_baseline is None

    empty = CourtMapResult.from_dict({"detected": True, "confidence": 0.4})
    assert empty.detected is False


def test_imaging_extract_json_and_detection_box():
    obj = extract_json_object('```json\n{"verdict": "IN", "confidence": 0.88}\n```')
    assert obj["verdict"] == "IN"
    box = DetectionBox(label="ball_in", confidence=0.88, bbox=(100, 200, 140, 240))
    assert box.to_dict()["bbox"] == [100, 200, 140, 240]


def test_swingvision_shot_analytics_and_court_heatmap_sanitization():
    lc = LineCallResult.from_dict(
        {
            "verdict": "in",
            "confidence": 0.91,
            "best_frame": 2,
            "line_name": "baseline",
            "shot_type": "forehand",
            "est_speed_mph": 74.6,
            "court_xy": [48, 112],
            "margin": "2 inches inside",
            "explanation": "Deep heavy topspin forehand clipped the baseline.",
        },
        frame_count=5,
    )
    assert lc.shot_type == "forehand"
    assert lc.est_speed_mph == 75
    assert lc.court_xy == [48, 100]  # clamped cleanly to 0..100
    assert "~75 mph" in lc.format_watch_message()

    rep = TennisSessionReport.from_model_dict(
        session_id="sv_match_1",
        data={
            "title": "Evening Singles Set",
            "overall_grade": "A-",
            "summary": "Deep cross-court forehands with solid first serve percentage.",
            "shot_breakdown": {"forehands": 18, "backhands": 11, "serves": 14, "avg_forehand_mph": 66},
            "shot_placements": [
                {"x": 120, "y": -5, "shot_type": "forehand", "outcome": "winner", "speed_mph": 200},
                {"x": 45, "y": 22, "shot_type": "serve", "outcome": "in", "speed_mph": 92},
            ],
        },
        duration_sec=1240,
        match_score={"summary": "ME vs OPP: 6-4", "sets_me": 1, "sets_opp": 0},
        live_stats={"firstServesIn": 10, "firstServesTotal": 14, "aces": 3, "pointsPlayed": 30},
    )
    d = rep.to_dict()
    assert d["shot_breakdown"]["avg_forehand_mph"] == 66
    assert d["shot_placements"][0] == {
        "x": 100,
        "y": 0,
        "shot_type": "forehand",
        "outcome": "winner",
        "speed_mph": 150,
    }
    assert d["match_score"]["summary"] == "ME vs OPP: 6-4"
    assert d["live_stats"]["aces"] == 3


def test_court_xy_normalizes_unit_floats_from_vlm():
    # Inkling-2-Mini frequently outputs 0.0..1.0 normalized coords on CalTennis frames
    lc = LineCallResult.from_dict(
        {
            "verdict": "OUT",
            "confidence": 0.85,
            "court_xy": [0.496, 0.665],
            "explanation": "Past the painted white baseline.",
        }
    )
    assert lc.court_xy == [50, 66]


def test_select_bounce_frame_and_crop_pins_exact_apex_and_skips_idle():
    # Edge cases work even without Pillow installed on host dev Mac
    assert select_bounce_frame_and_crop([]) == (0, False, None, None)
    assert select_bounce_frame_and_crop([b"single"]) == (0, True, None, None)

    try:
        import io
        from PIL import Image, ImageDraw
    except ImportError:
        return

    def make_court_frame(ball_xy=None):
        im = Image.new("RGB", (320, 180), (195, 78, 48))  # clay/orange court
        draw = ImageDraw.Draw(im)
        # Painted white baseline & gray outer surround
        draw.rectangle([0, 0, 320, 62], fill=(105, 112, 118))
        draw.line([(10, 62), (310, 62)], fill=(255, 255, 255), width=3)
        if ball_xy is not None:
            bx, by = ball_xy
            draw.ellipse([bx - 5, by - 5, bx + 5, by + 5], fill=(225, 235, 45))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    # Trajectory: approaching (y=58) -> bounce apex (y=110 at idx 2) -> rebound (y=80)
    rally_frames = [
        make_court_frame((120, 58)),
        make_court_frame((140, 82)),
        make_court_frame((160, 110)),
        make_court_frame((180, 80)),
        make_court_frame((200, 56)),
    ]
    best_i, found, crop, bbox = select_bounce_frame_and_crop(rally_frames)
    assert found is True
    assert best_i == 2
    assert crop is not None and len(crop) > 500
    assert bbox is not None and 420 <= bbox[0] <= 520

    # Idle frames (no moving yellow ball) -> ball_found is False so auto_watch skips GPU
    idle_frames = [make_court_frame(None) for _ in range(4)]
    _, idle_found, idle_crop, idle_bbox = select_bounce_frame_and_crop(idle_frames)
    assert idle_found is False
    assert idle_crop is None
    assert idle_bbox is None

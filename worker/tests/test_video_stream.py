"""Unit tests for Qwen4 native video_stream helpers."""

import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from video_stream import (
    StreamArchiveManager,
    _sanitize_url_for_meta,
    _summarize_line_calls_for_meta,
    decode_video_data_url,
    encode_video_data_url,
)


def test_video_data_url_roundtrip_mp4_and_webm():
    sample = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    uri = encode_video_data_url(sample, "video/mp4")
    assert uri.startswith("data:video/mp4;base64,")
    raw, ext = decode_video_data_url(uri)
    assert raw == sample
    assert ext == "mp4"

    webm_uri = encode_video_data_url(b"\x1a\x45\xdf\xa3webm", "video/webm;codecs=vp8")
    raw2, ext2 = decode_video_data_url(webm_uri)
    assert raw2 == b"\x1a\x45\xdf\xa3webm"
    assert ext2 == "webm"


def test_sanitize_url_and_summarize_line_calls():
    clean = _sanitize_url_for_meta("https://user:pass@cam.example.com:8443/live/court1.m3u8?token=secret#frag")
    assert clean == "https://cam.example.com:8443/live/court1.m3u8"
    assert "pass" not in clean and "secret" not in clean and "token" not in clean

    slim = _summarize_line_calls_for_meta(
        [
            {
                "verdict": "OUT",
                "call_label": "OUT",
                "confidence": 0.94,
                "court_xy": [104, 22],
                "bounce_bbox": [400, 600, 420, 620],
                "timestamp_sec": 12.5,
                "key_frame_data_url": "data:image/jpeg;base64,HUGE",
                "out_sequence": [{"image_data_url": "data:image/jpeg;base64,HUGE2"}],
                "snapshot_data_url": "data:image/jpeg;base64,HUGE3",
            }
        ]
    )
    assert len(slim) == 1
    assert slim[0]["verdict"] == "OUT"
    assert slim[0]["court_xy"] == [104, 22]
    assert slim[0]["bounce_bbox"] == [400, 600, 420, 620]
    assert slim[0]["timestamp_sec"] == 12.5
    assert "key_frame_data_url" not in slim[0]
    assert "out_sequence" not in slim[0]
    assert "snapshot_data_url" not in slim[0]


def test_stream_archive_manager_list_and_find_for_session():
    with tempfile.TemporaryDirectory() as td:
        rec_dir = Path(td)
        mgr = StreamArchiveManager(rec_dir, host_recordings_dir="/host/recs")

        f_old = rec_dir / "20261224_010000_sess_a.mp4"
        f_old.write_bytes(b"a" * 1024)
        (rec_dir / "20261224_010000_sess_a.meta.json").write_text(
            json.dumps(
                {
                    "recording_id": "20261224_010000_sess_a",
                    "session_id": "sess_a",
                    "filename": f_old.name,
                    "host_path": f"/host/recs/{f_old.name}",
                    "status": "saved",
                    "duration_sec": 42.5,
                    "line_call_count": 3,
                }
            ),
            encoding="utf-8",
        )

        f_new = rec_dir / "20261224_020000_sess_b.mp4"
        f_new.write_bytes(b"b" * 2048)

        import os
        os.utime(f_old, (1000, 1000))
        os.utime(f_new, (2000, 2000))

        items = mgr.list_archives(limit=10)
        assert len(items) == 2
        assert items[0]["filename"] == f_new.name
        assert items[0]["size_bytes"] == 2048
        assert items[0]["status"] == "saved"
        assert items[1]["filename"] == f_old.name
        assert items[1]["size_bytes"] == 1024
        assert items[1]["duration_sec"] == 42.5
        assert items[1]["line_call_count"] == 3

        found = mgr.find_for_session("sess_a")
        assert found is not None and found["filename"] == f_old.name
        assert mgr.find_for_session("missing") is None

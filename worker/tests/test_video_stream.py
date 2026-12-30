"""Unit tests for Qwen4 native video_stream helpers."""

import asyncio
import base64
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


def test_stream_archive_manager_upload_chunk_idempotency_and_finalize():
    with tempfile.TemporaryDirectory() as td:
        rec_dir = Path(td)
        mgr = StreamArchiveManager(rec_dir, host_recordings_dir="/host/recs")

        c0 = b"PART0_DATA_"
        c1 = b"PART1_DATA"
        r0 = mgr.append_upload_chunk(
            recording_id="20261224_120000_live_1",
            session_id="live_1",
            chunk_index=0,
            data_b64=base64.b64encode(c0).decode("ascii"),
            mime_type="video/mp4",
            court_mode="doubles",
            title="Live Test",
        )
        assert r0["ok"] is True and r0["size_bytes"] == len(c0)

        # Duplicate chunk 0 must be ignored idempotently
        r0_dup = mgr.append_upload_chunk(
            recording_id="20261224_120000_live_1",
            session_id="live_1",
            chunk_index=0,
            data_b64=base64.b64encode(c0).decode("ascii"),
            mime_type="video/mp4",
        )
        assert r0_dup["duplicate"] is True and r0_dup["size_bytes"] == len(c0)

        r1 = mgr.append_upload_chunk(
            recording_id="20261224_120000_live_1",
            session_id="live_1",
            chunk_index=1,
            data_b64=base64.b64encode(c1).decode("ascii"),
            mime_type="video/mp4",
        )
        assert r1["size_bytes"] == len(c0) + len(c1)

        # Temp .raw.mp4 must never appear in list_archives()
        (rec_dir / "20261224_120000_live_1.raw.mp4").exists()
        assert mgr.list_archives() == []

        fin = asyncio.run(
            mgr.finalize_upload(
                recording_id="20261224_120000_live_1",
                session_id="live_1",
                line_calls=[
                    {
                        "verdict": "OUT",
                        "timestamp_sec": 1.2,
                        "key_frame_data_url": "data:image/jpeg;base64,STRIP_ME",
                    }
                ],
            )
        )
        assert fin["ok"] is True
        assert fin["status"] == "saved"
        assert fin["size_bytes"] == len(c0) + len(c1)
        assert fin["line_call_count"] == 1
        out_mp4 = rec_dir / "20261224_120000_live_1.mp4"
        assert out_mp4.read_bytes() == c0 + c1
        meta = json.loads((rec_dir / "20261224_120000_live_1.meta.json").read_text(encoding="utf-8"))
        assert meta["source_kind"] == "live_camera"
        assert "STRIP_ME" not in json.dumps(meta)
        items = mgr.list_archives()
        assert len(items) == 1 and items[0]["source_kind"] == "live_camera"


def test_stream_archive_prepare_and_fetch_chunks():
    with tempfile.TemporaryDirectory() as td:
        rec_dir = Path(td)
        mgr = StreamArchiveManager(rec_dir, host_recordings_dir="/host/recs")
        payload = bytes(range(256)) * 3600  # ~921 KB -> 3 chunks @ 400 KB
        mp4 = rec_dir / "20261224_130000_rp_test.mp4"
        mp4.write_bytes(payload)
        (rec_dir / "20261224_130000_rp_test.meta.json").write_text(
            json.dumps(
                {
                    "recording_id": "20261224_130000_rp_test",
                    "session_id": "rp_test",
                    "filename": mp4.name,
                    "status": "saved",
                }
            ),
            encoding="utf-8",
        )
        prep = asyncio.run(mgr.prepare_replay(recording_id="20261224_130000_rp_test", mode="full"))
        assert prep["ok"] is True
        assert prep["total_chunks"] == 3
        reassembled = bytearray()
        for i in range(prep["total_chunks"]):
            ch = mgr.fetch_replay_chunk(transfer_id=prep["transfer_id"], chunk_index=i)
            assert ch["ok"] is True and ch["chunk_index"] == i
            reassembled.extend(base64.b64decode(ch["data_b64"]))
        assert bytes(reassembled) == payload
        # Cleanup temp replay file created by test
        temp_p = mgr._replays.get(prep["transfer_id"], {}).get("path")
        if temp_p and temp_p.exists():
            temp_p.unlink()


def test_stream_archive_update_storage_and_delete():
    with tempfile.TemporaryDirectory() as td:
        rec_dir = Path(td)
        mgr = StreamArchiveManager(rec_dir, host_recordings_dir="/host/recs")
        mp4 = rec_dir / "20261224_140000_mgmt.mp4"
        mp4.write_bytes(b"X" * 4096)
        (rec_dir / "20261224_140000_mgmt.meta.json").write_text(
            json.dumps(
                {
                    "recording_id": "20261224_140000_mgmt",
                    "session_id": "mgmt_sess",
                    "filename": mp4.name,
                    "status": "saved",
                    "source_kind": "remote_stream",
                }
            ),
            encoding="utf-8",
        )
        stats = mgr.storage_stats()
        assert stats["total_files"] == 1
        assert stats["masters_bytes"] == 4096
        assert stats["total_bytes"] >= 4096
        assert stats["disk_free_bytes"] > 0

        upd = mgr.update_archive(
            recording_id="20261224_140000_mgmt",
            title="Club Doubles Final",
            starred=True,
            notes="Great cross-court backhands",
            tags=["doubles", "night"],
            highlights=[
                {
                    "timestamp_sec": 12.5,
                    "title": "Passing shot",
                    "note": "Clean winner",
                    "thumbnail_data_url": "data:image/jpeg;base64,STRIP_ME",
                }
            ],
            rally_annotations=[
                {
                    "id": "r_test_1",
                    "start_sec": 48.4,
                    "end_sec": 58.3,
                    "court_mode": "doubles",
                    "server_side": "near",
                    "serve_number": 1,
                    "serve_box": "unknown",
                    "outcome": "winner",
                    "by_side": "far",
                    "winner_side": "near",
                    "bounces": [{"ts_sec": 53.5, "side": "near", "call": "IN"}],
                    "notes": "Cross-court pass",
                },
                {"id": "bad_range", "start_sec": 10.0, "end_sec": 9.0, "outcome": "winner"},
            ],
        )
        assert upd["ok"] is True
        items = mgr.list_archives()
        assert len(items) == 1
        it = items[0]
        assert it["title"] == "Club Doubles Final"
        assert it["starred"] is True
        assert it["tags"] == ["doubles", "night"]
        assert it["highlight_count"] == 1
        assert it["rally_annotation_count"] == 1
        assert len(it["rally_annotations"]) == 1
        assert it["rally_annotations"][0]["outcome"] == "winner"
        assert it["rally_annotations"][0]["bounces"] == [{"ts_sec": 53.5, "side": "near", "call": "IN"}]
        meta_raw = (rec_dir / "20261224_140000_mgmt.meta.json").read_text(encoding="utf-8")
        assert "STRIP_ME" not in meta_raw

        dele = asyncio.run(mgr.delete_archive(recording_id="20261224_140000_mgmt"))
        assert dele["ok"] is True and dele["freed_bytes"] >= 4096
        assert mgr.list_archives() == []


def test_stream_archive_thumbnail_data_url_and_cleanup():
    with tempfile.TemporaryDirectory() as td:
        rec_dir = Path(td)
        mgr = StreamArchiveManager(rec_dir, host_recordings_dir="/host/recs")
        mp4 = rec_dir / "20261224_150000_thumb.mp4"
        mp4.write_bytes(b"M" * 2048)
        thumb = mp4.with_suffix(".thumb.jpg")
        jpeg_bytes = b"\xff\xd8\xff\xe0" + b"J" * 128 + b"\xff\xd9"
        thumb.write_bytes(jpeg_bytes)
        (rec_dir / "20261224_150000_thumb.meta.json").write_text(
            json.dumps(
                {
                    "recording_id": "20261224_150000_thumb",
                    "session_id": "thumb_sess",
                    "filename": mp4.name,
                    "status": "saved",
                }
            ),
            encoding="utf-8",
        )
        items = mgr.list_archives()
        assert len(items) == 1
        expected = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")
        assert items[0]["thumbnail_data_url"] == expected

        dele = asyncio.run(mgr.delete_archive(recording_id="20261224_150000_thumb"))
        assert dele["ok"] is True
        assert not thumb.exists()


def test_storage_policy_clamps_hard_200gb_cap():
    with tempfile.TemporaryDirectory() as td:
        rec_dir = Path(td) / "recs"
        tr_dir = Path(td) / "train"
        mgr = StreamArchiveManager(rec_dir, host_recordings_dir="/host/recs", training_dir=tr_dir)

        default_pol = mgr.get_storage_policy()
        assert default_pol["max_storage_gb"] == 200.0
        assert default_pol["hard_max_cap_gb"] == 200.0
        assert default_pol["auto_transcode_proxy"] is True
        assert default_pol["auto_harvest_training"] is True

        # Trying to exceed 200 GB MUST clamp strictly to 200.0 GB
        upd = mgr.update_storage_policy(
            max_storage_gb=500.0,
            max_training_gb=250.0,
            auto_transcode_proxy=False,
            auto_harvest_training=True,
            protect_starred=True,
        )
        assert upd["max_storage_gb"] == 200.0
        assert upd["max_training_gb"] <= 100.0
        assert upd["auto_transcode_proxy"] is False

        # Reload from disk
        mgr2 = StreamArchiveManager(rec_dir, host_recordings_dir="/host/recs", training_dir=tr_dir)
        assert mgr2.get_storage_policy()["max_storage_gb"] == 200.0
        assert mgr2.get_storage_policy()["auto_transcode_proxy"] is False


def test_enforce_storage_cap_eviction_order_and_protections():
    import os
    with tempfile.TemporaryDirectory() as td:
        rec_dir = Path(td) / "recs"
        tr_dir = Path(td) / "train"
        rec_dir.mkdir(parents=True)
        tr_dir.mkdir(parents=True)
        mgr = StreamArchiveManager(rec_dir, host_recordings_dir="/host/recs", training_dir=tr_dir)
        # Set tight cap for unit test via policy file directly (< 10 GB normally clamped, test with monkeypatch)
        mgr.update_storage_policy(max_storage_gb=10.0, max_training_gb=2.0, protect_starred=True)

        # Create 3 fake recordings: old unstarred, starred, and protected
        def mk_rec(rid: str, size: int, mtime: int, starred: bool = False):
            mp4 = rec_dir / f"{rid}.mp4"
            mp4.write_bytes(b"M" * size)
            os.utime(mp4, (mtime, mtime))
            px = rec_dir / f"{rid}.proxy.mp4"
            px.write_bytes(b"P" * (size // 2))
            os.utime(px, (mtime, mtime))
            (rec_dir / f"{rid}.meta.json").write_text(
                json.dumps({"recording_id": rid, "session_id": rid, "starred": starred, "status": "saved"}),
                encoding="utf-8",
            )
            tr = tr_dir / rid
            tr.mkdir(parents=True, exist_ok=True)
            (tr / "manifest.json").write_text(json.dumps({"recording_id": rid}), encoding="utf-8")
            (tr / "blob.bin").write_bytes(b"T" * size)
            os.utime(tr, (mtime, mtime))

        mk_rec("20261201_000001_old_unstarred", 4096, 1000, starred=False)
        mk_rec("20261202_000001_starred", 4096, 2000, starred=True)
        mk_rec("20261224_164722_tennis_1798130841553", 4096, 500, starred=False)

        # Temporarily force cap_bytes tiny via monkeypatching _GIB on module to verify eviction order
        import video_stream as vs
        orig_gib = vs._GIB
        try:
            vs._GIB = 1000  # 10 GB -> 10000 bytes, 2 GB -> 2000 bytes
            res = mgr.enforce_storage_cap()
            assert res["ok"] is True
            assert res["freed_bytes"] > 0
            kinds = [e["kind"] for e in res["evicted_items"]]
            # Training harvest evicted first, then proxies, then unstarred master
            assert kinds[0] == "training_harvest"
            # Protected & starred masters MUST survive
            assert (rec_dir / "20261224_164722_tennis_1798130841553.mp4").exists()
            assert (rec_dir / "20261202_000001_starred.mp4").exists()
            # Unstarred old master or its proxy evicted
            assert not (rec_dir / "20261201_000001_old_unstarred.proxy.mp4").exists()
        finally:
            vs._GIB = orig_gib


def test_harvest_training_data_and_superlatives():
    with tempfile.TemporaryDirectory() as td:
        rec_dir = Path(td) / "recs"
        tr_dir = Path(td) / "train"
        rec_dir.mkdir(parents=True)
        mgr = StreamArchiveManager(rec_dir, host_recordings_dir="/host/recs", training_dir=tr_dir)

        rid = "20261229_120000_harvest_test"
        mp4 = rec_dir / f"{rid}.mp4"
        mp4.write_bytes(b"V" * 2048)
        (rec_dir / f"{rid}.meta.json").write_text(
            json.dumps(
                {
                    "recording_id": rid,
                    "session_id": "harvest_sess",
                    "title": "Evening Singles",
                    "court_mode": "singles",
                    "source_kind": "live_camera",
                    "status": "saved",
                    "duration_sec": 300.0,
                    "line_calls": [
                        {"verdict": "OUT", "timestamp_sec": 22.5, "est_speed_mph": 106},
                        {"verdict": "IN", "timestamp_sec": 45.0, "est_speed_mph": 74},
                    ],
                    "rally_annotations": [
                        {
                            "id": "r1",
                            "start_sec": 10.0,
                            "end_sec": 24.5,
                            "outcome": "winner",
                            "verified": True,
                            "bounces": [
                                {"ts_sec": 12.0, "side": "far", "call": "IN"},
                                {"ts_sec": 14.0, "side": "near", "call": "IN"},
                                {"ts_sec": 16.0, "side": "far", "call": "IN"},
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        # Call harvest (no ffmpeg needed for manifest/index/superlatives on Mac host)
        res = asyncio.run(mgr.harvest_training_data(recording_id=rid))
        assert res["ok"] is True
        sup = res["superlatives"]
        assert sup["longest_rally_sec"] == 14.5
        assert sup["longest_rally_shots"] == 3
        assert sup["longest_rally_start_sec"] == 10.0
        assert sup["fastest_shot_mph"] == 106

        # Global manifest & index JSONL built
        assert (tr_dir / rid / "manifest.json").exists()
        assert (tr_dir / "dataset_index.jsonl").exists()
        assert (tr_dir / "summary.json").exists()

        mf = mgr.get_training_manifest()
        assert mf["ok"] is True
        assert mf["summary"]["harvested_matches"] == 1
        assert mf["summary"]["total_rallies"] == 1
        assert mf["summary"]["verified_rallies"] == 1
        assert mf["summary"]["longest_rally_sec"] == 14.5
        assert mf["summary"]["fastest_shot_mph"] == 106

        # Check storage breakdown reports training + master bytes under 200 GB cap
        st = mgr.storage_stats()
        assert st["masters_bytes"] == 2048
        assert st["training_bytes"] > 0
        assert st["cap_bytes"] == 200 * 1024 * 1024 * 1024
        assert st["total_bytes"] >= st["masters_bytes"] + st["training_bytes"]

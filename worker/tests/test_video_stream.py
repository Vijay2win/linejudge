"""Unit tests for Qwen4 native video_stream helpers."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from video_stream import decode_video_data_url, encode_video_data_url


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

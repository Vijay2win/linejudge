"""Unit tests for LineJudge court video stream resolver (SSRF guard, RC4, IPCamLive & HTML parsing)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stream_resolver import (
    _parse_asmx_d_payload,
    detect_direct_stream_type,
    extract_embedded_media_candidates,
    parse_ipcamlive_html,
    rc4_encrypt_hex,
    validate_public_http_url,
)


def test_stream_resolver_ssrf_and_url_validation():
    assert (
        validate_public_http_url("https://www.scvcc.com/Default.aspx?p=dynamicmodule&pageid=306")
        == "https://www.scvcc.com/Default.aspx?p=dynamicmodule&pageid=306"
    )
    bad_urls = [
        "",
        "file:///etc/passwd",
        "ftp://example.com/stream.m3u8",
        "http://localhost:8096/health",
        "http://127.0.0.1:8000/v1/models",
        "http://10.0.0.6/stream.m3u8",
        "http://192.168.1.50/cam.mjpg",
        "http://169.254.169.254/latest/meta-data/",
        "http://spark.local/stream",
    ]
    for bad in bad_urls:
        try:
            validate_public_http_url(bad)
            raise AssertionError(f"Expected ValueError for {bad}")
        except ValueError:
            pass


def test_stream_resolver_direct_types_and_ipcamlive_parse():
    assert detect_direct_stream_type("https://cdn.example.com/court1/stream.m3u8?token=abc") == "hls"
    assert detect_direct_stream_type("https://cdn.example.com/clip.mp4") == "video"
    assert detect_direct_stream_type("https://cdn.example.com/cam.mjpeg") == "mjpeg"
    assert detect_direct_stream_type("https://www.scvcc.com/Default.aspx?pageid=306") is None

    sample_html = """
    <script>
      var alias = '5ca7b2391ca5e';
      var address = 'http://s109.ipcamlive.com/';
      var streamid = '6dlfj4ht2guux16fe';
    </script>
    """
    stream_url, snap_url = parse_ipcamlive_html(sample_html)
    assert stream_url == "https://s109.ipcamlive.com/streams/6dlfj4ht2guux16fe/stream.m3u8"
    assert snap_url == "https://s109.ipcamlive.com/streams/6dlfj4ht2guux16fe/snapshot.jpg"


def test_stream_resolver_html_extraction_and_rc4():
    page = """
    <html><head><title>Tennis Webcam</title></head><body>
      <iframe src="https://www.googletagmanager.com/ns.html?id=GTM-1"></iframe>
      <iframe width="1920px" height="1080px" src="https://g1.ipcamlive.com/player/player.php?alias=5ca7b2391ca5e&amp;autoplay=1"></iframe>
    </body></html>
    """
    cands = extract_embedded_media_candidates(page, "https://www.scvcc.com/Default.aspx")
    assert cands == ["https://g1.ipcamlive.com/player/player.php?alias=5ca7b2391ca5e&autoplay=1"]

    # Standard RC4 test vector: key="Key", plaintext="Plaintext" -> bbf316e8d940af0ad3
    assert rc4_encrypt_hex("Plaintext", "Key") == "bbf316e8d940af0ad3"

    # Clubessential ASMX payload parser
    parsed = _parse_asmx_d_payload({"d": "[{'key':'abc123','cip':'1.2.3.4'}]"})
    assert parsed["key"] == "abc123"
    assert parsed["cip"] == "1.2.3.4"

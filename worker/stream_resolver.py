"""Court video stream resolver for LineJudge Worker.

Resolves user-supplied court camera links into playable HLS/video streams:
- Direct HLS (`.m3u8`), MP4/WebM, or MJPEG URLs
- IPCamLive embed/player links (`ipcamlive.com/player/player.php?alias=...`)
- Authenticated member-portal pages (including Clubessential portals such as SCVCC)
  that embed an IPCamLive / HLS / HTML5 video court camera.

Security guarantees:
- Validates URLs against SSRF (public http/https hosts only; blocks loopback/private/link-local IPs).
- Never logs or persists user-supplied site passwords.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import html as html_lib
import ipaddress
import json
import logging
import re
import socket
from typing import Any, Optional
import urllib.parse

logger = logging.getLogger("linejudge.stream_resolver")

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class ResolvedStream:
    stream_url: str
    stream_type: str  # "hls" | "video" | "mjpeg"
    source_url: str
    embed_url: str = ""
    snapshot_url: str = ""
    page_title: str = ""
    single_court_note: str = "Remote court camera stream"

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_url": self.stream_url,
            "stream_type": self.stream_type,
            "source_url": self.source_url,
            "embed_url": self.embed_url,
            "snapshot_url": self.snapshot_url,
            "page_title": self.page_title,
            "single_court_note": self.single_court_note,
        }


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_http_url(raw_url: str, *, resolve_dns: bool = False) -> str:
    """Validate that raw_url is a public http/https URL (SSRF guard)."""
    url = (raw_url or "").strip()
    if not url:
        raise ValueError("Stream URL is required")
    if len(url) > 2048:
        raise ValueError("Stream URL is too long")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Stream URL must start with http:// or https://")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Stream URL must include a valid hostname")
    if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal", ".localhost")):
        raise ValueError("Local or internal hostnames are not allowed")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and _is_forbidden_ip(str(ip)):
        raise ValueError("Private or loopback IP addresses are not allowed")
    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            for info in infos:
                addr = info[4][0]
                if _is_forbidden_ip(addr):
                    raise ValueError("Resolved host points to a private or loopback IP")
        except socket.gaierror as exc:
            raise ValueError(f"Could not resolve hostname: {host}") from exc
    return url


def detect_direct_stream_type(url: str) -> Optional[str]:
    """Detect direct playable media URLs by path extension."""
    path = urllib.parse.urlparse(url).path.lower()
    if path.endswith(".m3u8"):
        return "hls"
    if path.endswith((".mp4", ".webm", ".mov", ".m4v")):
        return "video"
    if path.endswith((".mjpg", ".mjpeg")):
        return "mjpeg"
    return None


def rc4_encrypt_hex(plaintext: str, key: str) -> str:
    """Pure-Python RC4 hex encoder matching Clubessential login.js `$.rc4EncryptStr`."""
    data = plaintext.encode("utf-8")
    key_bytes = [ord(c) & 0xFF for c in key]
    if not key_bytes:
        raise ValueError("RC4 key cannot be empty")
    s = list(range(256))
    j = 0
    klen = len(key_bytes)
    for i in range(256):
        j = (j + s[i] + key_bytes[i % klen]) & 0xFF
        s[i], s[j] = s[j], s[i]
    i = 0
    j = 0
    out = bytearray(len(data))
    for idx, b in enumerate(data):
        i = (i + 1) & 0xFF
        j = (j + s[i]) & 0xFF
        s[i], s[j] = s[j], s[i]
        out[idx] = b ^ s[(s[i] + s[j]) & 0xFF]
    return out.hex()


def ce_urlencode(val: str) -> str:
    """Matches Clubessential `URLEncode()` (x-www-form-urlencoded with safe RFC2396 chars)."""
    return urllib.parse.quote_plus(val, safe="-_.!~*'()")


def parse_ipcamlive_html(page_html: str) -> tuple[Optional[str], Optional[str]]:
    """Extract (hls_stream_url, snapshot_url) from an IPCamLive player HTML page."""
    addr_m = re.search(r"var\s+address\s*=\s*['\"]([^'\"]+)['\"]", page_html, re.IGNORECASE)
    sid_m = re.search(r"var\s+streamid\s*=\s*['\"]([^'\"]+)['\"]", page_html, re.IGNORECASE)
    if not addr_m or not sid_m:
        return None, None
    addr = addr_m.group(1).strip().rstrip("/")
    sid = sid_m.group(1).strip().strip("/")
    if not addr or not sid:
        return None, None
    # Upgrade http -> https so modern HTTPS PWAs / iOS WKWebView can load without mixed content blocks
    if addr.lower().startswith("http://"):
        addr = "https://" + addr[7:]
    stream_url = f"{addr}/streams/{sid}/stream.m3u8"
    snapshot_url = f"{addr}/streams/{sid}/snapshot.jpg"
    return stream_url, snapshot_url


def extract_title(page_html: str) -> str:
    m = re.search(r"<title[^>]*>([\s\S]*?)</title>", page_html, re.IGNORECASE)
    if not m:
        return ""
    return re.sub(r"\s+", " ", html_lib.unescape(m.group(1))).strip()[:120]


def extract_embedded_media_candidates(page_html: str, base_url: str) -> list[str]:
    """Find iframe players, direct m3u8/mp4 URLs, and video sources in HTML."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        u = html_lib.unescape((raw or "").strip())
        if not u or u.startswith(("javascript:", "about:", "data:", "#")):
            return
        full = urllib.parse.urljoin(base_url, u)
        low = full.lower()
        if any(skip in low for skip in ("googletagmanager.com", "doubleclick.net", "google-analytics.com", "facebook.com")):
            return
        if full not in seen:
            seen.add(full)
            found.append(full)

    # 1. Explicit IPCamLive player links (highest priority)
    for m in re.finditer(r"https?://[^\s\"'<>]*ipcamlive\.com/player/player\.php[^\s\"'<>]*", page_html, re.IGNORECASE):
        _add(m.group(0))

    # 2. Direct HLS / video links anywhere in markup or inline scripts
    for m in re.finditer(r"https?://[^\s\"'<>]+\.(?:m3u8|mp4|webm|mjpg|mjpeg)(?:\?[^\s\"'<>]*)?", page_html, re.IGNORECASE):
        _add(m.group(0))

    # 3. <video src=...> and <source src=...>
    for m in re.finditer(r"<(?:video|source)\b[^>]*\bsrc\s*=\s*[\"']([^\"']+)[\"']", page_html, re.IGNORECASE):
        _add(m.group(1))

    # 4. <iframe src=...>
    for m in re.finditer(r"<iframe\b[^>]*\bsrc\s*=\s*[\"']([^\"']+)[\"']", page_html, re.IGNORECASE):
        _add(m.group(1))

    return found


def _looks_like_clubessential_login_needed(page_html: str) -> bool:
    low = page_html.lower()
    return (
        "p=home&e=6" in low
        or "net_advancedlogin" in low
        or "txtusername" in low
        or ("clubessential" in low and "window.location.href" in low)
    )


def _parse_asmx_d_payload(raw_json: dict[str, Any]) -> dict[str, Any]:
    """Parse ASP.NET ASMX `{ "d": "[{...}]" }` or `{ "d": "{...}" }` wrapper."""
    d_val = raw_json.get("d")
    if isinstance(d_val, str):
        s = d_val.strip()
        try:
            parsed = json.loads(s)
        except json.JSONDecodeError:
            # Handle single-quoted JS object literals returned by legacy Clubessential ASMX
            s_norm = re.sub(r"'([^']*)'", r'"\1"', s)
            parsed = json.loads(s_norm)
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            return parsed[0]
        if isinstance(parsed, dict):
            return parsed
    elif isinstance(d_val, list) and d_val and isinstance(d_val[0], dict):
        return d_val[0]
    elif isinstance(d_val, dict):
        return d_val
    return {}


async def _clubessential_login(
    session: Any,
    origin: str,
    username: str,
    password: str,
) -> None:
    """Authenticate an aiohttp ClientSession against a Clubessential Axis portal."""
    import aiohttp

    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    login_page_url = f"{origin}/default.aspx?p=home&E=6"
    async with session.get(login_page_url, headers=headers, timeout=aiohttp.ClientTimeout(total=20)) as resp:
        login_html = await resp.text(errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"Portal login page returned HTTP {resp.status}")

    asmx_base = f"{origin}/a_master/net/net_advancedlogin/login.asmx"
    ajax_headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Content-Type": "application/json; charset=utf-8",
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "X-Requested-With": "XMLHttpRequest",
        "Origin": origin,
        "Referer": login_page_url,
    }

    # Step 1: obtain one-time RC4 key & client IP token
    async with session.post(
        f"{asmx_base}/loginStep1",
        headers=ajax_headers,
        data=json.dumps({"lstep": 1}),
        timeout=aiohttp.ClientTimeout(total=15),
    ) as resp:
        if resp.status >= 400:
            raise RuntimeError(f"Portal login step 1 failed (HTTP {resp.status})")
        step1_raw = await resp.json(content_type=None)
    step1 = _parse_asmx_d_payload(step1_raw if isinstance(step1_raw, dict) else {})
    key = urllib.parse.unquote_plus(str(step1.get("key") or ""))
    cip = urllib.parse.unquote_plus(str(step1.get("cip") or ""))
    if not key:
        raise RuntimeError("Portal login step 1 did not return an encryption key")

    # Step 2: submit RC4-encrypted credentials (never logged)
    id_enc = ce_urlencode(rc4_encrypt_hex(username, key))
    pw_enc = ce_urlencode(rc4_encrypt_hex(password, key))
    cip_enc = ce_urlencode(rc4_encrypt_hex(cip, key))
    use_alt = "useAltL = '1'" in login_html or 'useAltL = "1"' in login_html
    step2_ep = "loginStep2Alt" if use_alt else "loginStep2"
    step2_body: dict[str, Any] = {
        "id": id_enc,
        "pw": pw_enc,
        "url": "",
        "cip": cip_enc,
        "rm": "0",
        "useRm": "0",
    }
    if use_alt:
        step2_body["key"] = ce_urlencode(key)

    async with session.post(
        f"{asmx_base}/{step2_ep}",
        headers=ajax_headers,
        data=json.dumps(step2_body),
        timeout=aiohttp.ClientTimeout(total=15),
    ) as resp:
        if resp.status >= 400:
            raise RuntimeError(f"Portal login step 2 failed (HTTP {resp.status})")
        step2_raw = await resp.json(content_type=None)
    step2 = _parse_asmx_d_payload(step2_raw if isinstance(step2_raw, dict) else {})
    token = urllib.parse.unquote_plus(str(step2.get("token") or "")).strip()
    if not token or token.lower() in ("invalid", "error", "0"):
        raise RuntimeError("Portal login rejected username or password")

    # Step 3: exchange sessionToken for authenticated ASP.NET cookies
    step3_url = (
        f"{origin}/default.aspx?login=true&sessionToken={ce_urlencode(token)}"
        f"&gotopage={ce_urlencode('p=MembersDefault')}"
    )
    async with session.get(step3_url, headers=headers, timeout=aiohttp.ClientTimeout(total=20)) as resp:
        await resp.read()
        if resp.status >= 400:
            raise RuntimeError(f"Portal login step 3 failed (HTTP {resp.status})")


async def _resolve_ipcamlive(
    session: Any,
    embed_url: str,
    source_url: str,
    page_title: str = "",
) -> ResolvedStream:
    import aiohttp

    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Referer": source_url,
        "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
    }
    async with session.get(embed_url, headers=headers, timeout=aiohttp.ClientTimeout(total=20)) as resp:
        if resp.status >= 400:
            raise RuntimeError(f"IPCamLive player returned HTTP {resp.status}")
        html_text = await resp.text(errors="replace")
    stream_url, snapshot_url = parse_ipcamlive_html(html_text)
    if not stream_url:
        raise RuntimeError("IPCamLive camera appears offline or did not expose an HLS stream")
    return ResolvedStream(
        stream_url=stream_url,
        stream_type="hls",
        source_url=source_url,
        embed_url=embed_url,
        snapshot_url=snapshot_url or "",
        page_title=page_title or "Court Webcam (IPCamLive)",
        single_court_note="Single-court remote webcam stream (1080p HLS)",
    )


async def resolve_court_stream(
    url: str,
    *,
    username: str = "",
    password: str = "",
    resolve_dns: bool = True,
) -> ResolvedStream:
    """Resolve a user-provided court URL (+ optional site login) to a playable stream URL."""
    import aiohttp

    clean_url = validate_public_http_url(url, resolve_dns=resolve_dns)
    direct_type = detect_direct_stream_type(clean_url)
    if direct_type:
        return ResolvedStream(
            stream_url=clean_url,
            stream_type=direct_type,
            source_url=clean_url,
            page_title="Direct Court Stream",
            single_court_note="Direct remote court video stream",
        )

    parsed = urllib.parse.urlparse(clean_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    cookie_jar = aiohttp.CookieJar(unsafe=False)
    timeout = aiohttp.ClientTimeout(total=25)
    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    async with aiohttp.ClientSession(cookie_jar=cookie_jar, timeout=timeout) as session:
        # Direct IPCamLive link pasted by user
        if "ipcamlive.com" in (parsed.hostname or "").lower():
            return await _resolve_ipcamlive(session, clean_url, clean_url)

        # Fetch target page first (or authenticate if Clubessential redirects to login)
        basic_auth = aiohttp.BasicAuth(username, password) if (username and password and "scvcc.com" not in (parsed.hostname or "").lower()) else None
        async with session.get(clean_url, headers=headers, auth=basic_auth) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "mpegurl" in ctype or "application/vnd.apple.mpegurl" in ctype:
                return ResolvedStream(
                    stream_url=str(resp.url),
                    stream_type="hls",
                    source_url=clean_url,
                    page_title="Court HLS Stream",
                )
            if ctype.startswith("video/"):
                return ResolvedStream(
                    stream_url=str(resp.url),
                    stream_type="video",
                    source_url=clean_url,
                    page_title="Court Video Stream",
                )
            if "multipart/x-mixed-replace" in ctype:
                return ResolvedStream(
                    stream_url=str(resp.url),
                    stream_type="mjpeg",
                    source_url=clean_url,
                    page_title="Court MJPEG Camera",
                )
            page_html = await resp.text(errors="replace")

        if _looks_like_clubessential_login_needed(page_html):
            if not (username and password):
                raise RuntimeError(
                    "This court link requires a site username and password. Enter your login in Court Link settings."
                )
            await _clubessential_login(session, origin, username, password)
            async with session.get(clean_url, headers=headers) as resp2:
                if resp2.status >= 400:
                    raise RuntimeError(f"Authenticated page fetch returned HTTP {resp2.status}")
                page_html = await resp2.text(errors="replace")
            if _looks_like_clubessential_login_needed(page_html):
                raise RuntimeError("Login succeeded partially, but the court page still required authentication.")

        title = extract_title(page_html)
        candidates = extract_embedded_media_candidates(page_html, clean_url)
        for cand in candidates:
            try:
                validate_public_http_url(cand, resolve_dns=resolve_dns)
            except ValueError:
                continue
            cand_type = detect_direct_stream_type(cand)
            if cand_type:
                return ResolvedStream(
                    stream_url=cand,
                    stream_type=cand_type,
                    source_url=clean_url,
                    page_title=title or "Court Stream",
                )
            if "ipcamlive.com" in (urllib.parse.urlparse(cand).hostname or "").lower():
                return await _resolve_ipcamlive(session, cand, clean_url, page_title=title)

        # Follow one level of embedded iframes if no direct stream was found yet
        for cand in candidates[:3]:
            try:
                validate_public_http_url(cand, resolve_dns=resolve_dns)
                async with session.get(cand, headers={**headers, "Referer": clean_url}) as iresp:
                    if iresp.status >= 400:
                        continue
                    ihtml = await iresp.text(errors="replace")
            except Exception:
                continue
            hls_u, snap_u = parse_ipcamlive_html(ihtml)
            if hls_u:
                return ResolvedStream(
                    stream_url=hls_u,
                    stream_type="hls",
                    source_url=clean_url,
                    embed_url=cand,
                    snapshot_url=snap_u or "",
                    page_title=title or "Court Stream",
                )
            for sub in extract_embedded_media_candidates(ihtml, cand):
                sub_type = detect_direct_stream_type(sub)
                if sub_type:
                    return ResolvedStream(
                        stream_url=sub,
                        stream_type=sub_type,
                        source_url=clean_url,
                        embed_url=cand,
                        page_title=title or "Court Stream",
                    )

        raise RuntimeError(
            "No playable video/HLS stream was found on that link. Paste a court webcam page, IPCamLive link, or direct .m3u8 URL."
        )

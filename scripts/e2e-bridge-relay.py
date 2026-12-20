#!/usr/bin/env python3
"""Local E2E bridge relay for LineJudge (Firestore Emulator <-> live DGX Spark VLM)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import signal
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

PROJECT_ID = os.environ.get("FIREBASE_PROJECT_ID", "demo-linejudge")
FS_BASE = f"http://127.0.0.1:8080/v1/projects/{PROJECT_ID}/databases/(default)/documents"
WORKER_URL = os.environ.get("E2E_WORKER_URL", "http://127.0.0.1:18096").rstrip("/")
RUNNING = True


def _stop(_sig, _frame) -> None:
    global RUNNING
    RUNNING = False


signal.signal(signal.SIGINT, _stop)
signal.signal(signal.SIGTERM, _stop)


def to_fs(val: Any) -> dict[str, Any]:
    if val is None:
        return {"nullValue": None}
    if isinstance(val, bool):
        return {"booleanValue": val}
    if isinstance(val, int):
        return {"integerValue": str(val)}
    if isinstance(val, float):
        return {"doubleValue": val}
    if isinstance(val, datetime):
        return {"timestampValue": val.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")}
    if isinstance(val, str):
        return {"stringValue": val}
    if isinstance(val, list):
        return {"arrayValue": {"values": [to_fs(v) for v in val]}}
    if isinstance(val, dict):
        return {"mapValue": {"fields": {str(k): to_fs(v) for k, v in val.items() if v is not None}}}
    return {"stringValue": str(val)}


def from_fs(node: dict[str, Any]) -> Any:
    if "nullValue" in node:
        return None
    if "booleanValue" in node:
        return bool(node["booleanValue"])
    if "integerValue" in node:
        return int(node["integerValue"])
    if "doubleValue" in node:
        return float(node["doubleValue"])
    if "timestampValue" in node:
        return node["timestampValue"]
    if "stringValue" in node:
        return node["stringValue"]
    if "arrayValue" in node:
        return [from_fs(v) for v in node["arrayValue"].get("values", [])]
    if "mapValue" in node:
        return {k: from_fs(v) for k, v in node["mapValue"].get("fields", {}).items()}
    return None


def fs_req(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": "Bearer owner"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{FS_BASE}/{path.lstrip('/')}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def fs_set(col: str, doc_id: str, data: dict[str, Any]) -> None:
    fs_req("PATCH", f"{col}/{urllib.parse.quote(doc_id, safe='')}", {"fields": {k: to_fs(v) for k, v in data.items() if v is not None}})


def fs_patch(col: str, doc_id: str, data: dict[str, Any]) -> None:
    keys = [k for k, v in data.items() if v is not None]
    mask = "&".join(f"updateMask.fieldPaths={urllib.parse.quote(k, safe='')}" for k in keys)
    fs_req("PATCH", f"{col}/{urllib.parse.quote(doc_id, safe='')}?{mask}", {"fields": {k: to_fs(data[k]) for k in keys}})


def fs_list(col: str) -> list[tuple[str, dict[str, Any]]]:
    try:
        res = fs_req("GET", f"{col}?pageSize=100")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return []
        raise
    out: list[tuple[str, dict[str, Any]]] = []
    for doc in res.get("documents") or []:
        did = str(doc.get("name", "")).rsplit("/", 1)[-1]
        out.append((did, {k: from_fs(v) for k, v in (doc.get("fields") or {}).items()}))
    return out


def post_json(url: str, payload: dict[str, Any], timeout: float = 110.0) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    fs_set(
        "bridge",
        "status",
        {"online": True, "worker_connected": True, "hostname": "spark", "version": "1.0.0-e2e", "apns_enabled": False, "last_seen": datetime.now(timezone.utc)},
    )
    print("[e2e-relay] READY", flush=True)
    while RUNNING:
        try:
            for did, data in fs_list("tennis_requests"):
                if data.get("status") != "pending":
                    continue
                kind = str(data.get("kind", ""))
                fs_patch("tennis_requests", did, {"status": "processing"})
                t0 = time.monotonic()
                if kind == "line_call":
                    res = post_json(f"{WORKER_URL}/tennis/line-call", {**data, "req_id": did, "notify_watch": False}, timeout=75.0)
                    dt_ms = int((time.monotonic() - t0) * 1000)
                    fs_patch("tennis_requests", did, {"status": "done", "result": res, "latency_ms": dt_ms, "video_data_url": "", "frames": []})
                    print(f"[e2e-relay] line_call {did} -> {res.get('verdict')} ({res.get('analysis_mode')}, {dt_ms}ms) {res.get('margin', '')}", flush=True)
                elif kind == "resolve_stream":
                    if data.get("stream_password"):
                        fs_patch("tennis_requests", did, {"stream_password": ""})
                    res = post_json(
                        f"{WORKER_URL}/tennis/resolve-stream",
                        {
                            "url": data.get("stream_url") or data.get("url") or "",
                            "username": data.get("stream_username") or "",
                            "password": data.get("stream_password") or "",
                        },
                        timeout=35.0,
                    )
                    fs_patch("tennis_requests", did, {"status": "done", "result": res, "latency_ms": int((time.monotonic() - t0) * 1000)})
                    print(f"[e2e-relay] resolve_stream {did} -> {res.get('stream_type')}", flush=True)
                elif kind == "analyze_session":
                    sid = str(data.get("session_id") or f"ts_{int(time.time())}")
                    res = post_json(f"{WORKER_URL}/tennis/analyze-session", {**data, "session_id": sid, "notify_telegram": False}, timeout=115.0)
                    report = res.get("report") or {}
                    fs_set("tennis_sessions", sid, {**report, "session_id": sid, "owner": data.get("requested_by", "player"), "created_at": datetime.now(timezone.utc)})
                    fs_patch("tennis_requests", did, {"status": "done", "session_id": sid, "report": report, "latency_ms": int((time.monotonic() - t0) * 1000)})
                    print(f"[e2e-relay] analyze_session {sid} -> grade={report.get('overall_grade')}", flush=True)
            for did, data in fs_list("chat_messages"):
                if data.get("status") != "pending":
                    continue
                fs_patch("chat_messages", did, {"status": "processing"})
                t0 = time.monotonic()
                res = post_json(f"{WORKER_URL}/chat", {"message": data.get("text", ""), "sender": data.get("requested_by", "player"), "history": []}, timeout=65.0)
                fs_patch("chat_messages", did, {"status": "answered", "reply": res.get("reply") or "Done.", "actions": res.get("actions") or [], "latency_ms": int((time.monotonic() - t0) * 1000)})
        except Exception as exc:
            print(f"[e2e-relay] error: {exc}", flush=True)
        time.sleep(0.5)
    return 0


if __name__ == "__main__":
    sys.exit(main())

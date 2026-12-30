"""Outbound Cloud Firestore <-> LineJudge DGX Spark Worker bridge.

Strictly outbound-only from `vijay@spark` (zero inbound router ports):
- Listens to Cloud Firestore `tennis_requests` (`line_call`, `analyze_session`, `auto_map_court`)
- Listens to `tennis_live_commands` (`frames_ready` from Apple Watch Telegram -> court phone)
- Listens to `chat_messages` (Tennis AI Coach chat synced with Telegram / Watch)
- Sends optional native iOS APNs push notifications when recorded match reports finish
- Writes bridge heartbeat to `bridge/status`
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import signal
import socket
import time
from typing import Any, Optional

from apns import APNsConfig, APNsPushClient

BRIDGE_VERSION = "1.0.0"
logger = logging.getLogger("linejudge_bridge")


@dataclass
class BridgeConfig:
    service_account_path: Path
    worker_url: str = "http://127.0.0.1:8096"
    heartbeat_interval_seconds: float = 45.0
    apns_key_path: Optional[Path] = None
    apns_key_id: str = ""
    apns_team_id: str = ""
    apns_bundle_id: str = "com.linejudge.app"
    hostname: str = field(default_factory=socket.gethostname)

    @classmethod
    def from_env(cls) -> "BridgeConfig":
        from dotenv import load_dotenv

        load_dotenv()
        sa_path = Path(
            os.environ.get("FIREBASE_SERVICE_ACCOUNT", "/app/secrets/service-account.json")
        )
        if not sa_path.exists():
            raise ValueError(f"Firebase service account file not found: {sa_path}")
        apns_key_env = os.environ.get("APNS_KEY_PATH", "/app/secrets/apns_key.p8").strip()
        return cls(
            service_account_path=sa_path,
            worker_url=os.environ.get("LINEJUDGE_WORKER_URL", "http://127.0.0.1:8096").strip(),
            heartbeat_interval_seconds=float(os.environ.get("HEARTBEAT_INTERVAL_SECONDS", "45")),
            apns_key_path=Path(apns_key_env) if apns_key_env else None,
            apns_key_id=os.environ.get("APNS_KEY_ID", "").strip(),
            apns_team_id=os.environ.get("APNS_TEAM_ID", "").strip(),
            apns_bundle_id=os.environ.get("APNS_BUNDLE_ID", "com.linejudge.app").strip(),
        )


class LineJudgeFirestoreBridge:
    def __init__(self, config: BridgeConfig) -> None:
        import firebase_admin
        from firebase_admin import credentials, firestore

        self.config = config
        self.apns = APNsPushClient(
            APNsConfig(
                key_path=config.apns_key_path,
                key_id=config.apns_key_id,
                team_id=config.apns_team_id,
                bundle_id=config.apns_bundle_id,
            )
        )
        if not firebase_admin._apps:
            firebase_admin.initialize_app(credentials.Certificate(str(config.service_account_path)))
        self._firestore_mod = firestore
        self.db = firestore.client()

        self._session: Any = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_event = asyncio.Event()
        self._tennis_queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
        self._inflight_tennis: set[str] = set()
        self._live_queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
        self._inflight_live: set[str] = set()
        self._chat_queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
        self._inflight_chat: set[str] = set()
        self._chat_history: dict[str, list[dict[str, str]]] = {}
        self._watches: list[Any] = []

    def request_stop(self) -> None:
        self._stop_event.set()

    async def _worker_post(self, path: str, payload: dict[str, Any], timeout_s: float = 90.0) -> dict[str, Any]:
        import aiohttp

        url = f"{self.config.worker_url.rstrip('/')}{path}"
        async with self._session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            data = await resp.json()
            if resp.status >= 400:
                raise RuntimeError(data.get("error") or f"Worker HTTP {resp.status}")
            return data

    async def _worker_get(self, path: str, timeout_s: float = 6.0) -> dict[str, Any]:
        import aiohttp

        url = f"{self.config.worker_url.rstrip('/')}{path}"
        async with self._session.get(url, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            resp.raise_for_status()
            return await resp.json()

    def _claim_doc(self, col: str, doc_id: str, expected: str, next_status: str) -> Optional[dict[str, Any]]:
        doc_ref = self.db.collection(col).document(doc_id)
        txn_obj = self.db.transaction()
        fs_mod = self._firestore_mod

        @fs_mod.transactional
        def _txn(txn):
            snap = doc_ref.get(transaction=txn)
            if not snap.exists:
                return None
            data = snap.to_dict() or {}
            if data.get("status") != expected:
                return None
            txn.update(doc_ref, {"status": next_status, "claimed_at": fs_mod.SERVER_TIMESTAMP})
            return data

        return _txn(txn_obj)

    def _list_push_tokens(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for doc in self.db.collection("push_tokens").stream():
            d = doc.to_dict() or {}
            if d.get("platform") == "ios" and d.get("token"):
                out.append(
                    {"doc_id": doc.id, "token": str(d["token"]), "environment": str(d.get("environment", "production"))}
                )
        return out

    def _delete_push_tokens(self, doc_ids: list[str]) -> None:
        if not doc_ids:
            return
        batch = self.db.batch()
        for did in doc_ids:
            batch.delete(self.db.collection("push_tokens").document(did))
        batch.commit()

    async def _send_ios_push(self, title: str, body: str, *, tab: str = "matches", extra: Optional[dict[str, Any]] = None) -> None:
        if not self.apns.is_ready:
            return
        try:
            devices = await asyncio.to_thread(self._list_push_tokens)
            if not devices:
                return
            sent, stale = await self.apns.send_to_devices(devices, title, body, tab=tab, extra=extra)
            if sent:
                logger.info("Sent iOS push '%s' to %d device(s)", title[:48], sent)
            if stale:
                await asyncio.to_thread(self._delete_push_tokens, stale)
        except Exception as exc:
            logger.warning("APNs push error: %s", exc)

    def _start_watch(self, col: str, status_val: str, enqueue_fn) -> None:
        from google.cloud.firestore_v1.base_query import FieldFilter

        query = self.db.collection(col).where(filter=FieldFilter("status", "==", status_val))

        def on_snapshot(_snap, changes, _rt) -> None:
            if self._loop is None or self._stop_event.is_set():
                return
            for ch in changes:
                if ch.type.name in ("ADDED", "MODIFIED"):
                    data = ch.document.to_dict() or {}
                    if data.get("status") == status_val:
                        self._loop.call_soon_threadsafe(enqueue_fn, ch.document.id, data)

        self._watches.append(query.on_snapshot(on_snapshot))

    def _enqueue_tennis(self, req_id: str, data: dict[str, Any]) -> None:
        if req_id not in self._inflight_tennis:
            self._inflight_tennis.add(req_id)
            self._tennis_queue.put_nowait((req_id, data))

    def _enqueue_live(self, req_id: str, data: dict[str, Any]) -> None:
        if req_id not in self._inflight_live:
            self._inflight_live.add(req_id)
            self._live_queue.put_nowait((req_id, data))

    def _enqueue_chat(self, msg_id: str, data: dict[str, Any]) -> None:
        if msg_id not in self._inflight_chat:
            self._inflight_chat.add(msg_id)
            self._chat_queue.put_nowait((msg_id, data))

    def _trim_result_for_firestore(self, res: dict[str, Any], max_bytes: int = 720_000) -> dict[str, Any]:
        """Guarantee Firestore tennis_requests update never exceeds the 1 MiB document limit."""
        trimmed = dict(res)
        # Drop duplicate full-frame field when key_frame_data_url already holds the same image
        if trimmed.get("key_frame_data_url") and trimmed.get("snapshot_data_url") == trimmed.get("key_frame_data_url"):
            trimmed.pop("snapshot_data_url", None)
        try:
            raw_size = len(json.dumps(trimmed, ensure_ascii=False).encode("utf-8"))
        except Exception:
            return trimmed
        if raw_size <= max_bytes:
            return trimmed
        # Progressively shrink optional media arrays if oversized
        seq = trimmed.get("out_sequence")
        if isinstance(seq, list) and len(seq) > 2:
            trimmed["out_sequence"] = [f for f in seq if isinstance(f, dict) and f.get("is_bounce")] or seq[:2]
            raw_size = len(json.dumps(trimmed, ensure_ascii=False).encode("utf-8"))
        if raw_size > max_bytes:
            trimmed.pop("out_sequence", None)
            raw_size = len(json.dumps(trimmed, ensure_ascii=False).encode("utf-8"))
        if raw_size > max_bytes:
            trimmed.pop("zoom_crop_data_url", None)
        return trimmed

    async def _tennis_worker(self) -> None:
        while not self._stop_event.is_set():
            req_id, _data = await self._tennis_queue.get()
            try:
                claimed = await asyncio.to_thread(self._claim_doc, "tennis_requests", req_id, "pending", "processing")
                if claimed is None:
                    continue
                kind = str(claimed.get("kind", "")).strip()
                t0 = time.monotonic()
                delete_field = self._firestore_mod.DELETE_FIELD
                if kind == "line_call":
                    res = await self._worker_post(
                        "/tennis/line-call",
                        {
                            "req_id": req_id,
                            "session_id": claimed.get("session_id", ""),
                            "question": claimed.get("question", "Was the last ball bounce IN or OUT?"),
                            "court_lines": claimed.get("court_lines"),
                            "court_mode": claimed.get("court_mode", "singles"),
                            "frames": claimed.get("frames") or [],
                            "video_data_url": claimed.get("video_data_url", ""),
                            "stream_url": claimed.get("stream_url", ""),
                            "hint_bounce_sec": claimed.get("hint_bounce_sec"),
                            "notify_watch": bool(claimed.get("notify_watch", True)),
                            "auto_watch": bool(claimed.get("auto_watch", False)),
                        },
                        timeout_s=70.0,
                    )
                    ms = int((time.monotonic() - t0) * 1000)
                    safe_res = self._trim_result_for_firestore(res)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {
                            "status": "done",
                            "result": safe_res,
                            "frames": delete_field,
                            "video_data_url": delete_field,
                            "latency_ms": ms,
                            "completed_at": self._firestore_mod.SERVER_TIMESTAMP,
                        },
                    )
                elif kind == "analyze_session":
                    sid = str(claimed.get("session_id") or f"ts_{int(time.time())}")
                    res = await self._worker_post(
                        "/tennis/analyze-session",
                        {
                            "session_id": sid,
                            "player_focus": claimed.get("player_focus", ""),
                            "duration_sec": claimed.get("duration_sec", 0.0),
                            "source": claimed.get("source", "live_record"),
                            "line_calls": claimed.get("line_calls") or [],
                            "match_score": claimed.get("match_score"),
                            "live_stats": claimed.get("live_stats"),
                            "frames": claimed.get("frames") or [],
                            "video_data_url": claimed.get("video_data_url", ""),
                            "notify_telegram": True,
                        },
                        timeout_s=115.0,
                    )
                    report = res.get("report") or {}
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_sessions").document(sid).set,
                        {**report, "session_id": sid, "owner": claimed.get("requested_by", "user"), "created_at": self._firestore_mod.SERVER_TIMESTAMP},
                        merge=True,
                    )
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {
                            "status": "done",
                            "session_id": sid,
                            "report": report,
                            "frames": delete_field,
                            "video_data_url": delete_field,
                            "line_calls": delete_field,
                            "latency_ms": ms,
                            "completed_at": self._firestore_mod.SERVER_TIMESTAMP,
                        },
                    )
                    grade = str(report.get("overall_grade") or "Ready")
                    summary = str(report.get("summary") or "Your match highlights & coaching report are ready.")
                    await self._send_ios_push(f"🎾 LineJudge Report ({grade})", summary, tab="matches", extra={"session_id": sid})
                elif kind == "resolve_stream":
                    # Scrub site password from Firestore immediately once claimed in memory
                    stream_url = str(claimed.get("stream_url") or claimed.get("url") or "").strip()
                    stream_user = str(claimed.get("stream_username") or "").strip()
                    stream_pass = str(claimed.get("stream_password") or "")
                    if stream_pass:
                        await asyncio.to_thread(
                            self.db.collection("tennis_requests").document(req_id).update,
                            {"stream_password": ""},
                        )
                    res = await self._worker_post(
                        "/tennis/resolve-stream",
                        {
                            "url": stream_url,
                            "username": stream_user,
                            "password": stream_pass,
                        },
                        timeout_s=35.0,
                    )
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "start_stream_archive":
                    res = await self._worker_post(
                        "/tennis/archive/start",
                        {
                            "session_id": str(claimed.get("session_id") or "").strip(),
                            "stream_url": str(claimed.get("stream_url") or "").strip(),
                            "court_mode": str(claimed.get("court_mode") or "doubles").strip().lower(),
                            "title": str(claimed.get("title") or "").strip(),
                            "max_duration_sec": claimed.get("max_duration_sec"),
                        },
                        timeout_s=20.0,
                    )
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "stop_stream_archive":
                    sid = str(claimed.get("session_id") or "").strip()
                    stop_payload: dict[str, Any] = {
                        "recording_id": str(claimed.get("recording_id") or "").strip(),
                        "session_id": sid,
                        "line_calls": claimed.get("line_calls") if isinstance(claimed.get("line_calls"), list) else None,
                    }
                    for sk in ("longest_rally_sec", "longest_rally_shots", "longest_rally_start_sec", "fastest_shot_mph"):
                        if sk in claimed and claimed[sk] is not None:
                            stop_payload[sk] = claimed[sk]
                    res = await self._worker_post(
                        "/tennis/archive/stop",
                        stop_payload,
                        timeout_s=25.0,
                    )
                    ms = int((time.monotonic() - t0) * 1000)
                    if sid and res.get("host_path"):
                        try:
                            sref = self.db.collection("tennis_sessions").document(sid)
                            snap = await asyncio.to_thread(sref.get)
                            if snap.exists:
                                await asyncio.to_thread(
                                    sref.update,
                                    {
                                        "archive_filename": res.get("filename", ""),
                                        "archive_host_path": res.get("host_path", ""),
                                        "archive_size_bytes": res.get("size_bytes", 0),
                                        "archive_duration_sec": res.get("duration_sec", 0.0),
                                    },
                                )
                        except Exception as exc:
                            logger.debug("Could not attach archive path to session %s: %s", sid, exc)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {
                            "status": "done",
                            "result": res,
                            "line_calls": delete_field,
                            "latency_ms": ms,
                            "completed_at": self._firestore_mod.SERVER_TIMESTAMP,
                        },
                    )
                elif kind == "list_stream_archives":
                    res = await self._worker_get("/tennis/archive/list", timeout_s=15.0)
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "append_live_archive_chunk":
                    res = await self._worker_post(
                        "/tennis/archive/upload-chunk",
                        {
                            "recording_id": str(claimed.get("recording_id") or "").strip(),
                            "session_id": str(claimed.get("session_id") or "").strip(),
                            "chunk_index": int(claimed.get("chunk_index", 0)),
                            "data_b64": str(claimed.get("data_b64") or ""),
                            "mime_type": str(claimed.get("mime_type") or "video/mp4"),
                            "court_mode": str(claimed.get("court_mode") or "doubles"),
                            "title": str(claimed.get("title") or "Live Camera Match"),
                        },
                        timeout_s=25.0,
                    )
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {
                            "status": "done",
                            "result": res,
                            "data_b64": delete_field,
                            "latency_ms": ms,
                            "completed_at": self._firestore_mod.SERVER_TIMESTAMP,
                        },
                    )
                elif kind == "finalize_live_archive":
                    sid = str(claimed.get("session_id") or "").strip()
                    fin_payload: dict[str, Any] = {
                        "recording_id": str(claimed.get("recording_id") or "").strip(),
                        "session_id": sid,
                        "line_calls": claimed.get("line_calls") if isinstance(claimed.get("line_calls"), list) else None,
                    }
                    for sk in ("longest_rally_sec", "longest_rally_shots", "longest_rally_start_sec", "fastest_shot_mph"):
                        if sk in claimed and claimed[sk] is not None:
                            fin_payload[sk] = claimed[sk]
                    res = await self._worker_post(
                        "/tennis/archive/finalize-upload",
                        fin_payload,
                        timeout_s=185.0,
                    )
                    ms = int((time.monotonic() - t0) * 1000)
                    if sid and res.get("host_path"):
                        try:
                            sref = self.db.collection("tennis_sessions").document(sid)
                            snap = await asyncio.to_thread(sref.get)
                            if snap.exists:
                                await asyncio.to_thread(
                                    sref.update,
                                    {
                                        "archive_filename": res.get("filename", ""),
                                        "archive_host_path": res.get("host_path", ""),
                                        "archive_size_bytes": res.get("size_bytes", 0),
                                        "archive_duration_sec": res.get("duration_sec", 0.0),
                                    },
                                )
                        except Exception as exc:
                            logger.debug("Could not attach live archive path to session %s: %s", sid, exc)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {
                            "status": "done",
                            "result": res,
                            "line_calls": delete_field,
                            "latency_ms": ms,
                            "completed_at": self._firestore_mod.SERVER_TIMESTAMP,
                        },
                    )
                elif kind == "prepare_archive_replay":
                    res = await self._worker_post(
                        "/tennis/archive/prepare-replay",
                        {
                            "recording_id": str(claimed.get("recording_id") or "").strip(),
                            "session_id": str(claimed.get("session_id") or "").strip(),
                            "mode": str(claimed.get("mode") or "full").strip().lower(),
                            "timestamps": claimed.get("timestamps") if isinstance(claimed.get("timestamps"), list) else None,
                        },
                        timeout_s=185.0,
                    )
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {
                            "status": "done",
                            "result": res,
                            "latency_ms": ms,
                            "completed_at": self._firestore_mod.SERVER_TIMESTAMP,
                        },
                    )
                elif kind == "fetch_archive_chunk":
                    res = await self._worker_post(
                        "/tennis/archive/fetch-chunk",
                        {
                            "transfer_id": str(claimed.get("transfer_id") or "").strip(),
                            "chunk_index": int(claimed.get("chunk_index", 0)),
                        },
                        timeout_s=20.0,
                    )
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {
                            "status": "done",
                            "result": res,
                            "latency_ms": ms,
                            "completed_at": self._firestore_mod.SERVER_TIMESTAMP,
                        },
                    )
                elif kind == "delete_stream_archive":
                    sid = str(claimed.get("session_id") or "").strip()
                    res = await self._worker_post(
                        "/tennis/archive/delete",
                        {
                            "recording_id": str(claimed.get("recording_id") or "").strip(),
                            "session_id": sid,
                        },
                        timeout_s=30.0,
                    )
                    if bool(claimed.get("delete_session")) and sid:
                        try:
                            await asyncio.to_thread(self.db.collection("tennis_sessions").document(sid).delete)
                        except Exception as exc:
                            logger.debug("Could not delete session %s: %s", sid, exc)
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "update_stream_archive":
                    sid = str(claimed.get("session_id") or "").strip()
                    patch: dict[str, Any] = {
                        "recording_id": str(claimed.get("recording_id") or "").strip(),
                        "session_id": sid,
                    }
                    for k in (
                        "title",
                        "starred",
                        "notes",
                        "tags",
                        "court_mode",
                        "highlights",
                        "lowlights",
                        "rally_annotations",
                        "longest_rally_sec",
                        "longest_rally_shots",
                        "longest_rally_start_sec",
                        "fastest_shot_mph",
                    ):
                        if k in claimed:
                            patch[k] = claimed[k]
                    res = await self._worker_post("/tennis/archive/update", patch, timeout_s=15.0)
                    if sid:
                        sess_patch = {k: claimed[k] for k in ("title", "starred", "notes") if k in claimed}
                        if sess_patch:
                            try:
                                sref = self.db.collection("tennis_sessions").document(sid)
                                snap = await asyncio.to_thread(sref.get)
                                if snap.exists:
                                    await asyncio.to_thread(sref.update, sess_patch)
                            except Exception:
                                pass
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "get_storage_status":
                    res = await self._worker_get("/tennis/storage/status", timeout_s=15.0)
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "update_storage_policy":
                    p_body = {
                        k: claimed[k]
                        for k in ("max_storage_gb", "max_training_gb", "auto_transcode_proxy", "auto_harvest_training", "protect_starred")
                        if k in claimed
                    }
                    res = await self._worker_post("/tennis/storage/policy", p_body, timeout_s=30.0)
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "enforce_storage_cap":
                    res = await self._worker_post("/tennis/storage/enforce", {}, timeout_s=30.0)
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "transcode_archive_proxy":
                    res = await self._worker_post(
                        "/tennis/archive/transcode-proxy",
                        {
                            "recording_id": str(claimed.get("recording_id") or "").strip(),
                            "session_id": str(claimed.get("session_id") or "").strip(),
                            "all_missing": bool(claimed.get("all_missing", False)),
                            "force": bool(claimed.get("force", False)),
                        },
                        timeout_s=240.0,
                    )
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "harvest_training_data":
                    res = await self._worker_post(
                        "/tennis/training/harvest",
                        {
                            "recording_id": str(claimed.get("recording_id") or "").strip(),
                            "session_id": str(claimed.get("session_id") or "").strip(),
                            "all": bool(claimed.get("all", False)),
                        },
                        timeout_s=240.0,
                    )
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "export_training_manifest":
                    res = await self._worker_get("/tennis/training/manifest", timeout_s=20.0)
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "analyze_stream_archive":
                    res = await self._worker_post(
                        "/tennis/archive/analyze",
                        {
                            "recording_id": str(claimed.get("recording_id") or "").strip(),
                            "session_id": str(claimed.get("session_id") or "").strip(),
                            "player_focus": str(claimed.get("player_focus") or "").strip(),
                        },
                        timeout_s=185.0,
                    )
                    report = res.get("report") or {}
                    sid = str(res.get("session_id") or claimed.get("session_id") or f"ts_{int(time.time())}")
                    if report:
                        await asyncio.to_thread(
                            self.db.collection("tennis_sessions").document(sid).set,
                            {
                                **report,
                                "session_id": sid,
                                "owner": claimed.get("requested_by", "user"),
                                "created_at": self._firestore_mod.SERVER_TIMESTAMP,
                            },
                            merge=True,
                        )
                        grade = str(report.get("overall_grade") or "Ready")
                        summary = str(report.get("summary") or "Replay highlights & coaching report ready.")
                        await self._send_ios_push(
                            f"🎾 Replay Analyzed ({grade})", summary, tab="matches", extra={"session_id": sid}
                        )
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": res, "session_id": sid, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "delete_tennis_session":
                    sid = str(claimed.get("session_id") or "").strip()
                    if sid:
                        await asyncio.to_thread(self.db.collection("tennis_sessions").document(sid).delete)
                        if bool(claimed.get("delete_archive")):
                            try:
                                await self._worker_post("/tennis/archive/delete", {"session_id": sid}, timeout_s=25.0)
                            except Exception:
                                pass
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": {"ok": True, "session_id": sid}, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                elif kind == "update_session_highlights":
                    sid = str(claimed.get("session_id") or "").strip()
                    s_patch: dict[str, Any] = {}
                    if isinstance(claimed.get("highlights"), list):
                        s_patch["highlights"] = claimed["highlights"]
                    if isinstance(claimed.get("lowlights"), list):
                        s_patch["lowlights"] = claimed["lowlights"]
                    if sid and s_patch:
                        sref = self.db.collection("tennis_sessions").document(sid)
                        snap = await asyncio.to_thread(sref.get)
                        if snap.exists:
                            await asyncio.to_thread(sref.update, s_patch)
                        try:
                            await self._worker_post("/tennis/archive/update", {"session_id": sid, **s_patch}, timeout_s=15.0)
                        except Exception:
                            pass
                    ms = int((time.monotonic() - t0) * 1000)
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {"status": "done", "result": {"ok": True, "session_id": sid}, "latency_ms": ms, "completed_at": self._firestore_mod.SERVER_TIMESTAMP},
                    )
                else:
                    raise RuntimeError(f"Unsupported kind: {kind}")
            except Exception as exc:
                logger.error("Tennis request %s failed: %s", req_id, exc)
                try:
                    await asyncio.to_thread(
                        self.db.collection("tennis_requests").document(req_id).update,
                        {
                            "status": "error",
                            "error": str(exc)[:400],
                            "frames": self._firestore_mod.DELETE_FIELD,
                            "video_data_url": self._firestore_mod.DELETE_FIELD,
                            "data_b64": self._firestore_mod.DELETE_FIELD,
                        },
                    )
                except Exception:
                    pass
            finally:
                self._inflight_tennis.discard(req_id)
                self._tennis_queue.task_done()

    async def _live_worker(self) -> None:
        while not self._stop_event.is_set():
            req_id, _data = await self._live_queue.get()
            try:
                claimed = await asyncio.to_thread(self._claim_doc, "tennis_live_commands", req_id, "frames_ready", "analyzing")
                if claimed is None:
                    continue
                res = await self._worker_post(
                    "/tennis/line-call",
                    {
                        "req_id": req_id,
                        "session_id": claimed.get("session_id", ""),
                        "question": claimed.get("question", "Was the last ball bounce IN or OUT?"),
                        "frames": claimed.get("frames") or [],
                        "notify_watch": False,
                    },
                    timeout_s=60.0,
                )
                safe_res = self._trim_result_for_firestore(res)
                await asyncio.to_thread(
                    self.db.collection("tennis_live_commands").document(req_id).update,
                    {
                        "status": "done",
                        "result": safe_res,
                        "frames": self._firestore_mod.DELETE_FIELD,
                        "completed_at": self._firestore_mod.SERVER_TIMESTAMP,
                    },
                )
            except Exception as exc:
                logger.error("Live watch command %s failed: %s", req_id, exc)
                await asyncio.to_thread(
                    self.db.collection("tennis_live_commands").document(req_id).update,
                    {"status": "error", "error": str(exc)},
                )
            finally:
                self._inflight_live.discard(req_id)
                self._live_queue.task_done()

    async def _chat_worker(self) -> None:
        while not self._stop_event.is_set():
            msg_id, _data = await self._chat_queue.get()
            try:
                claimed = await asyncio.to_thread(self._claim_doc, "chat_messages", msg_id, "pending", "processing")
                if claimed is None:
                    continue
                text = str(claimed.get("text", "")).strip()
                user = str(claimed.get("requested_by", "player"))
                hist = self._chat_history.setdefault(user, [])
                t0 = time.monotonic()
                res = await self._worker_post("/chat", {"message": text, "sender": user, "history": hist[-6:]}, timeout_s=65.0)
                reply = str(res.get("reply") or "Done.")
                ms = int((time.monotonic() - t0) * 1000)
                hist.extend([{"role": "user", "content": text}, {"role": "assistant", "content": reply}])
                del hist[:-10]
                update: dict[str, Any] = {
                    "status": "answered",
                    "reply": reply,
                    "actions": res.get("actions") or [],
                    "latency_ms": ms,
                    "answered_at": self._firestore_mod.SERVER_TIMESTAMP,
                }
                if isinstance(res.get("snapshot_data_url"), str):
                    update["snapshot_data_url"] = res["snapshot_data_url"]
                await asyncio.to_thread(self.db.collection("chat_messages").document(msg_id).update, update)
            except Exception as exc:
                logger.error("Coach chat %s failed: %s", msg_id, exc)
                await asyncio.to_thread(
                    self.db.collection("chat_messages").document(msg_id).update,
                    {"status": "error", "reply": f"Coach couldn't respond right now: {exc}", "error": str(exc)},
                )
            finally:
                self._inflight_chat.discard(msg_id)
                self._chat_queue.task_done()

    async def _outbox_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                cmds = (await self._worker_get("/tennis/commands/pending")).get("commands") or []
                for c in cmds:
                    rid = str(c.get("req_id", "")).strip()
                    if rid:
                        await asyncio.to_thread(
                            self.db.collection("tennis_live_commands").document(rid).set,
                            {
                                "req_id": rid,
                                "kind": c.get("kind", "line_call"),
                                "question": c.get("question", "Was that in or out?"),
                                "moment_kind": c.get("moment_kind", ""),
                                "note": c.get("note", ""),
                                "status": "requested",
                                "created_at": self._firestore_mod.SERVER_TIMESTAMP,
                            },
                        )
                mirrors = (await self._worker_get("/chat/mirror")).get("messages") or []
                for m in mirrors:
                    mid = str(m.get("id", "")).strip()
                    if mid:
                        await asyncio.to_thread(
                            self.db.collection("chat_messages").document(mid).set,
                            {
                                "text": m.get("text", ""),
                                "reply": m.get("reply", ""),
                                "actions": m.get("actions") or [],
                                "requested_by": m.get("requested_by", "Telegram"),
                                "channel": "telegram",
                                "status": "answered",
                                "created_at": self._firestore_mod.SERVER_TIMESTAMP,
                                "answered_at": self._firestore_mod.SERVER_TIMESTAMP,
                            },
                            merge=True,
                        )
            except Exception as exc:
                logger.debug("Outbox poll skipped: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=1.5)
                break
            except asyncio.TimeoutError:
                pass

    def _write_status(self, online: bool, worker_ok: bool) -> None:
        self.db.collection("bridge").document("status").set(
            {
                "online": online,
                "worker_connected": worker_ok if online else False,
                "hostname": self.config.hostname,
                "version": BRIDGE_VERSION,
                "apns_enabled": self.apns.is_ready,
                "last_seen": self._firestore_mod.SERVER_TIMESTAMP,
            },
            merge=True,
        )

    async def _heartbeat_and_cleanup_loop(self) -> None:
        tick = 0
        while not self._stop_event.is_set():
            worker_ok = False
            try:
                h = await self._worker_get("/health", timeout_s=5.0)
                worker_ok = bool(h.get("ok"))
            except Exception:
                worker_ok = False
            try:
                await asyncio.to_thread(self._write_status, True, worker_ok)
                tick += 1
                if tick % 40 == 0:
                    await asyncio.to_thread(self._cleanup_ephemeral_docs)
            except Exception as exc:
                logger.warning("Heartbeat write failed: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.config.heartbeat_interval_seconds)
                break
            except asyncio.TimeoutError:
                pass

    def _cleanup_ephemeral_docs(self) -> None:
        from google.cloud.firestore_v1.base_query import FieldFilter

        cutoff = datetime.now(timezone.utc) - timedelta(hours=2)
        batch = self.db.batch()
        count = 0
        for col in ("tennis_requests", "tennis_live_commands"):
            for doc in self.db.collection(col).where(filter=FieldFilter("created_at", "<", cutoff)).limit(50).stream():
                batch.delete(doc.reference)
                count += 1
        if count:
            batch.commit()

    async def run(self) -> None:
        import aiohttp

        self._loop = asyncio.get_running_loop()
        self._session = aiohttp.ClientSession()
        self._start_watch("tennis_requests", "pending", self._enqueue_tennis)
        self._start_watch("tennis_live_commands", "frames_ready", self._enqueue_live)
        self._start_watch("chat_messages", "pending", self._enqueue_chat)
        logger.info("LineJudge bridge started (worker=%s)", self.config.worker_url)

        tasks = [
            asyncio.create_task(self._tennis_worker()),
            asyncio.create_task(self._live_worker()),
            asyncio.create_task(self._chat_worker()),
            asyncio.create_task(self._outbox_loop()),
            asyncio.create_task(self._heartbeat_and_cleanup_loop()),
        ]
        try:
            await self._stop_event.wait()
        finally:
            for w in self._watches:
                try:
                    w.unsubscribe()
                except Exception:
                    pass
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                await asyncio.to_thread(self._write_status, False, False)
            except Exception:
                pass
            await self._session.close()


def main() -> None:
    logging.basicConfig(
        level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    bridge = LineJudgeFirestoreBridge(BridgeConfig.from_env())

    async def _runner() -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, bridge.request_stop)
        await bridge.run()

    asyncio.run(_runner())


if __name__ == "__main__":
    main()

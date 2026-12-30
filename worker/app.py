"""Standalone LineJudge Worker for NVIDIA DGX Spark (port 8096).

Runs 100% locally on DGX Spark with zero cloud AI calls:
- Direct painted-line IN / OUT bounce judge (`/tennis/line-call`) using CV bounce selection + zoomed crop + Spark VLM
- Full SwingVision-style recorded match analysis (`/tennis/analyze-session`): grades, shot speeds, heatmap, highlights/lowlights, drills
- Conversational Tennis AI Coach (`/chat`) grounded in your recorded match history & line calls
- Optional Telegram / Apple Watch live line-call & highlight relay (`/tennis/commands/pending`)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import signal
import time
from typing import Any, Optional

import aiohttp
from aiohttp import web

from imaging import draw_bounding_boxes, make_web_thumbnail_data_url
from stream_resolver import resolve_court_stream
from tennis_coach import (
    LineCallResult,
    SparkTennisCoach,
    TennisHistoryStore,
    build_out_sequence_frames,
    crop_zoom_around_bbox,
    decode_data_url_bytes,
)
from video_stream import (
    StreamArchiveManager,
    capture_hls_clip_and_frames,
    decode_video_data_url,
    extract_bounce_triplet_from_video_bytes,
    extract_frames_from_video_bytes,
    normalize_video_to_mp4_data_url,
)

logger = logging.getLogger("linejudge.worker")


class LineJudgeWorker:
    def __init__(self) -> None:
        self.spark_vlm_url = os.environ.get("SPARK_VLM_URL", "http://127.0.0.1:8000").rstrip("/")
        self.spark_vlm_api_key = os.environ.get("SPARK_VLM_API_KEY", "").strip()
        self.spark_vlm_model = os.environ.get("SPARK_VLM_MODEL", "").strip()
        self.spark_vlm_max_tokens = int(os.environ.get("SPARK_VLM_MAX_TOKENS", "4096"))
        raw_thinking = os.environ.get("SPARK_VLM_ENABLE_THINKING", "auto").strip().lower()
        self.spark_vlm_enable_thinking: Optional[bool] = (
            True if raw_thinking in ("1", "true", "yes", "on") else (
                False if raw_thinking in ("0", "false", "no", "off") else None
            )
        )
        self.listen_host = os.environ.get("LINEJUDGE_HOST", "127.0.0.1")
        self.listen_port = int(os.environ.get("LINEJUDGE_PORT", "8096"))
        self.data_dir = Path(os.environ.get("LINEJUDGE_DATA_DIR", "/app/data"))
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.telegram_bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        raw_chats = os.environ.get("TELEGRAM_CHAT_IDS", "").strip()
        self.telegram_chat_ids = [c.strip() for c in raw_chats.split(",") if c.strip()]

        # Optional server-side court portal credentials (never committed; kept only in gitignored worker/.env)
        self.default_court_stream_url = os.environ.get("COURT_STREAM_URL", "").strip()
        self.default_court_stream_username = os.environ.get("COURT_STREAM_USERNAME", "").strip()
        self.default_court_stream_password = os.environ.get("COURT_STREAM_PASSWORD", "").strip()

        self.store = TennisHistoryStore(self.data_dir / "tennis_sessions.jsonl")
        self.archives = StreamArchiveManager(
            recordings_dir=Path(os.environ.get("TENNIS_RECORDINGS_DIR", str(self.data_dir / "recordings"))),
            host_recordings_dir=os.environ.get(
                "HOST_RECORDINGS_DIR", "/home/vijay/linejudge-worker/data/recordings"
            ),
            training_dir=Path(os.environ.get("TENNIS_TRAINING_DIR", str(self.data_dir / "training_harvest"))),
        )
        self.coach = SparkTennisCoach(
            base_url=self.spark_vlm_url,
            api_key=self.spark_vlm_api_key,
            model=self.spark_vlm_model,
            max_tokens=self.spark_vlm_max_tokens,
            enable_thinking=self.spark_vlm_enable_thinking,
        )

        self._session: Optional[aiohttp.ClientSession] = None
        self._stop_event = asyncio.Event()
        self._cmd_queue: list[dict[str, Any]] = []
        self._waiters: dict[str, asyncio.Future[tuple[dict[str, Any], Optional[bytes]]]] = {}
        self._tg_offset = 0
        self._chat_mirror: list[dict[str, Any]] = []

    def request_stop(self) -> None:
        self._stop_event.set()

    async def _tg_send_text(self, chat_id: str, text: str) -> None:
        if not self.telegram_bot_token or self._session is None:
            return
        url = f"https://api.telegram.org/bot{self.telegram_bot_token}/sendMessage"
        try:
            async with self._session.post(
                url, json={"chat_id": chat_id, "text": text[:3900]}, timeout=aiohttp.ClientTimeout(total=12)
            ) as resp:
                await resp.read()
        except Exception as exc:
            logger.debug("Telegram text send failed: %s", exc)

    async def _tg_send_photo_bytes(self, chat_id: str, photo_bytes: bytes, caption: str) -> None:
        if not self.telegram_bot_token or self._session is None:
            return
        url = f"https://api.telegram.org/bot{self.telegram_bot_token}/sendPhoto"
        form = aiohttp.FormData()
        form.add_field("chat_id", chat_id)
        form.add_field("caption", caption[:1000])
        form.add_field("photo", photo_bytes, filename="bounce.jpg", content_type="image/jpeg")
        try:
            async with self._session.post(url, data=form, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                await resp.read()
        except Exception as exc:
            logger.debug("Telegram photo send failed: %s", exc)

    async def _handle_health(self, _req: web.Request) -> web.Response:
        model = self.coach.model or "auto"
        if self._session is not None:
            try:
                model = await asyncio.wait_for(self.coach.resolve_model(self._session), timeout=2.5)
            except Exception:
                pass
        st = self.archives.storage_stats()
        return web.json_response(
            {
                "ok": True,
                "service": "linejudge-worker",
                "vlm_url": self.spark_vlm_url,
                "vlm_model": model,
                "recent_sessions": len(self.store.list_recent(limit=50, kind="session")),
                "active_archives": self.archives.active_count,
                "recordings_dir": self.archives.host_recordings_dir,
                "storage_cap_gb": st.get("policy", {}).get("max_storage_gb", 200.0),
                "storage_used_bytes": st.get("total_bytes", 0),
            }
        )

    async def _handle_pending_commands(self, _req: web.Request) -> web.Response:
        now = time.time()
        fresh = [c for c in self._cmd_queue if (now - float(c.get("created_ts", now))) < 30.0]
        self._cmd_queue.clear()
        return web.json_response({"ok": True, "commands": fresh})

    async def _handle_chat_mirror(self, _req: web.Request) -> web.Response:
        items = list(self._chat_mirror)
        self._chat_mirror.clear()
        return web.json_response({"ok": True, "messages": items})

    async def _handle_command_result(self, req: web.Request) -> web.Response:
        body = await req.json()
        req_id = str(body.get("req_id", "")).strip()
        err = str(body.get("error", "")).strip()
        fut = self._waiters.get(req_id)
        if fut and not fut.done():
            fut.set_result(({"ok": False, "error": err or "Phone could not capture frames"}, None))
        return web.json_response({"ok": True})

    async def _handle_auto_map(self, req: web.Request) -> web.Response:
        assert self._session is not None
        body = await req.json()
        raw_frames = body.get("frames") or []
        if not isinstance(raw_frames, list) or not raw_frames:
            return web.json_response({"ok": False, "error": "frame is required"}, status=400)
        first = raw_frames[0]
        data_url = first.get("data_url") if isinstance(first, dict) else str(first)
        if not data_url:
            return web.json_response({"ok": False, "error": "missing data_url"}, status=400)
        court_map = await self.coach.auto_map_court(self._session, decode_data_url_bytes(str(data_url)))
        return web.json_response({"ok": True, "court_map": court_map.to_dict()})

    async def _handle_line_call(self, req: web.Request) -> web.Response:
        assert self._session is not None
        body = await req.json()
        req_id = str(body.get("req_id", "")).strip()
        session_id = str(body.get("session_id", "")).strip()
        question = str(body.get("question", "Was the last ball bounce IN or OUT?")).strip()
        court_lines = body.get("court_lines") if isinstance(body.get("court_lines"), dict) else None
        court_mode = str(body.get("court_mode") or "doubles").strip().lower()
        notify_watch = bool(body.get("notify_watch", True))
        auto_watch = bool(body.get("auto_watch", False))
        raw_frames = body.get("frames") or []
        video_data_url = str(body.get("video_data_url") or "").strip()
        stream_url = str(body.get("stream_url") or "").strip()
        raw_hint = body.get("hint_bounce_sec")
        try:
            hint_bounce_sec = float(raw_hint) if raw_hint is not None and raw_hint != "" else None
            if hint_bounce_sec is not None and (hint_bounce_sec < 0 or hint_bounce_sec > 12):
                hint_bounce_sec = None
        except (TypeError, ValueError):
            hint_bounce_sec = None

        decoded: list[tuple[bytes, str]] = []
        if isinstance(raw_frames, list):
            for idx, item in enumerate(raw_frames[:12], 1):
                if isinstance(item, dict) and item.get("data_url"):
                    decoded.append(
                        (decode_data_url_bytes(str(item["data_url"])), str(item.get("label") or f"frame_{idx}"))
                    )

        # Direct server-side HLS live stream ingestion into Qwen4 video understanding!
        if stream_url and not video_data_url:
            try:
                video_data_url, hls_frames = await capture_hls_clip_and_frames(
                    stream_url, duration_sec=3.5, max_frames=6
                )
                if not decoded and hls_frames:
                    decoded = hls_frames
            except Exception as exc:
                logger.warning("HLS clip capture fallback to frames: %s", exc)

        # Normalize live video clips to crisp faststart H.264 MP4 + extract exact 12fps bounce triplet
        # so Qwen4 ALWAYS sees the 1/12s ground-contact frame without 2fps phase skips (~2.8s latency!)
        qwen_video_data_url = video_data_url
        if video_data_url:
            try:
                qwen_video_data_url = await normalize_video_to_mp4_data_url(
                    video_data_url, slowmo_factor=1.0
                )
            except Exception as exc:
                logger.warning("Video normalize skipped: %s", exc)

        if qwen_video_data_url and not decoded:
            try:
                v_bytes, v_ext = decode_video_data_url(qwen_video_data_url)
                bounce_triplet = await extract_bounce_triplet_from_video_bytes(
                    v_bytes, ext=v_ext, fps=10, hint_bounce_sec=hint_bounce_sec
                )
                logger.info(
                    "line-call video_bytes=%d ext=%s hint=%s triplet=%s",
                    len(v_bytes),
                    v_ext,
                    hint_bounce_sec,
                    [t[1] for t in bounce_triplet],
                )
                if bounce_triplet:
                    decoded = bounce_triplet
                else:
                    decoded = await extract_frames_from_video_bytes(v_bytes, ext=v_ext, max_frames=6)
            except Exception as exc:
                logger.warning("Video keyframe extraction skipped: %s", exc)

        if not decoded and not qwen_video_data_url:
            return web.json_response(
                {"ok": False, "error": "frames, video_data_url, or stream_url is required"},
                status=400,
            )

        call: LineCallResult = await self.coach.analyze_line_call(
            session=self._session,
            frames=decoded,
            court_lines=court_lines,
            question=question,
            auto_watch=auto_watch,
            video_data_url=qwen_video_data_url,
            court_mode=court_mode,
        )
        if not (auto_watch and call.verdict == "UNCLEAR"):
            self.store.append_line_call(call, session_id=session_id)

        # If Qwen4 pinpointed bounce_sec on a video clip and called OUT/FAULT/NET without a 12fps triplet, extract proof frames
        has_triplet = bool(decoded and str(decoded[0][1]).startswith("bounce_"))
        if call.is_stop_call and video_data_url and call.bounce_sec > 0.2 and not raw_frames and not has_triplet:
            try:
                v_bytes, v_ext = decode_video_data_url(video_data_url)
                focused = await extract_frames_from_video_bytes(
                    v_bytes, ext=v_ext, max_frames=4, focus_sec=call.bounce_sec
                )
                if focused:
                    decoded = focused
            except Exception:
                pass

        best_bytes = b""
        if decoded:
            best_idx = max(0, min(len(decoded) - 1, call.best_frame - 1))
            best_bytes = decoded[best_idx][0]
        zoom_crop_url = ""
        out_sequence: list[dict[str, Any]] = []
        if auto_watch and call.verdict == "UNCLEAR" or not best_bytes:
            annotated = best_bytes
            thumb_url = ""
        else:
            boxes = call.to_detection_boxes()
            annotated = draw_bounding_boxes(best_bytes, boxes) if boxes else best_bytes
            thumb_url = make_web_thumbnail_data_url(annotated, max_width=640) or ""
            if call.is_stop_call:
                zoom_crop_url = (
                    crop_zoom_around_bbox(
                        best_bytes,
                        call.bounce_bbox,
                        label=call.call_label,
                        confidence=call.confidence,
                    )
                    or ""
                )
                out_sequence = build_out_sequence_frames(decoded, call, max_frames=4)
        watch_msg = call.format_watch_message()

        result_dict: dict[str, Any] = {
            "ok": True,
            **call.to_dict(),
            "watch_message": watch_msg,
            "key_frame_data_url": thumb_url,
        }
        if not call.is_stop_call and thumb_url:
            result_dict["snapshot_data_url"] = thumb_url
        if zoom_crop_url:
            result_dict["zoom_crop_data_url"] = zoom_crop_url
        if out_sequence:
            result_dict["out_sequence"] = out_sequence
        fut = self._waiters.get(req_id)
        if fut and not fut.done():
            fut.set_result((result_dict, annotated or None))
        elif notify_watch and annotated and self.telegram_bot_token and self.telegram_chat_ids:
            for chat_id in self.telegram_chat_ids:
                await self._tg_send_photo_bytes(chat_id, annotated, watch_msg)

        return web.json_response(result_dict)

    async def _handle_analyze_session(self, req: web.Request) -> web.Response:
        assert self._session is not None
        body = await req.json()
        session_id = str(body.get("session_id", f"ts_{int(time.time())}")).strip()
        player_focus = str(body.get("player_focus", "")).strip()
        duration_sec = float(body.get("duration_sec", 0.0) or 0.0)
        source = str(body.get("source", "live_record")).strip() or "live_record"
        line_calls = body.get("line_calls") if isinstance(body.get("line_calls"), list) else []
        match_score = body.get("match_score") if isinstance(body.get("match_score"), dict) else None
        live_stats = body.get("live_stats") if isinstance(body.get("live_stats"), dict) else None
        notify_telegram = bool(body.get("notify_telegram", True))
        raw_frames = body.get("frames") or []
        video_data_url = str(body.get("video_data_url") or "").strip()
        if (not isinstance(raw_frames, list) or not raw_frames) and not video_data_url:
            return web.json_response({"ok": False, "error": "frames or video_data_url is required"}, status=400)

        decoded: list[tuple[bytes, float, str]] = []
        thumbs_by_idx: dict[int, str] = {}
        if isinstance(raw_frames, list):
            for idx, item in enumerate(raw_frames[:16], 1):
                if isinstance(item, dict) and item.get("data_url"):
                    img_b = decode_data_url_bytes(str(item["data_url"]))
                    ts_sec = float(item.get("timestamp_sec", 0.0) or 0.0)
                    tag = str(item.get("tag", "")).strip()
                    decoded.append((img_b, ts_sec, tag))
                    t_url = make_web_thumbnail_data_url(img_b, max_width=360)
                    if t_url:
                        thumbs_by_idx[idx] = t_url
        if not decoded and not video_data_url:
            return web.json_response({"ok": False, "error": "No valid keyframes or video clip decoded"}, status=400)

        report = await self.coach.analyze_session(
            session=self._session,
            session_id=session_id,
            frames=decoded,
            player_focus=player_focus,
            duration_sec=duration_sec,
            source=source,
            line_calls=line_calls,
            match_score=match_score,
            live_stats=live_stats,
            video_data_url=video_data_url,
        )
        for grp in (report.highlights, report.lowlights):
            for item in grp:
                fi = int(item.get("frame_index", 1) or 1)
                if fi in thumbs_by_idx:
                    item["thumbnail_data_url"] = thumbs_by_idx[fi]

        self.store.append_session(report)
        rep_dict = report.to_dict()
        arch = self.archives.find_for_session(session_id)
        if arch:
            rep_dict["archive_filename"] = arch.get("filename", "")
            rep_dict["archive_host_path"] = arch.get("host_path", "")
            rep_dict["archive_size_bytes"] = arch.get("size_bytes", 0)

        if notify_telegram and self.telegram_bot_token and self.telegram_chat_ids:
            lines = [
                f"🎾 LineJudge Report: {report.title} (Grade: {report.overall_grade})",
                report.summary,
            ]
            if report.highlights:
                lines.append(f"⭐ Top Highlight: {report.highlights[0].get('title', '')}")
            if report.lowlights:
                lines.append(
                    f"🎯 Priority Fix: {report.lowlights[0].get('title', '')} — "
                    f"{report.lowlights[0].get('fix', report.lowlights[0].get('note', ''))}"
                )
            if report.drills:
                lines.append(f"🏋️ Drill: {report.drills[0]}")
            for chat_id in self.telegram_chat_ids:
                await self._tg_send_text(chat_id, "\n".join(lines))

        return web.json_response({"ok": True, "report": rep_dict})

    async def _handle_resolve_stream(self, req: web.Request) -> web.Response:
        body = await req.json()
        url = str(body.get("url") or self.default_court_stream_url or "").strip()
        username = str(body.get("username") or "").strip()
        password = str(body.get("password") or "")
        if not url:
            return web.json_response({"ok": False, "error": "url is required"}, status=400)
        if not username and not password and self.default_court_stream_username and self.default_court_stream_password:
            username = self.default_court_stream_username
            password = self.default_court_stream_password
        try:
            resolved = await resolve_court_stream(url, username=username, password=password)
            return web.json_response({"ok": True, **resolved.to_dict()})
        except Exception as exc:
            logger.warning("Court stream resolve failed for %s: %s", url.split("?")[0], exc)
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def _handle_archive_start(self, req: web.Request) -> web.Response:
        body = await req.json()
        session_id = str(body.get("session_id") or f"ts_{int(time.time())}").strip()
        stream_url = str(body.get("stream_url") or "").strip()
        court_mode = str(body.get("court_mode") or "doubles").strip().lower()
        title = str(body.get("title") or "").strip()
        raw_max = body.get("max_duration_sec")
        max_duration_sec = int(raw_max) if isinstance(raw_max, (int, float)) and raw_max > 0 else None
        if not stream_url:
            return web.json_response({"ok": False, "error": "stream_url is required"}, status=400)
        try:
            res = await self.archives.start(
                session_id=session_id,
                stream_url=stream_url,
                court_mode=court_mode,
                title=title,
                max_duration_sec=max_duration_sec,
            )
            return web.json_response(res)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            logger.warning("Archive start failed for %s: %s", session_id, exc)
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def _handle_archive_stop(self, req: web.Request) -> web.Response:
        body = await req.json()
        recording_id = str(body.get("recording_id") or "").strip()
        session_id = str(body.get("session_id") or "").strip()
        line_calls = body.get("line_calls") if isinstance(body.get("line_calls"), list) else None
        res = await self.archives.stop(
            recording_id=recording_id,
            session_id=session_id,
            line_calls=line_calls,
            longest_rally_sec=body.get("longest_rally_sec"),
            longest_rally_shots=body.get("longest_rally_shots"),
            longest_rally_start_sec=body.get("longest_rally_start_sec"),
            fastest_shot_mph=body.get("fastest_shot_mph"),
        )
        return web.json_response(res, status=200 if res.get("ok") else 404)

    async def _handle_archive_list(self, _req: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "recordings_dir": self.archives.host_recordings_dir,
                "storage": self.archives.storage_stats(),
                "archives": self.archives.list_archives(limit=50),
            }
        )

    async def _handle_archive_delete(self, req: web.Request) -> web.Response:
        body = await req.json()
        res = await self.archives.delete_archive(
            recording_id=str(body.get("recording_id") or "").strip(),
            session_id=str(body.get("session_id") or "").strip(),
        )
        return web.json_response(res, status=200 if res.get("ok") else 404)

    async def _handle_archive_update(self, req: web.Request) -> web.Response:
        body = await req.json()
        res = self.archives.update_archive(
            recording_id=str(body.get("recording_id") or "").strip(),
            session_id=str(body.get("session_id") or "").strip(),
            title=body.get("title") if "title" in body else None,
            starred=bool(body["starred"]) if "starred" in body and body["starred"] is not None else None,
            notes=body.get("notes") if "notes" in body else None,
            tags=body.get("tags") if isinstance(body.get("tags"), list) else None,
            court_mode=body.get("court_mode") if "court_mode" in body else None,
            highlights=body.get("highlights") if isinstance(body.get("highlights"), list) else None,
            lowlights=body.get("lowlights") if isinstance(body.get("lowlights"), list) else None,
            rally_annotations=body.get("rally_annotations") if isinstance(body.get("rally_annotations"), list) else None,
            analyzed=bool(body["analyzed"]) if "analyzed" in body and body["analyzed"] is not None else None,
            overall_grade=body.get("overall_grade") if "overall_grade" in body else None,
            longest_rally_sec=body.get("longest_rally_sec") if "longest_rally_sec" in body else None,
            longest_rally_shots=body.get("longest_rally_shots") if "longest_rally_shots" in body else None,
            longest_rally_start_sec=body.get("longest_rally_start_sec") if "longest_rally_start_sec" in body else None,
            fastest_shot_mph=body.get("fastest_shot_mph") if "fastest_shot_mph" in body else None,
        )
        return web.json_response(res, status=200 if res.get("ok") else 404)

    async def _handle_archive_analyze(self, req: web.Request) -> web.Response:
        assert self._session is not None
        body = await req.json()
        recording_id = str(body.get("recording_id") or "").strip()
        session_id = str(body.get("session_id") or "").strip()
        player_focus = str(body.get("player_focus") or "").strip()
        try:
            frames, duration_sec, meta = await self.archives.extract_keyframes_for_analysis(
                recording_id=recording_id,
                session_id=session_id,
                max_frames=12,
            )
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=404)
        except Exception as exc:
            logger.warning("Archive keyframe extract failed: %s", exc)
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

        if not frames:
            return web.json_response({"ok": False, "error": "Could not extract keyframes from archive"}, status=422)

        sid = str(meta.get("session_id") or session_id or meta.get("recording_id") or f"ts_{int(time.time())}")
        rid = str(meta.get("recording_id") or recording_id)
        thumbs_by_idx = {
            idx: make_web_thumbnail_data_url(img_b, max_width=360)
            for idx, (img_b, _ts, _tag) in enumerate(frames, 1)
        }
        report = await self.coach.analyze_session(
            session=self._session,
            session_id=sid,
            frames=frames,
            player_focus=player_focus,
            duration_sec=duration_sec,
            source=str(meta.get("source_kind") or "remote_stream"),
            line_calls=meta.get("line_calls") if isinstance(meta.get("line_calls"), list) else [],
        )
        for grp in (report.highlights, report.lowlights):
            for item in grp:
                fi = int(item.get("frame_index", 1) or 1)
                t_url = thumbs_by_idx.get(fi)
                if t_url:
                    item["thumbnail_data_url"] = t_url

        self.store.append_session(report)
        existing_title = str(meta.get("title") or "").strip()
        auto_title = (
            report.title
            if not existing_title or existing_title in ("Remote Court Stream", "Live Camera Match", "Direct Court HLS Stream")
            else None
        )
        self.archives.update_archive(
            recording_id=rid,
            session_id=sid,
            title=auto_title,
            analyzed=True,
            overall_grade=report.overall_grade,
            highlights=report.highlights,
            lowlights=report.lowlights,
        )
        rep_dict = report.to_dict()
        rep_dict["archive_recording_id"] = rid
        rep_dict["archive_filename"] = str(meta.get("filename") or f"{rid}.mp4")
        rep_dict["archive_host_path"] = str(meta.get("host_path") or "")
        rep_dict["archive_size_bytes"] = int(meta.get("size_bytes", 0) or 0)
        return web.json_response({"ok": True, "recording_id": rid, "session_id": sid, "report": rep_dict})

    async def _handle_archive_upload_chunk(self, req: web.Request) -> web.Response:
        body = await req.json()
        try:
            res = self.archives.append_upload_chunk(
                recording_id=str(body.get("recording_id") or "").strip(),
                session_id=str(body.get("session_id") or "").strip(),
                chunk_index=int(body.get("chunk_index", 0)),
                data_b64=str(body.get("data_b64") or ""),
                mime_type=str(body.get("mime_type") or "video/mp4"),
                court_mode=str(body.get("court_mode") or "doubles"),
                title=str(body.get("title") or "Live Camera Match"),
            )
            return web.json_response(res)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            logger.warning("Archive upload chunk failed: %s", exc)
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def _handle_archive_finalize_upload(self, req: web.Request) -> web.Response:
        body = await req.json()
        line_calls = body.get("line_calls") if isinstance(body.get("line_calls"), list) else None
        res = await self.archives.finalize_upload(
            recording_id=str(body.get("recording_id") or "").strip(),
            session_id=str(body.get("session_id") or "").strip(),
            line_calls=line_calls,
            longest_rally_sec=body.get("longest_rally_sec"),
            longest_rally_shots=body.get("longest_rally_shots"),
            longest_rally_start_sec=body.get("longest_rally_start_sec"),
            fastest_shot_mph=body.get("fastest_shot_mph"),
        )
        return web.json_response(res, status=200 if res.get("ok") else 404)

    async def _handle_storage_status(self, _req: web.Request) -> web.Response:
        return web.json_response({"ok": True, "storage": self.archives.storage_stats()})

    async def _handle_storage_policy(self, req: web.Request) -> web.Response:
        body = await req.json()
        policy = self.archives.update_storage_policy(
            max_storage_gb=body.get("max_storage_gb") if "max_storage_gb" in body else None,
            max_training_gb=body.get("max_training_gb") if "max_training_gb" in body else None,
            auto_transcode_proxy=body.get("auto_transcode_proxy") if "auto_transcode_proxy" in body else None,
            auto_harvest_training=body.get("auto_harvest_training") if "auto_harvest_training" in body else None,
            protect_starred=body.get("protect_starred") if "protect_starred" in body else None,
        )
        enforced = self.archives.enforce_storage_cap()
        return web.json_response(
            {
                "ok": True,
                "policy": policy,
                "evicted_items": enforced.get("evicted_items", []),
                "freed_bytes": enforced.get("freed_bytes", 0),
                "storage": enforced.get("storage", self.archives.storage_stats()),
            }
        )

    async def _handle_storage_enforce(self, _req: web.Request) -> web.Response:
        return web.json_response(self.archives.enforce_storage_cap())

    async def _handle_archive_transcode_proxy(self, req: web.Request) -> web.Response:
        body = await req.json()
        if bool(body.get("all_missing", False)):
            res = await self.archives.transcode_missing_proxies()
            return web.json_response(res)
        res = await self.archives.transcode_proxy(
            recording_id=str(body.get("recording_id") or "").strip(),
            session_id=str(body.get("session_id") or "").strip(),
            force=bool(body.get("force", False)),
        )
        return web.json_response(res, status=200 if res.get("ok") else 404)

    async def _handle_training_harvest(self, req: web.Request) -> web.Response:
        body = await req.json()
        if bool(body.get("all", False)):
            res = await self.archives.harvest_all_training_data()
            return web.json_response(res)
        res = await self.archives.harvest_training_data(
            recording_id=str(body.get("recording_id") or "").strip(),
            session_id=str(body.get("session_id") or "").strip(),
        )
        return web.json_response(res, status=200 if res.get("ok") else 404)

    async def _handle_training_manifest(self, _req: web.Request) -> web.Response:
        return web.json_response(self.archives.get_training_manifest())

    async def _handle_archive_prepare_replay(self, req: web.Request) -> web.Response:
        body = await req.json()
        raw_ts = body.get("timestamps")
        ts_list = [float(x) for x in raw_ts if isinstance(x, (int, float))] if isinstance(raw_ts, list) else None
        res = await self.archives.prepare_replay(
            recording_id=str(body.get("recording_id") or "").strip(),
            session_id=str(body.get("session_id") or "").strip(),
            mode=str(body.get("mode") or "full").strip().lower(),
            timestamps=ts_list,
        )
        return web.json_response(res, status=200 if res.get("ok") else 404)

    async def _handle_archive_fetch_chunk(self, req: web.Request) -> web.Response:
        body = await req.json()
        res = self.archives.fetch_replay_chunk(
            transfer_id=str(body.get("transfer_id") or "").strip(),
            chunk_index=int(body.get("chunk_index", 0)),
        )
        return web.json_response(res, status=200 if res.get("ok") else 404)

    async def _handle_history(self, req: web.Request) -> web.Response:
        limit = max(1, min(50, int(req.query.get("limit", "20"))))
        return web.json_response({"ok": True, "items": self.store.list_recent(limit=limit)})

    async def _trigger_watch_line_call(self, question: str) -> tuple[dict[str, Any], Optional[bytes]]:
        req_id = f"lc_{int(time.time() * 1000)}"
        fut: asyncio.Future[tuple[dict[str, Any], Optional[bytes]]] = asyncio.get_running_loop().create_future()
        self._waiters[req_id] = fut
        self._cmd_queue.append(
            {"req_id": req_id, "kind": "line_call", "question": question, "created_ts": time.time()}
        )
        try:
            return await asyncio.wait_for(fut, timeout=22.0)
        except asyncio.TimeoutError:
            return (
                {
                    "ok": False,
                    "error": "No active LineJudge recording responded. Tap Start Recording on your court phone first.",
                },
                None,
            )
        finally:
            self._waiters.pop(req_id, None)

    async def _answer_coach_chat(
        self, message: str, history: list[dict[str, str]]
    ) -> dict[str, Any]:
        assert self._session is not None
        low = message.strip().lower()

        # Quick live watch intents
        if any(k in low for k in ("in or out", "was that in", "was it in", "line call", "check the ball")):
            res, snap = await self._trigger_watch_line_call(message)
            if res.get("ok"):
                return {
                    "ok": True,
                    "reply": res.get("watch_message") or f"{res.get('verdict')} — {res.get('explanation', '')}",
                    "actions": [f"Line Call: {res.get('verdict')}"],
                    "snapshot_data_url": res.get("snapshot_data_url") or (
                        make_web_thumbnail_data_url(snap, max_width=640) if snap else None
                    ),
                }
            return {"ok": True, "reply": str(res.get("error", "No active court recording.")), "actions": []}

        if any(k in low for k in ("mark highlight", "save highlight", "great shot")):
            req_id = f"mk_{int(time.time() * 1000)}"
            self._cmd_queue.append(
                {"req_id": req_id, "kind": "mark_moment", "moment_kind": "highlight", "note": message, "created_ts": time.time()}
            )
            return {"ok": True, "reply": "⭐ Marked tennis Highlight on your active recording!", "actions": ["Marked Highlight"]}

        if any(k in low for k in ("mark lowlight", "save lowlight", "missed that")):
            req_id = f"mk_{int(time.time() * 1000)}"
            self._cmd_queue.append(
                {"req_id": req_id, "kind": "mark_moment", "moment_kind": "lowlight", "note": message, "created_ts": time.time()}
            )
            return {"ok": True, "reply": "🎯 Marked tennis Lowlight on your active recording!", "actions": ["Marked Lowlight"]}

        # Otherwise answer with local Spark VLM grounded in recent sessions & line calls
        recent = self.store.list_recent(limit=8)
        context_blob = json.dumps(recent, ensure_ascii=False)[:6000] if recent else "No recorded sessions yet."
        model_id = await self.coach.resolve_model(self._session)
        msgs: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are LineJudge, an encouraging, concrete AI Tennis Coach running locally on DGX Spark. "
                    "Use the player's recent recorded sessions, shot speeds, court placements, highlights, lowlights, "
                    "and line calls below to give concise, actionable coaching advice (2-4 sentences or short bullets).\n\n"
                    f"Recent LineJudge history:\n{context_blob}"
                ),
            }
        ]
        for h in history[-6:]:
            role = h.get("role")
            if role in ("user", "assistant") and h.get("content"):
                msgs.append({"role": role, "content": str(h["content"])[:800]})
        msgs.append({"role": "user", "content": message})

        headers = {"Content-Type": "application/json"}
        if self.spark_vlm_api_key:
            headers["Authorization"] = f"Bearer {self.spark_vlm_api_key}"

        data: dict[str, Any] = {}
        for attempt in range(2):
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": msgs,
                "temperature": 0.25,
                "max_tokens": self.spark_vlm_max_tokens,
            }
            if self.coach.is_qwen_model(model_id) and self.spark_vlm_enable_thinking is not True:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            async with self._session.post(
                f"{self.spark_vlm_url}/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=60),
            ) as resp:
                if resp.status in (400, 404) and attempt == 0:
                    model_id = await self.coach.resolve_model(self._session, force_refresh=True)
                    continue
                resp.raise_for_status()
                data = await resp.json()
                break
        reply = ((data.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
        return {"ok": True, "reply": reply or "Ready when you are — record a session and ask me anything!", "actions": []}

    async def _handle_chat(self, req: web.Request) -> web.Response:
        body = await req.json()
        message = str(body.get("message", "")).strip()
        history = body.get("history") if isinstance(body.get("history"), list) else []
        if not message:
            return web.json_response({"ok": False, "error": "message is required"}, status=400)
        res = await self._answer_coach_chat(message, history)
        return web.json_response(res)

    async def _telegram_poll_loop(self) -> None:
        if not self.telegram_bot_token:
            return
        assert self._session is not None
        allowed = set(self.telegram_chat_ids)
        while not self._stop_event.is_set():
            try:
                url = f"https://api.telegram.org/bot{self.telegram_bot_token}/getUpdates"
                async with self._session.get(
                    url,
                    params={"offset": self._tg_offset, "timeout": 25},
                    timeout=aiohttp.ClientTimeout(total=35),
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        for upd in data.get("result") or []:
                            self._tg_offset = max(self._tg_offset, int(upd.get("update_id", 0)) + 1)
                            msg = upd.get("message") or {}
                            chat_id = str((msg.get("chat") or {}).get("id", ""))
                            text = str(msg.get("text") or "").strip()
                            if not text or (allowed and chat_id not in allowed):
                                continue
                            res = await self._answer_coach_chat(text, [])
                            reply = str(res.get("reply") or "")
                            await self._tg_send_text(chat_id, reply)
                            self._chat_mirror.append(
                                {
                                    "id": f"tg_{int(time.time() * 1000)}",
                                    "text": text,
                                    "reply": reply,
                                    "actions": res.get("actions") or [],
                                    "requested_by": "Telegram / Watch",
                                }
                            )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Telegram poll hiccup: %s", exc)
                await asyncio.sleep(3)

    async def run(self) -> None:
        self._session = aiohttp.ClientSession()
        app = web.Application(client_max_size=25 * 1024 * 1024)
        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/tennis/commands/pending", self._handle_pending_commands)
        app.router.add_get("/chat/mirror", self._handle_chat_mirror)
        app.router.add_post("/tennis/command-result", self._handle_command_result)
        app.router.add_post("/tennis/auto-map", self._handle_auto_map)
        app.router.add_post("/tennis/resolve-stream", self._handle_resolve_stream)
        app.router.add_post("/tennis/archive/start", self._handle_archive_start)
        app.router.add_post("/tennis/archive/stop", self._handle_archive_stop)
        app.router.add_post("/tennis/archive/upload-chunk", self._handle_archive_upload_chunk)
        app.router.add_post("/tennis/archive/finalize-upload", self._handle_archive_finalize_upload)
        app.router.add_post("/tennis/archive/prepare-replay", self._handle_archive_prepare_replay)
        app.router.add_post("/tennis/archive/fetch-chunk", self._handle_archive_fetch_chunk)
        app.router.add_post("/tennis/archive/delete", self._handle_archive_delete)
        app.router.add_post("/tennis/archive/update", self._handle_archive_update)
        app.router.add_post("/tennis/archive/analyze", self._handle_archive_analyze)
        app.router.add_get("/tennis/archive/list", self._handle_archive_list)
        app.router.add_get("/tennis/storage/status", self._handle_storage_status)
        app.router.add_post("/tennis/storage/policy", self._handle_storage_policy)
        app.router.add_post("/tennis/storage/enforce", self._handle_storage_enforce)
        app.router.add_post("/tennis/archive/transcode-proxy", self._handle_archive_transcode_proxy)
        app.router.add_post("/tennis/training/harvest", self._handle_training_harvest)
        app.router.add_get("/tennis/training/manifest", self._handle_training_manifest)
        app.router.add_post("/tennis/line-call", self._handle_line_call)
        app.router.add_post("/tennis/analyze-session", self._handle_analyze_session)
        app.router.add_get("/tennis/history", self._handle_history)
        app.router.add_post("/chat", self._handle_chat)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, self.listen_host, self.listen_port)
        await site.start()
        logger.info("LineJudge worker listening on http://%s:%d", self.listen_host, self.listen_port)

        tg_task = asyncio.create_task(self._telegram_poll_loop(), name="telegram_poll")
        try:
            await self._stop_event.wait()
        finally:
            await self.archives.stop_all()
            tg_task.cancel()
            await asyncio.gather(tg_task, return_exceptions=True)
            await runner.cleanup()
            await self._session.close()


def main() -> None:
    logging.basicConfig(
        level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    worker = LineJudgeWorker()

    async def _runner() -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, worker.request_stop)
        await worker.run()

    asyncio.run(_runner())


if __name__ == "__main__":
    main()

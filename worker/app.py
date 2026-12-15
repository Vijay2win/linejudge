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
from tennis_coach import (
    LineCallResult,
    SparkTennisCoach,
    TennisHistoryStore,
    decode_data_url_bytes,
)

logger = logging.getLogger("linejudge.worker")


class LineJudgeWorker:
    def __init__(self) -> None:
        self.spark_vlm_url = os.environ.get("SPARK_VLM_URL", "http://127.0.0.1:8000").rstrip("/")
        self.spark_vlm_api_key = os.environ.get("SPARK_VLM_API_KEY", "").strip()
        self.spark_vlm_model = os.environ.get("SPARK_VLM_MODEL", "").strip()
        self.spark_vlm_max_tokens = int(os.environ.get("SPARK_VLM_MAX_TOKENS", "4096"))
        self.listen_host = os.environ.get("LINEJUDGE_HOST", "127.0.0.1")
        self.listen_port = int(os.environ.get("LINEJUDGE_PORT", "8096"))
        self.data_dir = Path(os.environ.get("LINEJUDGE_DATA_DIR", "/app/data"))
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.telegram_bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        raw_chats = os.environ.get("TELEGRAM_CHAT_IDS", "").strip()
        self.telegram_chat_ids = [c.strip() for c in raw_chats.split(",") if c.strip()]

        self.store = TennisHistoryStore(self.data_dir / "tennis_sessions.jsonl")
        self.coach = SparkTennisCoach(
            base_url=self.spark_vlm_url,
            api_key=self.spark_vlm_api_key,
            model=self.spark_vlm_model,
            max_tokens=self.spark_vlm_max_tokens,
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
        return web.json_response(
            {
                "ok": True,
                "service": "linejudge-worker",
                "vlm_url": self.spark_vlm_url,
                "vlm_model": model,
                "recent_sessions": len(self.store.list_recent(limit=50, kind="session")),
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
        notify_watch = bool(body.get("notify_watch", True))
        auto_watch = bool(body.get("auto_watch", False))
        raw_frames = body.get("frames") or []
        if not isinstance(raw_frames, list) or not raw_frames:
            return web.json_response({"ok": False, "error": "frames list is required"}, status=400)

        decoded: list[tuple[bytes, str]] = []
        for idx, item in enumerate(raw_frames[:12], 1):
            if isinstance(item, dict) and item.get("data_url"):
                decoded.append(
                    (decode_data_url_bytes(str(item["data_url"])), str(item.get("label") or f"frame_{idx}"))
                )
        if not decoded:
            return web.json_response({"ok": False, "error": "No valid JPEG frames"}, status=400)

        call: LineCallResult = await self.coach.analyze_line_call(
            session=self._session,
            frames=decoded,
            court_lines=court_lines,
            question=question,
            auto_watch=auto_watch,
        )
        if not (auto_watch and call.verdict == "UNCLEAR"):
            self.store.append_line_call(call, session_id=session_id)

        best_idx = max(0, min(len(decoded) - 1, call.best_frame - 1))
        best_bytes = decoded[best_idx][0]
        if auto_watch and call.verdict == "UNCLEAR":
            annotated = best_bytes
            thumb_url = ""
        else:
            boxes = call.to_detection_boxes()
            annotated = draw_bounding_boxes(best_bytes, boxes) if boxes else best_bytes
            thumb_url = make_web_thumbnail_data_url(annotated, max_width=640) or ""
        watch_msg = call.format_watch_message()

        result_dict = {
            "ok": True,
            **call.to_dict(),
            "watch_message": watch_msg,
            "snapshot_data_url": thumb_url,
        }
        fut = self._waiters.get(req_id)
        if fut and not fut.done():
            fut.set_result((result_dict, annotated))
        elif notify_watch and self.telegram_bot_token and self.telegram_chat_ids:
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
        if not isinstance(raw_frames, list) or not raw_frames:
            return web.json_response({"ok": False, "error": "frames list is required"}, status=400)

        decoded: list[tuple[bytes, float, str]] = []
        thumbs_by_idx: dict[int, str] = {}
        for idx, item in enumerate(raw_frames[:16], 1):
            if isinstance(item, dict) and item.get("data_url"):
                img_b = decode_data_url_bytes(str(item["data_url"]))
                ts_sec = float(item.get("timestamp_sec", 0.0) or 0.0)
                tag = str(item.get("tag", "")).strip()
                decoded.append((img_b, ts_sec, tag))
                t_url = make_web_thumbnail_data_url(img_b, max_width=360)
                if t_url:
                    thumbs_by_idx[idx] = t_url
        if not decoded:
            return web.json_response({"ok": False, "error": "No valid keyframes decoded"}, status=400)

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
        )
        for grp in (report.highlights, report.lowlights):
            for item in grp:
                fi = int(item.get("frame_index", 1) or 1)
                if fi in thumbs_by_idx:
                    item["thumbnail_data_url"] = thumbs_by_idx[fi]

        self.store.append_session(report)
        rep_dict = report.to_dict()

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
        payload = {
            "model": model_id,
            "messages": msgs,
            "temperature": 0.25,
            "max_tokens": self.spark_vlm_max_tokens,
        }
        async with self._session.post(
            f"{self.spark_vlm_url}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as resp:
            resp.raise_for_status()
            data = await resp.json()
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

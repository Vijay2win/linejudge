"""Outbound Apple Push Notification service (APNs) HTTP/2 client for SanaHome iOS.

Uses token-based authentication (ES256 JWT signed with an Apple `.p8` APNs Auth Key):
- 100% outbound-only from `vijay@spark` -> `api.push.apple.com` / `api.sandbox.push.apple.com`
- Zero inbound router ports, zero third-party push brokers
- Automatically caches JWTs for 45 minutes (per Apple APNs guidelines)
- Supports both `sandbox` (Xcode debug builds) and `production` (Release/TestFlight) tokens
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any, Optional

logger = logging.getLogger("linejudge_bridge.apns")

APNS_HOST_PRODUCTION = "https://api.push.apple.com"
APNS_HOST_SANDBOX = "https://api.sandbox.push.apple.com"
JWT_TTL_SECONDS = 45 * 60


@dataclass(frozen=True)
class APNsConfig:
    key_path: Optional[Path]
    key_id: str
    team_id: str
    bundle_id: str = "com.linejudge.app"

    @property
    def enabled(self) -> bool:
        return bool(
            self.key_path
            and self.key_path.exists()
            and self.key_id.strip()
            and self.team_id.strip()
            and self.bundle_id.strip()
        )


def build_apns_payload(
    title: str,
    body: str,
    *,
    tab: str = "matches",
    subtab: Optional[str] = None,
    sound: str = "default",
    badge: Optional[int] = 1,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    aps: dict[str, Any] = {
        "alert": {
            "title": title[:120],
            "body": body[:240],
        },
        "sound": sound,
        "mutable-content": 1,
    }
    if badge is not None:
        aps["badge"] = int(badge)
    payload: dict[str, Any] = {"aps": aps, "tab": tab}
    if subtab:
        payload["subtab"] = subtab
    if extra:
        for k, v in extra.items():
            if k not in ("aps", "tab", "subtab") and v is not None:
                payload[k] = v
    return payload


def apns_url_for_token(token: str, environment: str) -> str:
    host = APNS_HOST_SANDBOX if str(environment).lower() == "sandbox" else APNS_HOST_PRODUCTION
    clean_tok = token.strip().replace(" ", "")
    return f"{host}/3/device/{clean_tok}"


class APNsPushClient:
    """Async HTTP/2 client that pushes native iOS alerts to registered SanaHome devices."""

    def __init__(self, config: APNsConfig) -> None:
        self.config = config
        self._private_key: Optional[str] = None
        self._cached_jwt: Optional[str] = None
        self._cached_jwt_at: float = 0.0
        if self.config.enabled and self.config.key_path is not None:
            try:
                self._private_key = self.config.key_path.read_text(encoding="utf-8")
                logger.info(
                    "APNs push enabled for %s (team=%s, key=%s)",
                    self.config.bundle_id,
                    self.config.team_id,
                    self.config.key_id,
                )
            except Exception as exc:
                logger.warning("Could not read APNs key at %s: %s", self.config.key_path, exc)
                self._private_key = None
        else:
            logger.info(
                "APNs push inactive (add APNS_KEY_ID, APNS_TEAM_ID & secrets/apns_key.p8 to enable)"
            )

    @property
    def is_ready(self) -> bool:
        return bool(self.config.enabled and self._private_key)

    def _get_jwt(self, now: Optional[float] = None) -> str:
        import jwt

        ts = int(now if now is not None else time.time())
        if self._cached_jwt and (ts - self._cached_jwt_at) < JWT_TTL_SECONDS:
            return self._cached_jwt
        assert self._private_key is not None
        token = jwt.encode(
            {"iss": self.config.team_id, "iat": ts},
            self._private_key,
            algorithm="ES256",
            headers={"kid": self.config.key_id},
        )
        if isinstance(token, bytes):
            token = token.decode("ascii")
        self._cached_jwt = token
        self._cached_jwt_at = float(ts)
        return token

    async def send_to_devices(
        self,
        devices: list[dict[str, Any]],
        title: str,
        body: str,
        *,
        tab: str = "matches",
        subtab: Optional[str] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> tuple[int, list[str]]:
        """Send a push notification to all registered iOS devices.

        Returns `(sent_count, stale_doc_ids)` so callers can remove unregistered tokens.
        """
        if not self.is_ready or not devices:
            return 0, []

        import httpx

        jwt_token = self._get_jwt()
        payload = build_apns_payload(title, body, tab=tab, subtab=subtab, extra=extra)
        headers = {
            "authorization": f"bearer {jwt_token}",
            "apns-topic": self.config.bundle_id,
            "apns-push-type": "alert",
            "apns-priority": "10",
        }

        sent = 0
        stale_ids: list[str] = []
        async with httpx.AsyncClient(http2=True, timeout=15.0) as client:
            for dev in devices:
                tok = str(dev.get("token", "")).strip()
                if not tok:
                    continue
                env = str(dev.get("environment", "production")).strip().lower()
                url = apns_url_for_token(tok, env)
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code == 200:
                        sent += 1
                    else:
                        reason = ""
                        try:
                            reason = str((resp.json() or {}).get("reason", ""))
                        except Exception:
                            reason = resp.text[:120]
                        logger.warning(
                            "APNs rejected token %s (%s): HTTP %s %s",
                            dev.get("doc_id", tok[:10]),
                            env,
                            resp.status_code,
                            reason,
                        )
                        if resp.status_code == 410 or reason in ("Unregistered", "BadDeviceToken"):
                            doc_id = str(dev.get("doc_id", "")).strip()
                            if doc_id:
                                stale_ids.append(doc_id)
                except Exception as exc:
                    logger.warning("APNs send failed for %s: %s", dev.get("doc_id", tok[:10]), exc)
        return sent, stale_ids

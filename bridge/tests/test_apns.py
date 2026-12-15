"""Unit tests for outbound Apple Push Notification service (APNs) client."""

import asyncio
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apns import (
    APNS_HOST_PRODUCTION,
    APNS_HOST_SANDBOX,
    APNsConfig,
    APNsPushClient,
    apns_url_for_token,
    build_apns_payload,
)


def test_apns_config_disabled_when_missing_key_or_ids():
    cfg_missing = APNsConfig(key_path=None, key_id="", team_id="")
    assert cfg_missing.enabled is False

    cfg_nonexistent = APNsConfig(
        key_path=Path("/tmp/does-not-exist-sanahome.p8"),
        key_id="ABC1234567",
        team_id="7W8H9626ZT",
    )
    assert cfg_nonexistent.enabled is False


def test_apns_config_enabled_when_key_exists_and_ids_set():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".p8", delete=True) as f:
        f.write("dummy-key-content")
        f.flush()
        cfg = APNsConfig(
            key_path=Path(f.name),
            key_id="ABC1234567",
            team_id="7W8H9626ZT",
            bundle_id="com.sanahome.app",
        )
        assert cfg.enabled is True


def test_apns_url_routing_sandbox_vs_production():
    tok = "a1b2c3d4 567890ef"
    assert (
        apns_url_for_token(tok, "sandbox")
        == f"{APNS_HOST_SANDBOX}/3/device/a1b2c3d4567890ef"
    )
    assert (
        apns_url_for_token(tok, "production")
        == f"{APNS_HOST_PRODUCTION}/3/device/a1b2c3d4567890ef"
    )
    assert (
        apns_url_for_token(tok, "unknown")
        == f"{APNS_HOST_PRODUCTION}/3/device/a1b2c3d4567890ef"
    )


def test_build_apns_payload_truncation_and_deep_link():
    long_title = "T" * 200
    long_body = "B" * 400
    payload = build_apns_payload(
        long_title,
        long_body,
        tab="cameras",
        subtab="alerts",
        extra={"event_id": "evt_123", "aps": "ignored", "none_val": None},
    )
    assert len(payload["aps"]["alert"]["title"]) == 120
    assert len(payload["aps"]["alert"]["body"]) == 240
    assert payload["aps"]["sound"] == "default"
    assert payload["aps"]["mutable-content"] == 1
    assert payload["aps"]["badge"] == 1
    assert payload["tab"] == "cameras"
    assert payload["subtab"] == "alerts"
    assert payload["event_id"] == "evt_123"
    assert "none_val" not in payload


def test_apns_client_graceful_noop_when_inactive():
    client = APNsPushClient(APNsConfig(key_path=None, key_id="", team_id=""))
    assert client.is_ready is False
    sent, stale = asyncio.run(
        client.send_to_devices(
            [{"doc_id": "ios_1", "token": "deadbeef", "environment": "sandbox"}],
            "Test Alert",
            "Body",
        )
    )
    assert sent == 0
    assert stale == []

"""The Windows installer must poll the gateway's real /health schema.

Regression: the gateway's ``_send_health()`` returns
``{"ok": bool, "main": state, "aux": state}``, but the installer waited on a
``status`` field that the endpoint has never emitted. A healthy stack therefore
false-failed after the full 10-minute readiness deadline.
"""
from __future__ import annotations

import http.client
import importlib.util
import json
import re
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "scripts" / "install-windows-native-service.ps1"

SPEC = importlib.util.spec_from_file_location(
    "turbofit_gateway_windows_health",
    ROOT / "scripts" / "turbofit-gateway.py",
)
assert SPEC and SPEC.loader
GATEWAY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATEWAY)


def test_windows_installer_gateway_readiness_matches_live_health_schema(monkeypatch) -> None:
    """Serve the real gateway handler and probe it the way the installer does."""
    monkeypatch.setattr(
        GATEWAY,
        "resolve_main",
        lambda: {"alias": "bonsai-27b-1bit-128k-main", "state": "ready"},
    )
    monkeypatch.setattr(
        GATEWAY,
        "resolve_aux",
        lambda: {"alias": "shared-main", "state": "ready"},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), GATEWAY.GatewayHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        client.request("GET", "/health")
        response = client.getresponse()
        health = json.loads(response.read())
        assert response.status == 200
    finally:
        client.close()
        server.shutdown()
        server.server_close()

    # The installer reads ok/main/aux; the payload may also report the federated
    # surface (remote_models) without breaking readiness.
    assert health["ok"] is True
    assert health["main"] == "ready"
    assert health["aux"] == "ready"
    assert health["remote_models"] == 0
    assert "status" not in health, "the installer must never poll a field the endpoint lacks"
    assert "status" not in health

    installer = INSTALLER.read_text(encoding="utf-8")
    checked = set(re.findall(r"\$GatewayHealth\.(\w+)", installer))
    assert checked == {"ok"}, (
        "Windows installer gateway readiness must read the gateway's real "
        f"`ok` field, found: {sorted(checked) or ['nothing']}"
    )
    assert checked <= set(health)


def test_windows_native_route_keeps_custom_model_alias_in_gateway(monkeypatch) -> None:
    calls = []

    def backend_state(port, expected_model_id=None):
        calls.append((port, expected_model_id))
        return "ready"

    monkeypatch.setattr(GATEWAY, "backend_state", backend_state)
    state = {
        "active": "hardware-windows-native",
        "rung_id": "windows-native-qwen4-35b-a3b-iq2xs-4096",
        "routes": {
            "main": {
                "kind": "local",
                "alias": "qwen4-35b-a3b-iq2xs",
                "port": 8092,
            },
            "aux": {"kind": "shared-main"},
        },
    }

    main = GATEWAY._runtime_policy_route(state, "main")
    aux = GATEWAY._runtime_policy_route(state, "aux")

    assert calls == [(8092, "qwen4-35b-a3b-iq2xs"), (8092, "qwen4-35b-a3b-iq2xs")]
    assert main["alias"] == "qwen4-35b-a3b-iq2xs"
    assert main["runtime_profile"] == "hardware-windows-native"
    assert main["runtime_rung"] == "windows-native-qwen4-35b-a3b-iq2xs-4096"
    assert aux["alias"] == "qwen4-35b-a3b-iq2xs"
    assert aux["mode"] == "shared-main"

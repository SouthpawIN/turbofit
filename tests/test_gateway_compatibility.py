"""HTTP-level gateway compatibility tests (TF3 + TF4).

A fake local upstream captures the actual forwarded payload and returns
ordered chunks. These are synthetic transport fixtures: they prove what the
gateway forwards and streams, not model behaviour.
"""
from __future__ import annotations

import http.client
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "turbofit_gateway_compatibility",
    Path(__file__).resolve().parents[1] / "scripts/turbofit-gateway.py",
)
assert SPEC and SPEC.loader
GATEWAY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATEWAY)


class FakeUpstream(BaseHTTPRequestHandler):
    """Captures the forwarded payload; replies with scripted ordered chunks."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        captured["payload"] = json.loads(self.rfile.read(length) or b"{}")
        captured["path"] = self.path
        mode = captured.setdefault("mode", "sse")
        if mode == "reject_reasoning_effort" and "reasoning_effort" in captured["payload"]:
            body = json.dumps({
                "error": {"message": "unsupported reasoning_effort"}
            }).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if mode == "error":
            body = json.dumps({"error": {"message": "boom"}}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for chunk in captured["chunks"]:
            self.wfile.write(chunk)
            self.wfile.flush()
        self.close_connection = True


@pytest.fixture()
def fake_stack(monkeypatch):
    captured.clear()
    captured["chunks"] = [
        b'data: {"delta": "a"}\n\n',
        b'data: {"delta": "b"}\n\n',
        b'data: {"usage": {"prompt_tokens": 7, "completion_tokens": 2}}\n\n',
        b"data: [DONE]\n\n",
    ]
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), GATEWAY.GatewayHandler)
    captured["upstream_port"] = upstream.server_port
    monkeypatch.setattr(
        GATEWAY,
        "resolve_requested_profile",
        lambda _model: "active-profile",
    )
    monkeypatch.setattr(
        GATEWAY,
        "resolve_main",
        lambda: {
            "base_url": f"http://127.0.0.1:{upstream.server_port}",
            "alias": "qwen-test",
            "state": "ready",
        },
    )
    for thread in (
        threading.Thread(target=upstream.serve_forever, daemon=True),
        threading.Thread(target=gateway.serve_forever, daemon=True),
    ):
        thread.start()
    client = http.client.HTTPConnection("127.0.0.1", gateway.server_port, timeout=5)

    yield client, captured

    client.close()
    gateway.shutdown()
    upstream.shutdown()
    gateway.server_close()
    upstream.server_close()


captured: dict = {}


def post(client, payload, path="/v1/chat/completions"):
    client.request(
        "POST",
        path,
        body=json.dumps(payload),
        headers={"Content-Type": "application/json"},
    )
    return client.getresponse()


def test_tf3_effort_becomes_finite_budget_when_policy_configured(
    fake_stack, monkeypatch
):
    monkeypatch.setattr(
        GATEWAY,
        "reasoning_policy_for",
        lambda backend: {"hard_cap": 4096, "default_budget": 1024},
        raising=False,
    )
    client, captured = fake_stack
    response = post(
        client,
        {
            "model": "active:main",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"effort": "high", "enabled": True},
        },
    )
    assert response.status == 200
    response.read()
    assert captured["payload"]["thinking_budget_tokens"] == 2048


def test_tf3_no_policy_leaves_reasoning_fields_untouched(fake_stack):
    client, captured = fake_stack
    payload = {
        "model": "active:main",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning": {"effort": "high"},
    }
    response = post(client, payload)
    response.read()
    assert "thinking_budget_tokens" not in captured["payload"]


def test_forced_off_main_route_drops_generic_reasoning_effort(
    fake_stack, monkeypatch
):
    monkeypatch.setattr(GATEWAY, "MAIN_ENABLE_THINKING", False)
    client, captured = fake_stack
    captured["mode"] = "reject_reasoning_effort"
    response = post(
        client,
        {
            "model": "active:main",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium",
        },
    )
    assert response.status == 200
    response.read()
    forwarded = captured["payload"]
    assert forwarded["think"] is False
    assert forwarded["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_effort" not in forwarded


def test_explicitly_disabled_template_drops_generic_reasoning_effort(
    fake_stack, monkeypatch
):
    monkeypatch.setattr(GATEWAY, "MAIN_ENABLE_THINKING", True)
    client, captured = fake_stack
    response = post(
        client,
        {
            "model": "active:main",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "low",
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert response.status == 200
    response.read()
    forwarded = captured["payload"]
    assert forwarded["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_effort" not in forwarded


@pytest.mark.parametrize(
    ("aux_enabled", "request_controls"),
    [(True, {"think": False}), (False, {})],
)
def test_disabled_aux_route_drops_effort_and_keeps_thinking_off(
    fake_stack, monkeypatch, aux_enabled, request_controls
):
    monkeypatch.setattr(GATEWAY, "AUX_ENABLE_THINKING", aux_enabled)
    client, captured = fake_stack
    monkeypatch.setattr(
        GATEWAY,
        "resolve_aux",
        lambda: {
            "base_url": f"http://127.0.0.1:{captured['upstream_port']}",
            "alias": "aux-test",
            "state": "ready",
        },
    )
    captured["mode"] = "reject_reasoning_effort"

    response = post(
        client,
        {
            "model": "active:aux",
            "messages": [{"role": "user", "content": "hi"}],
            **request_controls,
            "reasoning_effort": "high",
        },
    )

    assert response.status == 200
    response.read()
    forwarded = captured["payload"]
    assert "reasoning_effort" not in forwarded
    assert forwarded["think"] is False
    assert forwarded["chat_template_kwargs"]["enable_thinking"] is False
    assert forwarded["chat_template_kwargs"]["thinking_mode"] == "disabled"


def test_tf3_explicit_caller_controls_are_preserved_not_squashed(
    fake_stack, monkeypatch
):
    monkeypatch.setattr(
        GATEWAY,
        "reasoning_policy_for",
        lambda backend: {"hard_cap": 4096, "default_budget": 1024},
        raising=False,
    )
    client, captured = fake_stack
    caller_kwargs = {"enable_thinking": True, "thinking_mode": "enabled"}
    response = post(
        client,
        {
            "model": "active:main",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"effort": "high", "enabled": True},
            "chat_template_kwargs": dict(caller_kwargs),
        },
    )
    response.read()
    forwarded = captured["payload"]["chat_template_kwargs"]
    assert forwarded["enable_thinking"] is True
    assert forwarded["thinking_mode"] == "enabled"


def test_tf3_explicit_budget_is_clamped_to_backend_cap(fake_stack, monkeypatch):
    monkeypatch.setattr(
        GATEWAY,
        "reasoning_policy_for",
        lambda backend: {"hard_cap": 4096, "default_budget": 1024},
        raising=False,
    )
    client, captured = fake_stack
    response = post(
        client,
        {
            "model": "active:main",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking_budget_tokens": 2_147_483_647,
        },
    )
    response.read()
    assert captured["payload"]["thinking_budget_tokens"] == 4096


def test_tf4_streaming_defaults_include_usage(fake_stack):
    client, captured = fake_stack
    response = post(
        client,
        {
            "model": "active:main",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert response.status == 200
    assert captured["payload"]["stream_options"] == {"include_usage": True}


def test_tf4_explicit_false_survives(fake_stack):
    client, captured = fake_stack
    response = post(
        client,
        {
            "model": "active:main",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": False},
        },
    )
    response.read()
    assert captured["payload"]["stream_options"]["include_usage"] is False


def test_tf4_nonstream_untouched(fake_stack):
    client, captured = fake_stack
    captured["mode"] = "error"  # any reply works; we only inspect the request
    response = post(
        client,
        {
            "model": "active:main",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert response.status in (200, 503)
    response.read()
    assert "stream_options" not in captured["payload"]


def test_stream_passthrough_delivers_ordered_chunks_usage_and_done(fake_stack):
    client, captured = fake_stack
    response = post(
        client,
        {
            "model": "active:main",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "tools": [{"type": "function", "function": {"name": "ping"}}],
        },
    )
    assert response.status == 200
    assert "text/event-stream" in response.getheader("Content-Type", "")
    body = response.read()
    lines = [line for line in body.split(b"\n") if line.startswith(b"data: ")]
    assert lines[0] == b'data: {"delta": "a"}'
    assert lines[1] == b'data: {"delta": "b"}'
    assert json.loads(lines[2][6:])["usage"]["prompt_tokens"] == 7
    assert lines[3] == b"data: [DONE]"
    # tools pass through to the upstream payload untouched
    assert captured["payload"]["tools"][0]["function"]["name"] == "ping"


def test_upstream_error_response_is_surfaced(fake_stack):
    client, captured = fake_stack
    captured["mode"] = "error"
    response = post(
        client,
        {
            "model": "active:main",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert response.status == 503
    body = json.loads(response.read())
    assert body["error"] == "no_backend"


def test_model_rewritten_to_backing_alias(fake_stack):
    client, captured = fake_stack
    response = post(
        client,
        {
            "model": "active:main",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    response.read()
    assert captured["payload"]["model"] == "qwen-test"


def test_missing_runtime_state_names_env_override(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(GATEWAY, "RUNTIME_STATE", str(tmp_path / "absent.json"))
    with caplog.at_level("ERROR", logger="gate"):
        assert GATEWAY.active_profile() is None
    assert "TURBOFIT_RUNTIME_STATE" in caplog.text

def test_catalog_alias_routes_to_external_runtime(fake_stack, monkeypatch, tmp_path):
    """A catalogue alias (Strata, vLLM) proxies to the port it declares.

    The reconciler rewrites runtime-state.json, so external runtimes only exist
    in the catalogue; the gateway must still serve the alias it advertises.
    """
    client, captured = fake_stack
    captured["mode"] = "error"  # we only inspect the forwarded payload
    external = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    threading.Thread(target=external.serve_forever, daemon=True).start()
    try:
        catalog = tmp_path / "models.yaml"
        catalog.write_text(
            "models:\n"
            "  pocket-test:\n"
            f"    port: {external.server_port}\n"
            "    role: alt\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(GATEWAY, "CATALOG", str(catalog))
        response = post(
            client,
            {"model": "pocket-test", "messages": [{"role": "user", "content": "hi"}]},
        )
        body = response.read()
        assert response.status != 400, body
        assert captured["payload"]["model"] == "pocket-test"
    finally:
        external.shutdown()
        external.server_close()


def test_catalog_alias_with_dead_port_is_not_served(fake_stack, monkeypatch, tmp_path):
    """A catalogue port nobody listens on must not shadow the unknown-model path."""
    client, _captured = fake_stack
    monkeypatch.setattr(GATEWAY, "resolve_requested_profile", lambda _model: None)
    catalog = tmp_path / "models.yaml"
    catalog.write_text(
        "models:\n  pocket-dead:\n    port: 1\n    role: alt\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(GATEWAY, "CATALOG", str(catalog))
    response = post(
        client,
        {"model": "pocket-dead", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status == 400, response.read()

"""Card admission: refuse a load the GPU cannot hold instead of crashing into OOM.

The local model's real residency is the measured peak in the resolution
(weights plus KV plus draft state), not the weights buffer alone. A launch that
cannot fit must refuse with a named residency state before anything is spawned
-- never start llama-server into a CUDA OOM retry loop -- and the refusal must
survive the controller's own observation ticks so an operator can read it.
"""
from __future__ import annotations

import importlib.util
import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from turbofit_runtime import native_lifecycle
from turbofit_runtime.gpu import GPUSample
from turbofit_runtime.native_backend import (
    InsufficientVRAMError,
    NativeRuntimeBackend,
    OwnedRuntime,
)
from turbofit_runtime.profile_io import load_yaml_profile
from turbofit_runtime.recipes import RecipeBook
from turbofit_runtime.reconciler import ReconcilerState
from turbofit_runtime.routes import load_runtime_resolutions

ROOT = Path(__file__).parents[1]
REQUIRED_MB = 19000
MARGIN_MB = 1024

SPEC = importlib.util.spec_from_file_location(
    "gateway_vram_admission", ROOT / "scripts/turbofit-gateway.py"
)
assert SPEC and SPEC.loader
GATEWAY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATEWAY)


def sample(free_mb: dict[int, int]):
    return tuple(
        GPUSample(gpu=index, total_mb=24576, used_mb=24576 - free, free_mb=free,
                  utilization_pct=0)
        for index, free in free_mb.items()
    )


def backend(tmp_path: Path, *, free_mb: dict[int, int]):
    """The shipped 24GB profile, with card-0 residency pinned to REQUIRED_MB."""
    profile = load_yaml_profile(ROOT / "runtime-profiles/24gb.yaml")
    rung = profile.rungs[0]
    base = load_runtime_resolutions(ROOT / "runtime-profiles/runtime-resolutions.json")
    roles = {role: dict(item) for role, item in base[profile.id][rung.id].items()}
    for item in roles.values():
        item["expected_vram_mb"] = REQUIRED_MB
    runtime = NativeRuntimeBackend(
        profile=profile,
        resolutions={profile.id: {rung.id: roles}},
        recipe_book=RecipeBook.load(ROOT / "references/model-recipes.json", backend_name="cpu"),
        route_state_path=tmp_path / "routes.json",
        state_dir=tmp_path / "native",
        manager_port=8092,
        current_state=ReconcilerState(profile.id, 0, "local:main", "local:main"),
        verification_timeout_s=0,
        vram_probe=lambda: sample(free_mb),
        vram_margin_mb=MARGIN_MB,
    )
    return runtime, rung, roles


def test_shortfall_refuses_before_spawning_anything(tmp_path: Path) -> None:
    """RED before the gate: the wake spawned llama-server and failed later."""
    runtime, _rung, roles = backend(tmp_path, free_mb={0: 5291, 1: 24576})
    spawned: list[str] = []

    def fake_start(component):
        spawned.append(component.role)
        return OwnedRuntime(role=component.role, pid=4242, alias=component.alias,
                            port=component.port, command=tuple(component.command))

    runtime._start = fake_start

    with pytest.raises(InsufficientVRAMError) as raised:
        runtime.ensure_role("main")

    assert spawned == [], "a refused load must not start a child process"
    message = str(raised.value)
    assert "insufficient VRAM" in message
    assert "19000 MiB" in message and "5291 MiB free" in message
    assert raised.value.residency_state == native_lifecycle.INSUFFICIENT_VRAM
    assert raised.value.gpu == 0
    assert raised.value.required_mb == REQUIRED_MB
    assert raised.value.margin_mb == MARGIN_MB
    assert raised.value.free_mb == 5291
    assert raised.value.alias == roles["main"]["model_tag"]


def test_room_on_the_card_still_launches(tmp_path: Path) -> None:
    runtime, _rung, roles = backend(tmp_path, free_mb={0: 24576, 1: 24576})
    spawned: list[str] = []

    def fake_start(component):
        spawned.append(component.role)
        owned = OwnedRuntime(role=component.role, pid=4242, alias=component.alias,
                            port=component.port, command=tuple(component.command))
        runtime._owned[component.role] = owned
        return owned

    runtime._start = fake_start
    runtime._healthy = lambda runtime: True
    runtime._is_owned = lambda runtime: True

    runtime.ensure_role("main")

    assert spawned == ["main"]
    assert runtime._owned["main"].alias == roles["main"]["model_tag"]


def test_margin_is_part_of_the_threshold(tmp_path: Path) -> None:
    """Exactly enough for the model but not for the margin is still a refusal."""
    runtime, _rung, _roles = backend(tmp_path, free_mb={0: REQUIRED_MB + 1, 1: 24576})
    runtime._start = lambda component: pytest.fail("must not spawn without the margin")

    with pytest.raises(InsufficientVRAMError):
        runtime.ensure_role("main")


def test_unreadable_card_is_not_evidence_of_shortage(tmp_path: Path) -> None:
    """A probe that cannot see the card keeps the previous launch behaviour."""
    runtime, _rung, _roles = backend(tmp_path, free_mb={1: 24576})
    spawned: list[str] = []

    def fake_start(component):
        spawned.append(component.role)
        owned = OwnedRuntime(role=component.role, pid=4242, alias=component.alias,
                            port=component.port, command=tuple(component.command))
        runtime._owned[component.role] = owned
        return owned

    runtime._start = fake_start
    runtime._healthy = lambda runtime: True
    runtime._is_owned = lambda runtime: True

    runtime.ensure_role("main")

    assert spawned == ["main"]


def test_refusal_becomes_a_readable_residency_state(tmp_path: Path) -> None:
    """The wake publishes insufficient-vram and it survives an observe tick."""
    lifecycle = native_lifecycle.IdleLifecycle(state_dir=tmp_path / "native")
    runtime, rung, roles = backend(tmp_path, free_mb={0: 5291, 1: 24576})
    runtime._start = lambda component: pytest.fail("must not spawn below threshold")

    with pytest.raises(InsufficientVRAMError):
        lifecycle.wake("main", lambda: runtime.ensure_role("main"))

    published = lifecycle.status()["roles"]["main"]
    assert published["residency"] == native_lifecycle.INSUFFICIENT_VRAM
    assert "insufficient VRAM" in published["residency_message"]

    # The controller's own observation of a role with no owned process reports
    # "unknown"; the refusal must not be erased while the same recipe is bound.
    lifecycle.observe({"main": {"backing_model": roles["main"]["model_tag"],
                                "context_length": int(rung.context),
                                "residency": "unknown"}})

    published = lifecycle.status()["roles"]["main"]
    assert published["residency"] == native_lifecycle.INSUFFICIENT_VRAM
    assert "insufficient VRAM" in published["residency_message"]


def test_observe_clears_the_reason_once_the_role_is_ready(tmp_path: Path) -> None:
    lifecycle = native_lifecycle.IdleLifecycle(state_dir=tmp_path / "native")
    runtime, rung, roles = backend(tmp_path, free_mb={0: 5291, 1: 24576})
    runtime._start = lambda component: pytest.fail("must not spawn below threshold")

    with pytest.raises(InsufficientVRAMError):
        lifecycle.wake("main", lambda: runtime.ensure_role("main"))

    lifecycle.observe({"main": {"backing_model": roles["main"]["model_tag"],
                                "context_length": int(rung.context),
                                "residency": "ready"}})

    published = lifecycle.status()["roles"]["main"]
    assert published["residency"] == "ready"
    assert "residency_message" not in published


def test_off_port_gateway_reports_the_refusal(tmp_path: Path, monkeypatch) -> None:
    """The refusal is readable from the catalogue a caller actually queries."""
    alias = "Exact/Main:Q4"
    state = tmp_path / "runtime-state.json"
    state.write_text(json.dumps({
        "active": "admission-test",
        "routes": {"main": {"kind": "local", "alias": alias, "context_length": 4096},
                   "aux": {"kind": "shared-main", "alias": alias}},
    }))
    monkeypatch.setattr(GATEWAY, "RUNTIME_STATE", str(state))

    refusal = InsufficientVRAMError(
        f"insufficient VRAM for {alias} on GPU0: needs {REQUIRED_MB} MiB plus "
        f"{MARGIN_MB} MiB margin, 5291 MiB free; refusing to load",
        role="main", alias=alias, context_length=4096, gpu=0,
        required_mb=REQUIRED_MB, margin_mb=MARGIN_MB, free_mb=5291,
    )
    lifecycle = native_lifecycle.IdleLifecycle(state_dir=tmp_path / "native")

    def refuse():
        raise refusal

    with pytest.raises(InsufficientVRAMError):
        lifecycle.wake("main", refuse)

    endpoint = native_lifecycle.LifecycleEndpoint(lifecycle, ensure_ready=lambda role: None)
    endpoint.start()
    monkeypatch.setenv("TURBOFIT_LIFECYCLE_REQUIRED", "1")
    monkeypatch.setenv("TURBOFIT_NATIVE_STATE", str(lifecycle.state_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), GATEWAY.GatewayHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = HTTPConnection(*server.server_address, timeout=5)
        try:
            connection.request("GET", "/v1/models/auto")
            response = connection.getresponse()
            model = json.loads(response.read())
        finally:
            connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        endpoint.stop()

    assert response.status == 200
    assert model["metadata"]["residency"] == "insufficient-vram"
    assert "insufficient VRAM" in model["metadata"]["residency_message"]
    assert model["metadata"]["backing_model"] == alias


def test_activate_local_refuses_before_reset_or_start(tmp_path: Path) -> None:
    """A rung that cannot fit must not tear down the currently serving model."""
    runtime, rung, _roles = backend(tmp_path, free_mb={0: 5291, 1: 24576})
    events: list[str] = []
    runtime.reset_managed = lambda: events.append("reset")
    runtime._start = lambda component: events.append(f"start:{component.role}")

    with pytest.raises(InsufficientVRAMError):
        runtime.activate_local(rung.id)

    assert events == []


def test_missing_expected_vram_mb_leaves_launch_unchecked(tmp_path: Path) -> None:
    """Without expected_vram_mb in the resolution, admission does not invent a cap."""
    profile = load_yaml_profile(ROOT / "runtime-profiles/24gb.yaml")
    rung = profile.rungs[0]
    base = load_runtime_resolutions(ROOT / "runtime-profiles/runtime-resolutions.json")
    roles = {role: {k: v for k, v in item.items() if k != "expected_vram_mb"}
             for role, item in base[profile.id][rung.id].items()}
    runtime = NativeRuntimeBackend(
        profile=profile,
        resolutions={profile.id: {rung.id: roles}},
        recipe_book=RecipeBook.load(ROOT / "references/model-recipes.json", backend_name="cpu"),
        route_state_path=tmp_path / "routes.json",
        state_dir=tmp_path / "native",
        manager_port=8092,
        current_state=ReconcilerState(profile.id, 0, "local:main", "local:main"),
        verification_timeout_s=0,
        vram_probe=lambda: sample({0: 100, 1: 24576}),
        vram_margin_mb=MARGIN_MB,
    )
    spawned: list[str] = []

    def fake_start(component):
        spawned.append(component.role)
        owned = OwnedRuntime(role=component.role, pid=4242, alias=component.alias,
                            port=component.port, command=tuple(component.command))
        runtime._owned[component.role] = owned
        return owned

    runtime._start = fake_start
    runtime._healthy = lambda runtime: True
    runtime._is_owned = lambda runtime: True

    runtime.ensure_role("main")

    assert spawned == ["main"]

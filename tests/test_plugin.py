from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]


def _load_plugin_module():
    spec = importlib.util.spec_from_file_location(
        "turbofit_plugin",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_installed_plugin_imports_without_project_pythonpath() -> None:
    code = f"""
import importlib.util
import sys
from pathlib import Path
root = Path({str(ROOT)!r})
spec = importlib.util.spec_from_file_location(
    'turbofit', root / '__init__.py', submodule_search_locations=[str(root)]
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert callable(module.register)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_configure_hermes_registers_named_provider_and_primary_model() -> None:
    from plugin_tools import configure_hermes

    original = {
        "custom_providers": [
            {
                "name": "other",
                "base_url": "http://example.test/v1",
                "api_key": "secret",
                "models": {"model-a": {}},
            }
        ],
        "model": {"provider": "nous", "default": "some-model"},
    }

    configured = configure_hermes(
        original,
        primary=True,
        fallback=False,
        base_url="http://127.0.0.1:8091/v1",
    )

    assert configured is not original
    assert configured["custom_providers"] == original["custom_providers"]
    assert configured["providers"]["turbofit"] == {
        "name": "TurboFit",
        "api": "http://127.0.0.1:8091/v1",
        "api_key": "not-needed",
        "transport": "chat_completions",
        "default_model": "auto",
        "models": {"auto": {}, "active:main": {}, "active:aux": {}},
    }
    assert configured["model"]["provider"] == "custom:turbofit"
    assert configured["model"]["default"] == "auto"
    assert original["custom_providers"][-1]["name"] == "other"


def test_remote_private_and_tailnet_provider_endpoints_are_normalized() -> None:
    from plugin_tools import _validated_base_url

    assert _validated_base_url("http://192.168.1.50:8091") == "http://192.168.1.50:8091/v1"
    assert _validated_base_url("http://mac-name.example-tailnet.ts.net:8091/v1") == "http://mac-name.example-tailnet.ts.net:8091/v1"
    assert _validated_base_url("https://mac-name.example.com:9443") == "https://mac-name.example.com:9443/v1"


def test_public_plain_http_provider_endpoint_is_rejected() -> None:
    import pytest
    from plugin_tools import _validated_base_url

    with pytest.raises(ValueError, match="loopback or a Tailscale address"):
        _validated_base_url("http://model.example.com:8091")


def test_configure_hermes_writes_matching_main_aux_context() -> None:
    from plugin_tools import configure_hermes

    configured = configure_hermes(
        {},
        primary=True,
        fallback=False,
        base_url="http://127.0.0.1:8091/v1",
        context_length=131072,
    )

    models = configured["providers"]["turbofit"]["models"]
    assert models["auto"]["context_length"] == 131072
    assert models["active:main"]["context_length"] == 131072
    assert models["active:aux"]["context_length"] == 131072
    assert configured["model"]["context_length"] == 131072
    assert configured["auxiliary"]["compression"] == {
        "provider": "custom:turbofit",
        "model": "active:aux",
        "context_length": 131072,
    }


def test_configure_hermes_rebinds_turbofit_compression_to_main_when_not_primary() -> None:
    from plugin_tools import configure_hermes

    configured = configure_hermes(
        {
            "model": {"provider": "xai-oauth", "default": "grok-4.6", "context_length": 500000},
            "auxiliary": {
                "compression": {
                    "provider": "custom:turbofit",
                    "model": "active:aux",
                    "base_url": "http://127.0.0.1:8091/v1",
                }
            },
        },
        primary=False,
        fallback=True,
        base_url="http://127.0.0.1:8091/v1",
    )

    assert configured["auxiliary"]["compression"]["provider"] == "xai-oauth"
    assert configured["auxiliary"]["compression"]["model"] == "grok-4.6"
    assert configured["auxiliary"]["compression"]["context_length"] == 500000
    assert "base_url" not in configured["auxiliary"]["compression"]


def test_configure_hermes_fallback_is_idempotent_and_removable() -> None:
    from plugin_tools import configure_hermes

    config = {
        "fallback_providers": [
            {"provider": "nous", "model": "some-cloud-model"},
            {"provider": "custom:turbofit", "model": "old"},
        ]
    }
    enabled = configure_hermes(config, primary=False, fallback=True)
    enabled_again = configure_hermes(enabled, primary=False, fallback=True)

    assert enabled_again["fallback_providers"] == [
        {"provider": "nous", "model": "some-cloud-model"},
        {
            "provider": "custom:turbofit",
            "model": "auto",
        },
    ]

    disabled = configure_hermes(enabled_again, primary=False, fallback=False)
    assert disabled["fallback_providers"] == [
        {"provider": "nous", "model": "some-cloud-model"}
    ]


def test_configure_hermes_accepts_an_explicit_user_fallback_chain() -> None:
    from plugin_tools import configure_hermes

    chain = [
        {"provider": "custom:turbofit", "model": "auto"},
        {"provider": "nous", "model": "deepseek-ai/DeepSeek-V3"},
    ]

    configured = configure_hermes({}, fallback_chain=chain)

    assert configured["fallback_providers"] == chain
    assert configured["fallback_providers"] is not chain


def test_configure_hermes_rejects_secrets_in_user_fallback_chain() -> None:
    import pytest
    from plugin_tools import configure_hermes

    with pytest.raises(ValueError, match="provider and model"):
        configure_hermes({}, fallback_chain=[{
            "provider": "nous", "model": "model", "api_key": "secret",
        }])


def test_plain_http_provider_url_is_limited_to_loopback_or_tailnet() -> None:
    import pytest

    from plugin_tools import configure_hermes

    with pytest.raises(ValueError, match="Tailscale"):
        configure_hermes({}, base_url="http://example.com/v1")
    with pytest.raises(ValueError, match="Tailscale"):
        configure_hermes({}, base_url="http://8.8.8.8:8091/v1")

    assert configure_hermes({}, base_url="http://192.168.1.101:8091/v1")[
        "providers"
    ]["turbofit"]["api"] == "http://192.168.1.101:8091/v1"
    assert configure_hermes({}, base_url="http://100.100.10.20:8091/v1")[
        "providers"
    ]["turbofit"]["api"] == "http://100.100.10.20:8091/v1"


def test_status_includes_tailnet_publication_state(monkeypatch) -> None:
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})
    monkeypatch.setattr(plugin_tools, "tailnet_status", lambda: {
        "available": True,
        "connected": True,
        "dns_name": "host.example.ts.net",
        "serve": {},
        "error": None,
    })

    status = plugin_tools.status_snapshot({}, probe=False)

    assert status["tailnet"]["connected"] is True
    assert status["tailnet"]["dns_name"] == "host.example.ts.net"
    assert status["hardware"] is None


def test_apply_configuration_can_publish_tailnet_and_use_remote_provider_url(monkeypatch) -> None:
    import types
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})

    saved: list[dict] = []
    hermes_package = types.ModuleType("hermes_cli")
    hermes_config = types.ModuleType("hermes_cli.config")
    setattr(hermes_config, "load_config", lambda: {})
    setattr(hermes_config, "save_config", lambda config, merge_existing=False: saved.append(config))
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_package)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_config)
    monkeypatch.setattr(plugin_tools, "ensure_tailnet", lambda **_: {
        "ok": True,
        "dashboard_url": "https://host.example.ts.net:9444/",
        "provider_base_url": "https://host.example.ts.net:9443/v1",
    })

    result = plugin_tools.apply_configuration(
        primary=True,
        fallback=True,
        profile=None,
        base_url=None,
        publish_tailnet_routes=True,
    )

    assert result["tailnet"]["dashboard_url"] == "https://host.example.ts.net:9444/"
    assert saved[0]["providers"]["turbofit"]["api"] == "https://host.example.ts.net:9443/v1"
    chain = saved[0]["fallback_providers"]
    assert {"provider": "custom:turbofit", "model": "auto"} in chain
    assert {"provider": "nous", "model": "stealth/ox-alpha"} in chain
    assert {"provider": "nous", "model": "stepfun/step-3.7-flash:free"} in chain
    assert {"provider": "nous", "model": "tencent/hy3:free"} in chain
    assert {"provider": "nous", "model": "poolside/laguna-s-2.1:free"} in chain
    assert {"provider": "nous", "model": "poolside/laguna-xs-2.1:free"} in chain
    assert not any("hermes" in str(item.get("model", "")).lower() for item in chain)
    assert not any("nvidia" in str(item).lower() or "nim" in str(item).lower() for item in chain)


def test_install_turbosouth_profile_uses_current_github_distribution(monkeypatch, tmp_path: Path) -> None:
    import types
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})
    monkeypatch.setattr(plugin_tools, "probe_distribution_source", lambda url: None)

    calls = []
    profile = tmp_path / "profiles" / "turbosouth"
    monkeypatch.setattr(plugin_tools.shutil, "which", lambda name: "/usr/bin/hermes" if name == "hermes" else None)

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        profile.mkdir(parents=True, exist_ok=True)
        (profile / "distribution.yaml").write_text("name: turbosouth\nversion: 2.1.0\n")
        return types.SimpleNamespace(returncode=0, stdout="installed", stderr="")

    monkeypatch.setattr(plugin_tools.subprocess, "run", fake_run)

    result = plugin_tools.install_turbosouth_profile(hermes_home=tmp_path)

    assert calls[0][0] == [
        "/usr/bin/hermes", "profile", "install", "https://github.com/SouthpawIN/turbosouth.git",
        "--name", "turbosouth", "--yes",
    ]
    assert calls[0][1]["env"]["HERMES_HOME"] == str(tmp_path)
    assert result["source"] == "https://github.com/SouthpawIN/turbosouth.git"
    assert result["updated"] is False
    assert result["version"] == "2.1.0"


def test_install_turbosouth_profile_updates_github_distribution_and_preserves_user_state(monkeypatch, tmp_path: Path) -> None:
    import types
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})

    calls = []
    profile = tmp_path / "profiles" / "turbosouth"
    profile.mkdir(parents=True, exist_ok=True)
    (profile / "distribution.yaml").write_text("name: turbosouth\nversion: 2.0.0\n")
    user_memory = profile / "memories" / "USER.md"
    user_memory.parent.mkdir()
    user_memory.write_text("keep me")
    monkeypatch.setattr(plugin_tools.shutil, "which", lambda name: "/usr/bin/hermes" if name == "hermes" else None)

    def fake_run(command, **kwargs):
        calls.append(command)
        (profile / "distribution.yaml").write_text("name: turbosouth\nversion: 2.1.0\n")
        return types.SimpleNamespace(returncode=0, stdout="updated", stderr="")

    monkeypatch.setattr(plugin_tools.subprocess, "run", fake_run)

    result = plugin_tools.install_turbosouth_profile(hermes_home=tmp_path)

    assert calls[0] == ["/usr/bin/hermes", "profile", "update", "turbosouth", "--yes"]
    assert result["updated"] is True
    assert result["version"] == "2.1.0"
    assert user_memory.read_text() == "keep me"


def test_install_turbosouth_profile_reports_a_missing_distribution_before_git(
    monkeypatch, tmp_path: Path
) -> None:
    """A 404 distribution must not surface as a raw `git clone` failure."""
    import plugin_tools

    monkeypatch.setattr(plugin_tools.shutil, "which", lambda name: "/usr/bin/hermes" if name == "hermes" else None)
    monkeypatch.setenv(
        "TURBOFIT_TURBOSOUTH_SOURCE",
        "https://github.com/SouthpawIN/turbosouth-distribution-does-not-exist.git",
    )

    def must_not_run(*args, **kwargs):
        raise AssertionError("install must not shell out to git for an absent repository")

    monkeypatch.setattr(plugin_tools.subprocess, "run", must_not_run)

    with pytest.raises(RuntimeError) as excinfo:
        plugin_tools.install_turbosouth_profile(hermes_home=tmp_path)

    message = str(excinfo.value)
    assert "not reachable" in message
    assert "TURBOFIT_TURBOSOUTH_SOURCE" in message


def test_distribution_source_is_overridable(monkeypatch) -> None:
    import plugin_tools

    monkeypatch.setenv("TURBOFIT_TURBOSOUTH_SOURCE", "https://github.com/example/turbosouth-mirror.git")
    assert plugin_tools.distribution_source() == "https://github.com/example/turbosouth-mirror.git"

    monkeypatch.delenv("TURBOFIT_TURBOSOUTH_SOURCE")
    assert plugin_tools.distribution_source() == plugin_tools.TURBOSOUTH_DISTRIBUTION


def test_readme_prominently_includes_turbosouth_and_reciprocal_install() -> None:
    text = (ROOT / "README.md").read_text()

    assert "## TurboSouth" in text or "## TurboSouth" in text
    assert "https://github.com/SouthpawIN/turbosouth" in text
    assert "Install TurboSouth" in text or "Install TurboSouth" in text
    assert "TurboSouth installs TurboFit" in text or "TurboSouth installs Turbofit when it is missing" in text


def test_install_desktop_plugin_copies_native_desktop_surface(tmp_path: Path) -> None:
    from plugin_tools import install_desktop_plugin

    result = install_desktop_plugin(hermes_home=tmp_path)
    installed = tmp_path / "desktop-plugins" / "turbofit" / "plugin.js"

    assert result["installed"] is True
    assert installed.is_file()
    text = installed.read_text()
    assert "ROUTES_AREA" in text
    assert "SIDEBAR_NAV_AREA" in text
    assert "api.rest('/configure'" in text


def test_dashboard_hardware_summary_marks_partial_inventory_unavailable() -> None:
    from plugin_tools import _hardware_summary

    summary = _hardware_summary({
        "host": {
            "system_ram_mb": 65536,
            "host_usable_memory_mb": 61440,
            "total_vram_mb": None,
            "total_usable_memory_mb": None,
            "topology_key": None,
        },
        "gpus": [],
    })

    assert summary is not None
    assert summary["inventory_available"] is False


def test_dashboard_hardware_summary_includes_usable_capacity() -> None:
    from plugin_tools import _hardware_summary

    summary = _hardware_summary({
        "host": {
            "system_ram_mb": 65536,
            "host_usable_memory_mb": 61440,
            "total_vram_mb": 8192,
            "total_usable_memory_mb": 69632,
            "topology_key": "windows-amd-vulkan-8gb",
        },
        "gpus": [],
    })

    assert summary is not None
    assert summary["inventory_available"] is True
    assert summary["total_usable_memory_mb"] == 69632


def test_dashboard_gauge_never_shows_live_memory_above_its_scale() -> None:
    text = (ROOT / "desktop" / "plugin.js").read_text()
    start = text.index("function gaugeSpanGb(")
    end = text.index("\n}\n", start) + 2
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the dashboard gauge helper")

    code = text[start:end] + """
const assert = require('node:assert/strict')
assert.equal(gaugeSpanGb({}, { total_usable_memory_mb: 69632 }, 62464), 72)
assert.equal(gaugeSpanGb({}, { system_ram_mb: 65536 }, 62464), 64)
assert.equal(gaugeSpanGb({}, {}, 62464), 64)
assert.equal(gaugeSpanGb({ total_usable_memory_mb: 32768 }, {}, 62464), 64)
assert.equal(gaugeSpanGb({}, {}, null), 32)
"""
    result = subprocess.run([node, "-e", code], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_desktop_plugin_source_has_status_recommendation_and_fallback_controls() -> None:
    text = (ROOT / "desktop" / "plugin.js").read_text()

    assert "api.rest('/status'" in text
    assert "api.rest('/combinations'" in text
    assert "Manual —" in text
    assert "Main model" in text
    assert "Auxiliary model" in text
    assert "Context length" in text
    assert "api.rest(`/recommendations?" in text
    assert "fallback_chain" in text
    assert "Nous keyless free" in text
    assert "Your subscriptions" in text
    assert "Auto scale down / up" in text
    assert "Speed" in text
    assert "Ordered provider/model JSON" not in text
    assert "publish_tailnet" in text
    assert "install_turbosouth" in text or "install_turbosouth" in text
    assert "install_native" in text
    assert "install_freetoken" in text
    assert "install_lemonade" in text
    assert "Dashboard Tailnet HTTPS port" in text
    assert "Provider Tailnet HTTPS port" in text
    assert "ScoreBar" in text
    assert "api.rest('/shift'" in text
    assert "api.rest('/update'" in text
    assert "Shift up" in text
    assert "Serve on Tailscale" in text
    assert "api.rest('/serve'" in text
    assert "api.rest('/smoke'" in text
    assert "Smoke local runtime" in text
    assert "This is not a promotion benchmark" in text
    assert "api.rest('/local-models'" in text
    assert "New model recommended" in text
    assert "Archive old model" in text
    assert "Delete old model" in text
    assert "Keep both" in text
    assert "api.rest('/retire-model'" in text
    assert "Audition engines" in text
    assert "api.rest(`/audition?" in text
    assert "Engine audition" in text
    assert "Promise.allSettled" in text
    assert "Dashboard data unavailable" in text
    assert "Live memory unavailable" in text
    assert "Recommendations unavailable until TurboFit data can be loaded" in text


def test_dashboard_telemetry_preserves_missing_values_as_unavailable() -> None:
    text = (ROOT / "desktop" / "plugin.js").read_text()

    assert "liveGb !== null && liveGb !== undefined" in text
    assert "value: hasGpuUsage ? gpuUsedMb : null" in text
    assert "status && status.usage ? status.usage.tps : null" in text
    assert "status.usage.host.host_usable_memory_mb : null" in text
    assert "hostUsage.host_usable_memory_mb" in text
    assert "liveGb: liveUsableMb === null ? null : liveUsableMb / 1024" in text
    assert "const liveUsableMb = hostUsableMb ?? gpuFreeMb" in text
    assert "loadingDashboard ? 'scanning' : 'unavailable'" in text
    assert "children: 'Retry dashboard data'" in text
    assert "setLoadingDashboard(true)" in text


def test_apply_configuration_can_install_bundled_turbosouth(monkeypatch) -> None:
    import types
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})

    hermes_package = types.ModuleType("hermes_cli")
    hermes_config = types.ModuleType("hermes_cli.config")
    setattr(hermes_config, "load_config", lambda: {})
    setattr(hermes_config, "save_config", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_package)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_config)
    monkeypatch.setattr(plugin_tools, "install_turbosouth_profile", lambda: {
        "installed": True, "updated": False, "profile": "turbosouth", "path": "/profiles/turbosouth"
    })

    result = plugin_tools.apply_configuration(
        primary=False,
        fallback=None,
        profile=None,
        base_url=None,
        install_turbosouth=True,
    )

    assert result["turbosouth"]["installed"] is True


def test_apply_configuration_can_install_lemonade_runtime(monkeypatch) -> None:
    import types
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})

    hermes_package = types.ModuleType("hermes_cli")
    hermes_config = types.ModuleType("hermes_cli.config")
    setattr(hermes_config, "load_config", lambda: {})
    setattr(hermes_config, "save_config", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_package)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_config)
    monkeypatch.setattr(plugin_tools, "install_lemonade_runtime", lambda: {
        "status": "verified", "version": "11.5.1"
    })

    result = plugin_tools.apply_configuration(
        primary=False,
        fallback=None,
        profile=None,
        base_url="http://127.0.0.1:13305/api/v1",
        install_lemonade=True,
    )

    assert result["lemonade"] == {"status": "verified", "version": "11.5.1"}


def test_apply_configuration_activates_managed_apple_mlx_stack(monkeypatch) -> None:
    import types
    import plugin_tools
    from turbofit_runtime.hardware import AcceleratorDevice, HardwareFingerprint

    hardware = HardwareFingerprint(
        os="darwin",
        architecture="arm64",
        system_ram_mb=128 * 1024,
        devices=(AcceleratorDevice(
            index=0,
            uuid="apple-unified-memory",
            name="Apple Silicon Unified Memory",
            vendor="apple",
            backend="metal",
            memory_total_mb=120 * 1024,
            compute_capability=None,
            bus_id=None,
        ),),
    )
    hermes_package = types.ModuleType("hermes_cli")
    hermes_config = types.ModuleType("hermes_cli.config")
    setattr(hermes_config, "load_config", lambda: {})
    setattr(hermes_config, "save_config", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_package)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_config)
    monkeypatch.setattr(plugin_tools, "probe_hardware", lambda: hardware, raising=False)
    monkeypatch.setattr(
        plugin_tools,
        "ensure_recommended_models",
        lambda **kwargs: {"ok": True, "families": kwargs["families"], "artifacts": []},
    )
    monkeypatch.setattr(
        plugin_tools,
        "install_mlx_runtime",
        lambda: {"status": "verified", "versions": {"mlx-lm": "0.31.3"}},
        raising=False,
    )
    monkeypatch.setattr(
        plugin_tools,
        "install_native_runtime",
        lambda **kwargs: {"status": "verified"},
        raising=False,
    )
    monkeypatch.setattr(
        plugin_tools,
        "activate_apple_mlx_stack",
        lambda: {"ok": True, "engine": "mlx", "gateway": "ready"},
        raising=False,
    )
    monkeypatch.setattr(
        plugin_tools,
        "select_profile",
        lambda _profile: (_ for _ in ()).throw(AssertionError("GGUF profile must not be selected")),
    )

    result = plugin_tools.apply_configuration(
        primary=False,
        fallback=None,
        profile="auto",
        base_url=None,
        install_native=True,
    )

    assert result["models"]["families"] == ["qwen3-8-27b-gsq-rco-iq3s"]
    assert result["mlx_runtime"]["status"] == "verified"
    assert result["selection"]["engine"] == "mlx"


def test_apply_configuration_requires_explicit_native_install_for_apple_mlx(monkeypatch) -> None:
    import types
    import plugin_tools
    from turbofit_runtime.hardware import AcceleratorDevice, HardwareFingerprint

    hardware = HardwareFingerprint(
        os="darwin", architecture="arm64", system_ram_mb=128 * 1024,
        devices=(AcceleratorDevice(
            index=0, uuid="apple-unified-memory", name="Apple Unified Memory",
            vendor="apple", backend="metal", memory_total_mb=120 * 1024,
            compute_capability=None, bus_id=None,
        ),),
    )
    hermes_package = types.ModuleType("hermes_cli")
    hermes_config = types.ModuleType("hermes_cli.config")
    setattr(hermes_config, "load_config", lambda: {})
    setattr(hermes_config, "save_config", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_package)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_config)
    monkeypatch.setattr(plugin_tools, "probe_hardware", lambda: hardware)
    monkeypatch.setattr(
        plugin_tools,
        "ensure_recommended_models",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("must fail before download")),
    )

    with pytest.raises(ValueError, match="install_native=true"):
        plugin_tools.apply_configuration(
            primary=False, fallback=None, profile="auto", base_url=None,
        )


def test_apply_configuration_blocks_unpinned_lower_memory_apple_mlx(monkeypatch) -> None:
    import plugin_tools
    from turbofit_runtime.hardware import AcceleratorDevice, HardwareFingerprint

    hardware = HardwareFingerprint(
        os="darwin", architecture="arm64", system_ram_mb=32 * 1024,
        devices=(AcceleratorDevice(
            index=0, uuid="apple-unified-memory", name="Apple Unified Memory",
            vendor="apple", backend="metal", memory_total_mb=30 * 1024,
            compute_capability=None, bus_id=None,
        ),),
    )
    families = plugin_tools.recommended_artifact_families(hardware=hardware)
    # GSQ-RCO is the pinned Apple Silicon model
    assert families[0] in ("qwen3-8-27b-gsq-rco-iq3s", "qwen3-8-27b-gsq-rco-iq3xxs")


def test_apple_mlx_activation_failure_restores_previous_hermes_config(monkeypatch) -> None:
    import types
    import plugin_tools
    from turbofit_runtime.hardware import AcceleratorDevice, HardwareFingerprint

    hardware = HardwareFingerprint(
        os="darwin", architecture="arm64", system_ram_mb=128 * 1024,
        devices=(AcceleratorDevice(
            index=0, uuid="apple-unified-memory", name="Apple Unified Memory",
            vendor="apple", backend="metal", memory_total_mb=120 * 1024,
            compute_capability=None, bus_id=None,
        ),),
    )
    original = {"model": {"default": "old-model", "provider": "old-provider"}}
    saved = []
    hermes_package = types.ModuleType("hermes_cli")
    hermes_config = types.ModuleType("hermes_cli.config")
    setattr(hermes_config, "load_config", lambda: original)
    setattr(hermes_config, "save_config", lambda value, **_kwargs: saved.append(value))
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_package)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_config)
    monkeypatch.setattr(plugin_tools, "probe_hardware", lambda: hardware)
    monkeypatch.setattr(
        plugin_tools, "ensure_recommended_models",
        lambda **kwargs: {"ok": True, "families": kwargs["families"], "artifacts": []},
    )
    monkeypatch.setattr(plugin_tools, "install_mlx_runtime", lambda: {"status": "verified"})
    monkeypatch.setattr(
        plugin_tools, "activate_apple_mlx_stack",
        lambda: (_ for _ in ()).throw(RuntimeError("activation failed")),
    )

    with pytest.raises(RuntimeError, match="activation failed"):
        plugin_tools.apply_configuration(
            primary=True, fallback=None, profile="auto", base_url=None,
            install_native=True,
        )

    assert len(saved) == 2
    assert saved[-1] == original


def test_apply_configuration_can_install_native_runtime(monkeypatch) -> None:
    import types
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})

    hermes_package = types.ModuleType("hermes_cli")
    hermes_config = types.ModuleType("hermes_cli.config")
    setattr(hermes_config, "load_config", lambda: {})
    setattr(hermes_config, "save_config", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_package)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_config)
    monkeypatch.setattr(
        plugin_tools, "install_native_runtime",
        lambda: {"status": "verified", "backend": "cuda"},
    )

    result = plugin_tools.apply_configuration(
        primary=False, fallback=None, profile=None, base_url=None, install_native=True,
    )

    assert result["native_runtime"] == {"status": "verified", "backend": "cuda"}


def test_apply_configuration_can_install_freetoken_candidate(monkeypatch) -> None:
    import types
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})

    hermes_package = types.ModuleType("hermes_cli")
    hermes_config = types.ModuleType("hermes_cli.config")
    setattr(hermes_config, "load_config", lambda: {})
    setattr(hermes_config, "save_config", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_package)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_config)
    monkeypatch.setattr(
        plugin_tools,
        "install_freetoken_runtime",
        lambda: {
            "status": "verified-candidate",
            "version": "0.1.2",
            "auto_promote": False,
        },
    )

    result = plugin_tools.apply_configuration(
        primary=False,
        fallback=None,
        profile=None,
        base_url=None,
        install_freetoken=True,
    )

    assert result["freetoken_runtime"] == {
        "status": "verified-candidate",
        "version": "0.1.2",
        "auto_promote": False,
    }


def test_handle_configure_rejects_string_booleans_before_side_effects(monkeypatch) -> None:
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})

    called = False

    def apply(**_):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(plugin_tools, "apply_configuration", apply)
    result = json.loads(plugin_tools.handle_configure({"primary": "false", "publish_tailnet": "false"}))

    assert result["ok"] is False
    assert "boolean" in result["error"]
    assert called is False


def test_plugin_registers_status_configure_and_slash_command() -> None:
    plugin = _load_plugin_module()

    class Context:
        def __init__(self) -> None:
            self.tools = []
            self.commands = []
            self.skills = []

        def register_tool(self, **kwargs):
            self.tools.append(kwargs)

        def register_command(self, name, handler, description, args_hint=""):
            self.commands.append((name, handler, description, args_hint))

        def register_skill(self, name, path):
            self.skills.append((name, Path(path)))

    ctx = Context()
    plugin.register(ctx)

    assert {item["name"] for item in ctx.tools} == {
        "turbofit_status",
        "turbofit_configure",
    }
    assert all(item["toolset"] == "turbofit" for item in ctx.tools)
    assert [item[0] for item in ctx.commands] == ["turbofit"]
    assert "rescan" in ctx.commands[0][3]
    assert ctx.skills == [("turbofit", ROOT / "SKILL.md")]


def test_slash_commands_are_enabled_in_turbosouth_and_default_homes(tmp_path: Path) -> None:
    import plugin_tools
    import yaml

    default = tmp_path / ".hermes"
    turbosouth = default / "profiles" / "turbosouth"
    (default / "plugins" / "turbofit").mkdir(parents=True)
    turbosouth.mkdir(parents=True)
    (turbosouth / "config.yaml").write_text("model:\n  provider: custom:turbofit\n", encoding="utf-8")
    (default / "plugins" / "turbofit" / "plugin.yaml").write_text("name: turbofit\n", encoding="utf-8")

    result = plugin_tools.activate_slash_commands(hermes_home=turbosouth, plugin_root=default / "plugins" / "turbofit")

    default_config = yaml.safe_load((default / "config.yaml").read_text(encoding="utf-8"))
    turbosouth_config = yaml.safe_load((turbosouth / "config.yaml").read_text(encoding="utf-8"))
    assert "turbofit" in default_config["plugins"]["enabled"]
    assert "turbofit" in turbosouth_config["plugins"]["enabled"]
    assert (turbosouth / "plugins" / "turbofit" / "plugin.yaml").is_file()
    assert (turbosouth / "skills" / "turbofit" / "SKILL.md").is_file()
    assert result["homes"] >= 2


def test_combination_snapshot_requests_portable_fit_lanes(monkeypatch) -> None:
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})

    calls = []

    class Result:
        stdout = "[]"
        stderr = ""
        returncode = 0

    monkeypatch.setattr(
        plugin_tools.subprocess,
        "run",
        lambda command, **kwargs: calls.append(command) or Result(),
    )

    payload = plugin_tools.combination_snapshot()

    assert payload["ok"] is True
    assert "--evidence-scope" in calls[0]
    assert calls[0][calls[0].index("--evidence-scope") + 1] == "portable-fit"


def test_combination_snapshot_accepts_empty_json_from_no_match_exit(monkeypatch) -> None:
    import plugin_tools

    class Result:
        stdout = "[]"
        stderr = ""
        returncode = 1

    monkeypatch.setattr(plugin_tools.subprocess, "run", lambda *args, **kwargs: Result())

    payload = plugin_tools.combination_snapshot()

    assert payload["ok"] is True
    assert payload["combinations"] == []
    assert payload["compatible"] == 0
    assert payload["total"] == 0


def test_recommendation_snapshot_exposes_unmeasured_compatible_lanes(monkeypatch) -> None:
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})

    calls = []

    class Result:
        stderr = ""

        def __init__(self, command):
            self.returncode = 0 if "portable-fit" in command else 1
            self.stdout = (
                '[{"profile":"binary-bonsai-27b-q1-0-auto-64k",'
                '"fit":true,"validation_required":true,"min_tps":0}]'
                if self.returncode == 0 else "[]"
            )

    monkeypatch.setattr(
        plugin_tools.subprocess,
        "run",
        lambda command, **kwargs: calls.append(command) or Result(command),
    )

    payload = plugin_tools.recommendation_snapshot("balanced")

    assert payload["recommendations"]["balanced"] == []
    assert payload["compatible_lanes"][0]["validation_required"] is True
    assert payload["ok"] is True
    assert any("portable-fit" in command for command in calls)


def test_recommendation_snapshot_can_force_fresh_hardware_probe(monkeypatch) -> None:
    import plugin_tools
    from turbofit_runtime.hardware import HardwareFingerprint

    calls = []
    hardware = HardwareFingerprint("windows", "amd64", 32_768)
    monkeypatch.setattr(plugin_tools, "probe_hardware", lambda **kwargs: calls.append(kwargs) or hardware)
    monkeypatch.setattr(plugin_tools, "hardware_cache_status", lambda: {"cached": True})
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": [], "artifacts": []})

    class Result:
        stdout = "[]"
        stderr = ""
        returncode = 0

    monkeypatch.setattr(plugin_tools.subprocess, "run", lambda *_args, **_kwargs: Result())
    result = plugin_tools.recommendation_snapshot(refresh_hardware=True)

    assert calls == [{"refresh": True}]
    assert result["hardware_cache"] == {"cached": True}


def test_hardware_inventory_snapshot_refreshes_without_exposing_device_ids(monkeypatch) -> None:
    import plugin_tools
    from turbofit_runtime.hardware import AcceleratorDevice, HardwareFingerprint

    calls = []
    hardware = HardwareFingerprint(
        "windows",
        "amd64",
        32_768,
        devices=(AcceleratorDevice(
            index=0,
            uuid="private-device-uuid",
            name="AMD RX 6600",
            vendor="amd",
            backend="vulkan",
            memory_total_mb=8_176,
            compute_capability=None,
            bus_id="private-pci-id",
        ),),
    )
    monkeypatch.setattr(plugin_tools, "probe_hardware", lambda **kwargs: calls.append(kwargs) or hardware)
    monkeypatch.setattr(plugin_tools, "hardware_cache_status", lambda: {"cached": True, "age_seconds": 0})

    result = plugin_tools.hardware_inventory_snapshot(refresh=True)

    assert calls == [{"refresh": True}]
    assert result["selection_unchanged"] is True
    assert result["hardware"]["devices"] == [{
        "index": 0,
        "name": "AMD RX 6600",
        "vendor": "amd",
        "backend": "vulkan",
        "memory_total_mb": 8_176,
        "compute_capability": None,
    }]
    assert "private-device-uuid" not in json.dumps(result)
    assert "private-pci-id" not in json.dumps(result)


def test_slash_turbofit_rescan_refreshes_hardware_without_changing_selection(monkeypatch) -> None:
    plugin = _load_plugin_module()
    calls = []
    monkeypatch.setattr(
        plugin,
        "hardware_inventory_snapshot",
        lambda **kwargs: calls.append(kwargs) or {
            "ok": True,
            "selection_unchanged": True,
            "hardware_cache": {"cached": True},
        },
    )
    monkeypatch.setattr(plugin, "recommendation_snapshot", lambda **_kwargs: pytest.fail("rescan must not recommend or apply a profile"))
    monkeypatch.setattr(plugin, "_apply", lambda *_args, **_kwargs: pytest.fail("rescan must not change the active profile"))

    result = json.loads(plugin._slash_turbofit("rescan"))

    assert result["ok"] is True
    assert result["selection_unchanged"] is True
    assert calls == [{"refresh": True}]


def test_slash_turbofit_no_args_scans_and_auto_applies_top_recommendation(monkeypatch) -> None:
    plugin = _load_plugin_module()
    monkeypatch.setattr(plugin, "recommendation_snapshot", lambda preference=None: {
        "ok": True,
        "hardware": {"os": "linux", "system_ram_mb": 128000},
        "recommendations": {
            "intelligence": [{"profile": "quality"}],
            "balanced": [{"profile": "balanced"}],
            "speed": [{"profile": "fast"}],
        },
        "requested_preference": preference,
        "preferences": ["intelligence", "balanced", "speed"],
    })
    monkeypatch.setattr(plugin, "_ladder", lambda preference="intelligence": [
        {"profile": "quality"}
    ])
    monkeypatch.setattr(plugin, "_apply", lambda profile_id, **kwargs: {
        "ok": True,
        "shifted": True,
        "profile": profile_id,
        "reason": kwargs.get("reason", ""),
        "snapshot": kwargs.get("extra", {}).get("snapshot"),
    })

    payload = json.loads(plugin._slash_turbofit(""))

    assert payload["ok"] is True
    assert payload["shifted"] is True
    assert payload["profile"] == "quality"
    assert payload["snapshot"]["hardware"]["system_ram_mb"] == 128000


def test_slash_turbofit_tiers_returns_all_hardware_levels(monkeypatch) -> None:
    plugin = _load_plugin_module()
    monkeypatch.setattr(plugin, "hardware_tier_snapshot", lambda: {
        "current_hardware": {"native_tier_gb": 48},
        "tiers": [{"capacity_gb": value} for value in (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384)],
    })

    payload = json.loads(plugin._slash_turbofit("tiers"))

    assert payload["current_hardware"]["native_tier_gb"] == 48
    assert [item["capacity_gb"] for item in payload["tiers"]] == [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]


def test_slash_turbofit_setup_launches_the_setup_screen(monkeypatch) -> None:
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "turbofit",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec is not None and spec.loader is not None
    plugin = importlib.util.module_from_spec(spec)
    sys.modules["turbofit"] = plugin
    spec.loader.exec_module(plugin)
    monkeypatch.setattr(plugin, "launch_setup_screen", lambda: {"launched": True, "url": "http://127.0.0.1:9119/"})

    payload = json.loads(plugin._slash_turbofit("setup"))

    assert payload["setup"]["launched"] is True


def test_launch_setup_screen_refreshes_desktop_surface(monkeypatch, tmp_path: Path) -> None:
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})

    monkeypatch.setattr(plugin_tools, "install_desktop_plugin", lambda **kwargs: {"installed": True, "path": str(tmp_path)})
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **kwargs: {"ok": True, "families": ["bonsai-27b"], "downloaded": 0, "verified": 1, "artifacts": []})

    result = plugin_tools.launch_setup_screen()

    assert result["launched"] is True
    assert result["surface"] == "desktop"
    assert result["path"] == "/turbofit"


def test_dashboard_contract_is_installable() -> None:
    manifest = json.loads((ROOT / "dashboard" / "manifest.json").read_text())
    assert manifest["name"] == "turbofit"
    assert manifest["tab"]["path"] == "/turbofit"
    assert manifest["api"] == "plugin_api.py"
    assert (ROOT / "dashboard" / manifest["entry"]).is_file()
    assert (ROOT / "dashboard" / manifest["css"]).is_file()


def test_dashboard_exposes_physical_hardware_tournaments() -> None:
    spec = importlib.util.spec_from_file_location("turbofit_dashboard_api", ROOT / "dashboard/plugin_api.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    payload = module._tournament_rows()

    assert payload["ok"] is True
    assert [item["vram_gb"] for item in payload["tiers"]] == [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]
    assert all(item["physical_evidence_required"] is True for item in payload["tiers"])
    assert any("QWEN3-8" in candidate["configuration"].upper() for item in payload["tiers"] for candidate in item["candidates"])
    assert "/api/plugins/turbofit/tournaments" in (ROOT / "dashboard/dist/index.js").read_text()


def test_dashboard_exposes_speed_and_intelligence_hardware_tiers() -> None:
    spec = importlib.util.spec_from_file_location("turbofit_dashboard_tier_api", ROOT / "dashboard/plugin_api.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    payload = module.hardware_tier_snapshot()

    assert [item["capacity_gb"] for item in payload["tiers"]] == [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]
    bundle = (ROOT / "dashboard/dist/index.js").read_text()
    assert "/api/plugins/turbofit/hardware-tiers" in bundle
    assert "speed versus intelligence" in bundle


def test_dashboard_exposes_fit_view_for_this_machine() -> None:
    source = (ROOT / "dashboard/plugin_api.py").read_text()
    bundle = (ROOT / "dashboard/dist/index.js").read_text()
    assert '@router.get("/fit")' in source
    assert "/api/plugins/turbofit/fit" in bundle
    assert "Fit · what to run on this machine" in bundle

    pytest.importorskip("fastapi")
    spec = importlib.util.spec_from_file_location("turbofit_dashboard_fit_api", ROOT / "dashboard/plugin_api.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    payload = module._fit_rows()

    assert payload["ok"] is True
    assert payload["schema"] == "turbofit.fit-view/v1"
    assert payload["maple_aux_id"] == "maple-preview-tq2"
    measured = [item for item in payload["tiers"] if item["measured"]]
    assert measured and measured[0]["hardware_tier_gb"] == 48
    assert measured[0]["recommendation"]["auxiliary"]["id"] == "maple-preview-tq2"
    assert measured[0]["message"].endswith(".")
    filtered = module._fit_rows(24)
    assert [item["status"] for item in filtered["tiers"]] == ["no-measurements"]


def test_dashboard_exposes_auxiliary_recommendations_by_tier() -> None:
    spec = importlib.util.spec_from_file_location("turbofit_dashboard_aux_api", ROOT / "dashboard/plugin_api.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    payload = module._auxiliary_tiers()

    assert payload["ok"] is True
    assert [item["vram_gb"] for item in payload["tiers"]] == [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]
    assert payload["tiers"][3]["status"] == "requires-current-recipe-validation"
    assert payload["tiers"][3]["best_auxiliary"] is None
    bundle = (ROOT / "dashboard/dist/index.js").read_text()
    assert "/api/plugins/turbofit/auxiliary-tiers" in bundle
    assert "Auxiliary candidates by hardware tier" in bundle


def test_turbosouth_references_are_customer_service_not_autonomous_manager() -> None:
    for path in (
        ROOT / "references" / "SOUL.md",
        ROOT / "skills" / "turbofit" / "references" / "SOUL.md",
    ):
        text = path.read_text().lower()
        assert "customer service" in text
        assert "autonomous model lifecycle manager" not in text


def test_dashboard_exposes_bundled_turbosouth_install_option() -> None:
    bundle = (ROOT / "dashboard" / "dist" / "index.js").read_text()

    assert 'install_turbosouth: installTurboSouth' in bundle
    assert "Install or update GitHub-current TurboSouth customer service" in bundle


def test_plugin_manifest_declares_registered_tools() -> None:
    import yaml

    manifest = yaml.safe_load((ROOT / "plugin.yaml").read_text())
    assert manifest["kind"] == "standalone"
    assert set(manifest["provides_tools"]) == {
        "turbofit_status",
        "turbofit_configure",
    }


def test_plugin_loads_without_developer_pythonpath(monkeypatch) -> None:
    """The installed Hermes plugin must bootstrap its own src-layout."""
    for entry in tuple(sys.path):
        if Path(entry or ".").resolve() == (ROOT / "src").resolve():
            monkeypatch.setattr(
                sys,
                "path",
                [item for item in sys.path if Path(item or ".").resolve() != (ROOT / "src").resolve()],
            )
            break
    sys.modules.pop("turbofit_runtime", None)

    plugin = _load_plugin_module()

    assert plugin.check_available() is True


def test_select_profile_uses_running_hermes_python(monkeypatch) -> None:
    import plugin_tools
    monkeypatch.setattr(plugin_tools, "ensure_recommended_models", lambda **_: {"ok": True, "families": ["bonsai-27b"], "artifacts": []})

    seen: list[list[str]] = []

    class Result:
        returncode = 0
        stdout = '{"configured": true}'
        stderr = ""

    def run(command, **_kwargs):
        seen.append(command)
        return Result()

    monkeypatch.setattr(plugin_tools.subprocess, "run", run)

    assert plugin_tools.select_profile("auto")["configured"] is True
    assert seen == [[sys.executable, str(ROOT / "scripts" / "turbofit-runtime"), "set", "auto"]]


def test_select_profile_skips_systemctl_on_windows(monkeypatch) -> None:
    import plugin_tools

    seen: list[list[str]] = []

    class Result:
        returncode = 0
        stdout = '{"configured": true}'
        stderr = ""

    def run(command, **_kwargs):
        seen.append(list(command))
        return Result()

    monkeypatch.setattr(plugin_tools.os, "name", "nt")
    monkeypatch.setattr(plugin_tools.shutil, "which", lambda _name: "/usr/bin/systemctl")
    monkeypatch.setattr(plugin_tools, "prepare_manual_profile", lambda _profile: "manual-x")
    monkeypatch.setattr(plugin_tools.subprocess, "run", run)

    payload = plugin_tools.select_profile("exact-combo")

    assert payload["configured"] is True
    assert payload["controller_restarted"] is False
    assert all(command[0] != "systemctl" for command in seen)


def test_recommended_artifacts_follow_apple_mlx_lane() -> None:
    import plugin_tools
    from turbofit_runtime.hardware import AcceleratorDevice, HardwareFingerprint

    hardware = HardwareFingerprint(
        os="darwin",
        architecture="arm64",
        system_ram_mb=128 * 1024,
        devices=(
            AcceleratorDevice(
                index=0,
                uuid="apple-unified-memory",
                name="Apple Silicon Unified Memory",
                vendor="apple",
                backend="metal",
                memory_total_mb=120 * 1024,
                compute_capability=None,
                bus_id=None,
            ),
        ),
    )

    assert plugin_tools.recommended_artifact_families(hardware=hardware) == [
        "qwen3-8-27b-gsq-rco-iq3s"
    ]


def test_aux_command_accepts_valid_aux_model(monkeypatch) -> None:
    import sys
    import types
    import plugin_tools
    from turbofit_runtime.allowed_lineup import ALLOWED_AUX

    captured = {}
    saved = {}

    def fake_load_config():
        return {"model": {"provider": "custom:turbofit", "default": "auto"}}

    def fake_configure_aux_model(config, *, aux_model, base_url=None, context_length=None):
        captured["config"] = config
        captured["aux_model"] = aux_model
        captured["base_url"] = base_url
        captured["context_length"] = context_length
        return dict(config, auxiliary_aux=aux_model)

    def fake_save_config(config, *, merge_existing=False):
        saved["config"] = config
        saved["merge_existing"] = merge_existing

    monkeypatch.setattr(plugin_tools, "configure_aux_model", fake_configure_aux_model)
    hermes_pkg = types.ModuleType("hermes_cli")
    hermes_cfg = types.ModuleType("hermes_cli.config")
    hermes_cfg.load_config = fake_load_config
    hermes_cfg.save_config = fake_save_config
    original_cli = sys.modules.pop("hermes_cli", None)
    original_cfg = sys.modules.pop("hermes_cli.config", None)
    original_turbofit = sys.modules.pop("turbofit", None)
    sys.modules["hermes_cli"] = hermes_pkg
    sys.modules["hermes_cli.config"] = hermes_cfg
    try:
        from turbofit import _slash_turbofit

        result = json.loads(_slash_turbofit("aux maple-preview-tq2"))
        assert result["ok"] is True
        assert result["aux_model"] == "maple-preview-tq2"
        assert result["default_aux"] == "maple-preview-tq2"
        assert "Restart Hermes" in result["message"]
        assert saved["merge_existing"] is False
        assert "auxiliary_aux" not in saved["config"]
    finally:
        if original_cli is not None:
            sys.modules["hermes_cli"] = original_cli
        else:
            sys.modules.pop("hermes_cli", None)
        if original_cfg is not None:
            sys.modules["hermes_cli.config"] = original_cfg
        else:
            sys.modules.pop("hermes_cli.config", None)
        if original_turbofit is not None:
            sys.modules["turbofit"] = original_turbofit
        else:
            sys.modules.pop("turbofit", None)


def test_aux_command_rejects_invalid_model(monkeypatch) -> None:
    import sys
    import types
    import plugin_tools

    hermes_pkg = types.ModuleType("hermes_cli")
    hermes_cfg = types.ModuleType("hermes_cli.config")
    hermes_cfg.load_config = lambda: {}
    hermes_cfg.save_config = lambda *a, **kw: None
    original_cli = sys.modules.pop("hermes_cli", None)
    original_cfg = sys.modules.pop("hermes_cli.config", None)
    original_turbofit = sys.modules.pop("turbofit", None)
    sys.modules["hermes_cli"] = hermes_pkg
    sys.modules["hermes_cli.config"] = hermes_cfg
    try:
        from turbofit import _slash_turbofit

        result = json.loads(_slash_turbofit("aux not-a-model"))
        assert result["ok"] is False
        assert "unknown aux model" in result["error"]
    finally:
        if original_cli is not None:
            sys.modules["hermes_cli"] = original_cli
        else:
            sys.modules.pop("hermes_cli", None)
        if original_cfg is not None:
            sys.modules["hermes_cli.config"] = original_cfg
        else:
            sys.modules.pop("hermes_cli.config", None)
        if original_turbofit is not None:
            sys.modules["turbofit"] = original_turbofit
        else:
            sys.modules.pop("turbofit", None)

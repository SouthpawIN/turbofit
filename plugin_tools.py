"""Hermes-facing configuration and status helpers for the Turbofit plugin."""
from __future__ import annotations

import copy
import ipaddress
import json
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import yaml

# Hermes loads directory plugins as packages without installing their Python
# projects.  Make the repository's src-layout importable from that real load
# path instead of relying on a developer-set PYTHONPATH.
PLUGIN_ROOT = Path(__file__).resolve().parent
# Canonical TurboSouth distribution. Override with TURBOFIT_TURBOSOUTH_SOURCE
# when the persona lives under another repository name or a private mirror.
TURBOSOUTH_DISTRIBUTION = "https://github.com/SouthpawIN/turbosouth.git"
MULTIMODAL_CATALOG = PLUGIN_ROOT / "references" / "multimodal-models.json"
SRC_ROOT = PLUGIN_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from turbofit_runtime.hardware import hardware_cache_status
from turbofit_runtime.tailnet import ensure_tailnet, publish_tailnet, tailnet_status


DEFAULT_BASE_URL = "http://127.0.0.1:8091/v1"
# Looked up from Hermes-Agent, not guessed:
# - stealth/ox-alpha is the official Nous curated "Ox Alpha" model
#   ($0/$0 on the Portal; same weights as OpenCode Zen x-preview-f-free).
# - The other four are live Portal freeRecommendedModels as of 2026-08-22
#   that Hermes also documents as the free Portal tail (stepfun + hy3 +
#   both Laguna :free slugs). No Hermes-branded models. No NVIDIA NIM.
NOUS_FREE_LABELS = {
    "stealth/ox-alpha": "Ox Alpha",
    "stepfun/step-3.7-flash:free": "Step 3.7 Flash",
    "tencent/hy3:free": "Tencent HY3",
    "poolside/laguna-s-2.1:free": "Laguna S 2.1",
    "poolside/laguna-xs-2.1:free": "Laguna XS 2.1",
}
SUBSCRIPTION_LABELS = {
    "nous": "Nous (subscription)",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "openrouter": "OpenRouter",
    "xai": "xAI",
    "groq": "Groq",
    "google": "Google",
    "gemini": "Gemini",
    "mistral": "Mistral",
    "deepseek": "DeepSeek",
    "together": "Together",
    "fireworks": "Fireworks",
}
NOUS_FREE_FALLBACK_CHAIN = [
    {"provider": "nous", "model": "stealth/ox-alpha"},
    {"provider": "nous", "model": "stepfun/step-3.7-flash:free"},
    {"provider": "nous", "model": "tencent/hy3:free"},
    {"provider": "nous", "model": "poolside/laguna-s-2.1:free"},
    {"provider": "nous", "model": "poolside/laguna-xs-2.1:free"},
]
SELECTION_PATH = Path(
    os.getenv(
        "TURBOFIT_SELECTION_STATE",
        Path.home() / ".config" / "turbofit" / "selection.json",
    )
)
RUNTIME_STATE_PATH = Path(
    os.getenv(
        "TURBOFIT_RUNTIME_STATE",
        Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local" / "state"))
        / "turbofit"
        / "runtime-state.json",
    )
)
_CONFIG_LOCK = threading.RLock()


SOVTHPAW_PET_SLUG = "s0uthpaw"


def install_sovthpaw_pet(*, hermes_home: Path | None = None) -> dict[str, Any]:
    """Install and select the bundled Sovthpaw mascot pet (idempotent)."""
    executable = shutil.which("hermes")
    if not executable:
        raise FileNotFoundError("hermes executable is not available")
    root = Path(hermes_home or os.getenv("HERMES_HOME") or Path.home() / ".hermes")
    environment = {**os.environ, "HERMES_HOME": str(root)}
    result = subprocess.run(
        [executable, "pets", "install", SOVTHPAW_PET_SLUG, "--select"],
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
        env=environment,
    )
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or "Sovthpaw pet installation failed").strip())
    return {
        "pet": SOVTHPAW_PET_SLUG,
        "selected": True,
        "path": str(root / "pets" / SOVTHPAW_PET_SLUG),
    }


def distribution_source() -> str:
    """Canonical TurboSouth distribution URL, overridable per deployment."""
    return (os.getenv("TURBOFIT_TURBOSOUTH_SOURCE") or TURBOSOUTH_DISTRIBUTION).strip()


def probe_distribution_source(url: str) -> None:
    """Fail early when a GitHub distribution is missing or private.

    ``hermes profile install`` shells out to git, so an unreachable repo
    surfaces as a raw clone error in the caller's UI. Checking first turns it
    into one sentence that says what to do. Network errors stay non-fatal:
    only a definitive HTTP answer blocks the install.
    """
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return
    target = url[:-4] if url.endswith(".git") else url
    try:
        with urlopen(Request(target, method="HEAD"), timeout=15):
            return
    except HTTPError as exc:
        if exc.code in {401, 403, 404}:
            raise RuntimeError(
                f"TurboSouth distribution is not reachable: {url} (HTTP {exc.code}). "
                "The repository is missing or private, so `git clone` cannot see it. "
                "Publish it under that name or set TURBOFIT_TURBOSOUTH_SOURCE to the "
                "real distribution URL."
            ) from exc
        return
    except (URLError, OSError):
        return


def install_turbosouth_profile(*, hermes_home: Path | None = None) -> dict[str, Any]:
    """Install or update TurboSouth from its canonical GitHub distribution."""
    executable = shutil.which("hermes")
    if not executable:
        raise FileNotFoundError("hermes executable is not available")
    root = Path(hermes_home or os.getenv("HERMES_HOME") or Path.home() / ".hermes")
    target = root / "profiles" / "turbosouth"
    updated = (target / "distribution.yaml").is_file()
    source = distribution_source()
    if not updated:
        probe_distribution_source(source)
    command = (
        [executable, "profile", "update", "turbosouth", "--yes"]
        if updated else
        [
            executable,
            "profile",
            "install",
            source,
            "--name",
            "turbosouth",
            "--yes",
        ]
    )
    environment = {**os.environ, "HERMES_HOME": str(root)}
    result = subprocess.run(
        command,
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
        env=environment,
    )
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or "TurboSouth profile installation failed").strip())
    manifest_path = target / "distribution.yaml"
    if not manifest_path.is_file():
        raise RuntimeError("Hermes reported success but the TurboSouth profile was not installed")
    try:
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError) as exc:
        raise RuntimeError("installed TurboSouth distribution manifest is invalid") from exc
    pet = install_sovthpaw_pet(hermes_home=root)
    return {
        "installed": True,
        "updated": updated,
        "profile": "turbosouth",
        "path": str(target),
        "source": source,
        "version": str(manifest.get("version") or "unknown"),
        "pet": pet,
    }


def install_desktop_plugin(*, hermes_home: Path | None = None) -> dict[str, Any]:
    """Install or update Turbofit's native Hermes Desktop surface."""
    source = PLUGIN_ROOT / "desktop" / "plugin.js"
    if not source.is_file():
        raise FileNotFoundError(f"missing bundled desktop plugin: {source}")
    root = Path(hermes_home or os.getenv("HERMES_HOME") or Path.home() / ".hermes")
    target = root / "desktop-plugins" / "turbofit" / "plugin.js"
    updated = target.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    activation = activate_slash_commands(hermes_home=root)
    return {
        "installed": True,
        "updated": updated,
        "plugin": "turbofit",
        "path": str(target),
        "slash_commands": activation,
    }


def _default_hermes_home(hermes_home: Path) -> Path:
    if hermes_home.parent.name == "profiles":
        return hermes_home.parent.parent
    return hermes_home


def hermes_homes(hermes_home: Path | None = None) -> list[Path]:
    """Return the default Hermes home plus every named profile home."""
    current = Path(hermes_home or os.getenv("HERMES_HOME") or Path.home() / ".hermes")
    default = _default_hermes_home(current)
    homes = [default]
    profiles = default / "profiles"
    if profiles.is_dir():
        homes.extend(sorted(path for path in profiles.iterdir() if path.is_dir()))
    if current not in homes:
        homes.append(current)
    return homes


def _enable_plugin(config_path: Path) -> bool:
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    except (OSError, ValueError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    plugins = payload.get("plugins")
    if not isinstance(plugins, dict):
        plugins = {}
        payload["plugins"] = plugins
    enabled = plugins.get("enabled")
    if not isinstance(enabled, list):
        enabled = []
        plugins["enabled"] = enabled
    names = {str(item).strip().lower() for item in enabled}
    if "turbofit" in names or "user/turbofit" in names:
        return False
    enabled.append("turbofit")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return True


def _publish_path(source: Path, destination: Path) -> str:
    if destination.exists() or destination.is_symlink():
        return "exists"
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.symlink_to(source, target_is_directory=source.is_dir())
        return "symlink"
    except OSError:
        pass
    if os.name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(destination), str(source)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return "junction"
    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        shutil.copy2(source, destination)
    return "copy"


def activate_slash_commands(
    *,
    hermes_home: Path | None = None,
    plugin_root: Path | None = None,
) -> dict[str, Any]:
    """Enable /turbofit in every Hermes home, including TurboSouth.

    Desktop profile sessions only scan that profile's plugins/ and
    plugins.enabled. Installing into ~/.hermes alone leaves /turbofit
    unknown in TurboSouth with 'not a quick/plugin/bundle/skill command'.
    """
    source = Path(plugin_root or PLUGIN_ROOT).resolve()
    skill = PLUGIN_ROOT / "skills" / "turbofit"
    homes = hermes_homes(hermes_home)
    published = []
    for home in homes:
        plugin_dest = home / "plugins" / "turbofit"
        skill_dest = home / "skills" / "turbofit"
        published.append({
            "home": str(home),
            "enabled": _enable_plugin(home / "config.yaml"),
            "plugin": _publish_path(source, plugin_dest) if plugin_dest.resolve() != source else "self",
            "skill": _publish_path(skill, skill_dest) if skill.is_dir() else "missing-skill",
        })
    return {"ok": True, "homes": len(homes), "published": published}


def launch_setup_screen() -> dict[str, Any]:
    """Refresh the Hermes Desktop Turbofit page. Dashboard is deprecated."""
    desktop = install_desktop_plugin()
    models = ensure_recommended_models()
    slash = activate_slash_commands()
    return {
        "launched": True,
        "surface": "desktop",
        "path": "/turbofit",
        "page": "Turbofit",
        "desktop": desktop,
        "models": models,
        "slash_commands": slash,
        "message": "Recommended models are downloading or verified. Open Hermes Desktop → Turbofit, or ask TurboSouth to finish setup.",
    }


def install_lemonade_runtime() -> dict[str, Any]:
    script = PLUGIN_ROOT / "scripts" / "install-lemonade-runtime"
    if not script.is_file():
        raise FileNotFoundError(f"missing Lemonade installer: {script}")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(SRC_ROOT), environment.get("PYTHONPATH", "")) if value
    )
    result = subprocess.run(
        [sys.executable, str(script), "install"],
        text=True,
        capture_output=True,
        timeout=1800,
        check=False,
        env=environment,
    )
    try:
        payload = json.loads(result.stdout or result.stderr)
    except ValueError as exc:
        raise RuntimeError((result.stdout or result.stderr).strip() or "Lemonade install failed") from exc
    if result.returncode:
        raise RuntimeError(payload.get("error") or "Lemonade install failed")
    return payload


def install_native_runtime(backend: str = "auto") -> dict[str, Any]:
    script = PLUGIN_ROOT / "scripts" / "install-dspark-runtime"
    if not script.is_file():
        raise FileNotFoundError(f"missing native runtime installer: {script}")
    result = subprocess.run(
        [sys.executable, str(script), "install", "--backend", backend],
        text=True,
        capture_output=True,
        timeout=3600,
        check=False,
    )
    try:
        payload = json.loads(result.stdout or result.stderr)
    except ValueError as exc:
        raise RuntimeError((result.stdout or result.stderr).strip() or "native runtime install failed") from exc
    if result.returncode:
        raise RuntimeError(payload.get("error") or "native runtime install failed")
    return payload


def probe_hardware(*, refresh: bool = False):
    """Profile-local seam for deterministic setup tests and platform routing."""
    from turbofit_runtime.hardware import probe_hardware as probe

    return probe(refresh=refresh)


def _apple_mlx_hardware(hardware) -> bool:
    devices = tuple(getattr(hardware, "devices", ()) or ())
    return any(
        getattr(device, "vendor", "") == "apple"
        or getattr(device, "backend", "") == "metal"
        for device in devices
    )


def install_mlx_runtime() -> dict[str, Any]:
    script = PLUGIN_ROOT / "scripts" / "install-mlx-runtime"
    result = subprocess.run(
        [str(script), "--json"],
        text=True,
        capture_output=True,
        timeout=1800,
        check=False,
    )
    try:
        payload = json.loads(result.stdout or result.stderr)
    except ValueError as exc:
        raise RuntimeError((result.stdout or result.stderr).strip() or "MLX install failed") from exc
    if result.returncode:
        raise RuntimeError(payload.get("error") or "MLX install failed")
    return payload


def activate_apple_mlx_stack() -> dict[str, Any]:
    model_script = PLUGIN_ROOT / "scripts" / "turbofit-mlx-runtime"
    gateway_script = PLUGIN_ROOT / "scripts" / "turbofit-gateway-runtime"
    model = subprocess.run(
        [str(model_script), "start"],
        text=True,
        capture_output=True,
        timeout=1200,
        check=False,
    )
    if model.returncode:
        raise RuntimeError((model.stderr or model.stdout or "MLX runtime failed").strip())
    gateway = subprocess.run(
        [str(gateway_script), "start"],
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    if gateway.returncode:
        subprocess.run([str(model_script), "stop"], check=False, timeout=60)
        raise RuntimeError((gateway.stderr or gateway.stdout or "gateway failed").strip())
    return {
        "ok": True,
        "engine": "mlx",
        "model": json.loads(model.stdout),
        "gateway": json.loads(gateway.stdout),
    }


def recommended_artifact_families(
    usable_memory_mb: int | None = None,
    *,
    hardware=None,
) -> list[str]:
    """Return artifacts for the machine's actual memory pool and engine lane."""
    if hardware is None and usable_memory_mb is None:
        from turbofit_runtime.hardware import probe_hardware

        hardware = probe_hardware()
    if hardware is not None:
        devices = tuple(getattr(hardware, "devices", ()) or ())
        backend = str(getattr(devices[0], "backend", "") if devices else "")
        vendor = str(getattr(devices[0], "vendor", "") if devices else "")
        if backend == "metal" or vendor == "apple":
            from turbofit_runtime.allowed_lineup import check_local_options

            options = check_local_options(
                vram_gb=0,
                host_ram_gb=float(hardware.system_ram_mb) / 1024,
                memory_pool="unified",
                backend=backend or "metal",
                vendor=vendor or "apple",
            )
            mains = [str(item["alias"]) for item in options if item.get("role") == "main"]
            if not mains:
                raise RuntimeError("Apple MLX recommendation produced no main model")
            return [mains[0]]
        usable_memory_mb = int(hardware.total_usable_memory_mb)
    if usable_memory_mb is None:
        raise ValueError("usable memory or hardware is required")
    if usable_memory_mb < 16 * 1024:
        main = "maple-preview-tq2"
    elif usable_memory_mb < 24 * 1024:
        main = "qwen3-8-27b-gsq-rco-iq3xxs"
    elif usable_memory_mb < 96 * 1024:
        main = "qwen3-8-27b-gsq-rco-iq3s"
    else:
        main = "qwen3-8-27b-bf16"
    aux = "maple-preview-tq2"
    return [main] if main == aux else [main, aux]


def ensure_recommended_models(
    *,
    families: list[str] | None = None,
    usable_memory_mb: int | None = None,
    download_fn=None,
) -> dict[str, Any]:
    """Download SHA-pinned recommended artifacts if they are missing."""
    from importlib.machinery import SourceFileLoader
    import importlib.util

    script = PLUGIN_ROOT / "scripts" / "download-artifacts"
    loader = SourceFileLoader("turbofit_download_artifacts", str(script))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"missing artifact downloader: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wanted = set(families or recommended_artifact_families(usable_memory_mb))
    payload = json.loads((PLUGIN_ROOT / "references" / "artifact-manifest.json").read_text(encoding="utf-8"))
    rows = module.selected_artifacts(payload, wanted)
    kwargs = {"root": module.model_root()}
    if download_fn is not None:
        kwargs["download_fn"] = download_fn
    results = [module.install_artifact(item, **kwargs) for item in rows]
    return {
        "ok": True,
        "families": sorted(wanted),
        "downloaded": sum(1 for item in results if item.get("downloaded")),
        "verified": sum(1 for item in results if item.get("verified")),
        "artifacts": results,
    }


def install_freetoken_runtime() -> dict[str, Any]:
    """Install the pinned FreeToken candidate only on its supported hardware contract."""
    script = PLUGIN_ROOT / "scripts" / "install-freetoken-runtime"
    if not script.is_file():
        raise FileNotFoundError(f"missing FreeToken installer: {script}")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(SRC_ROOT), environment.get("PYTHONPATH", "")) if value
    )
    result = subprocess.run(
        [sys.executable, str(script), "--json"],
        text=True,
        capture_output=True,
        timeout=3600,
        check=False,
        env=environment,
    )
    try:
        payload = json.loads(result.stdout or result.stderr)
    except ValueError as exc:
        raise RuntimeError((result.stdout or result.stderr).strip() or "FreeToken install failed") from exc
    if result.returncode:
        blockers = payload.get("blockers") or []
        detail = "; ".join(str(item) for item in blockers) or payload.get("error") or "FreeToken install failed"
        raise RuntimeError(detail)
    return payload


def _is_local_or_tailnet(hostname: str) -> bool:
    host = hostname.strip().lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".ts.net"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    tailnet = ipaddress.ip_network("100.64.0.0/10")
    return address.is_loopback or address.is_private or address in tailnet


def _validated_base_url(value: str | None) -> str:
    base_url = str(value or DEFAULT_BASE_URL).strip().rstrip("/")
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("base_url must be an http(s) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain credentials, a query, or a fragment")
    if parsed.scheme == "http" and not _is_local_or_tailnet(parsed.hostname):
        raise ValueError(
            "plain HTTP base_url must use loopback or a Tailscale address; use HTTPS otherwise"
        )
    return base_url if base_url.endswith("/v1") else f"{base_url}/v1"


def _model_entry(context_length: int | None = None) -> dict[str, Any]:
    if context_length is None:
        return {}
    parsed = int(context_length)
    if parsed <= 0:
        raise ValueError("context_length must be a positive integer")
    return {"context_length": parsed}


def provider_definition(
    base_url: str | None = None,
    context_length: int | None = None,
    aux_model: str = "active:aux",
) -> dict[str, Any]:
    """Return the canonical named custom-provider definition."""
    entry = _model_entry(context_length)
    models = {
        "auto": dict(entry),
        "active:main": dict(entry),
        "active:aux": dict(entry),
    }
    if aux_model not in models:
        models[aux_model] = dict(entry)
    return {
        "name": "TurboFit",
        "api": _validated_base_url(base_url),
        "api_key": "not-needed",
        "transport": "chat_completions",
        "default_model": "auto",
        "models": models,
    }


def _is_turbofit_target(provider: Any, model: Any) -> bool:
    provider_name = str(provider or "").strip().lower()
    model_name = str(model or "").strip().lower()
    return provider_name in {"custom:turbofit", "turbofit"} or model_name.startswith("active:")


def _align_compression_context(
    config: dict[str, Any],
    *,
    primary: bool,
    context_length: int | None,
    aux_model: str = "active:aux",
) -> None:
    """Keep auxiliary.compression on the same context window as main."""
    raw_aux = config.get("auxiliary")
    auxiliary: dict[str, Any] = copy.deepcopy(dict(raw_aux)) if isinstance(raw_aux, Mapping) else {}
    raw_compression = auxiliary.get("compression")
    compression: dict[str, Any] = (
        copy.deepcopy(dict(raw_compression)) if isinstance(raw_compression, Mapping) else {}
    )
    raw_model = config.get("model")
    model_cfg = raw_model if isinstance(raw_model, Mapping) else {}

    if primary:
        compression["provider"] = "custom:turbofit"
        compression["model"] = aux_model
        if context_length is not None:
            compression["context_length"] = int(context_length)
        auxiliary["compression"] = compression
        config["auxiliary"] = auxiliary
        return

    if not compression:
        return
    if not _is_turbofit_target(compression.get("provider"), compression.get("model")):
        if context_length is not None and compression.get("context_length") is None:
            compression["context_length"] = int(context_length)
            auxiliary["compression"] = compression
            config["auxiliary"] = auxiliary
        return

    main_provider = str(model_cfg.get("provider") or "").strip()
    main_model = str(model_cfg.get("default") or "").strip()
    if not main_provider or not main_model:
        return
    compression["provider"] = main_provider
    compression["model"] = main_model
    compression.pop("base_url", None)
    main_context = model_cfg.get("context_length")
    if main_context is not None:
        compression["context_length"] = int(main_context)
    else:
        compression.pop("context_length", None)
    auxiliary["compression"] = compression
    config["auxiliary"] = auxiliary


def configure_hermes(
    config: Mapping[str, Any],
    *,
    primary: bool = False,
    fallback: bool | None = None,
    fallback_chain: list[Mapping[str, Any]] | None = None,
    base_url: str | None = None,
    context_length: int | None = None,
    aux_model: str = "active:aux",
) -> dict[str, Any]:
    """Return a copied Hermes config with Turbofit registered idempotently.

    Main and aux always receive the same context_length. When Turbofit is
    primary, compression is pinned to the requested aux model at that same
    window. When it is not primary, a leftover Turbofit compression target
    is rebound to the configured main model so the two limits cannot drift.
    """
    updated = copy.deepcopy(dict(config))
    provider = provider_definition(base_url, context_length=context_length, aux_model=aux_model)

    raw_providers = updated.get("providers")
    providers = copy.deepcopy(dict(raw_providers)) if isinstance(raw_providers, Mapping) else {}
    providers["turbofit"] = provider
    updated["providers"] = providers

    # Remove only the obsolete duplicate if an older installation wrote one.
    existing = updated.get("custom_providers")
    legacy = list(existing) if isinstance(existing, list) else []
    legacy = [
        item
        for item in legacy
        if not (isinstance(item, Mapping) and str(item.get("name", "")).lower() == "turbofit")
    ]
    if legacy:
        updated["custom_providers"] = legacy
    else:
        updated.pop("custom_providers", None)

    if primary:
        raw_model = updated.get("model")
        model: dict[str, Any] = copy.deepcopy(dict(raw_model)) if isinstance(raw_model, Mapping) else {}
        model["provider"] = "custom:turbofit"
        model["default"] = "auto"
        if context_length is not None:
            model["context_length"] = int(context_length)
        updated["model"] = model

    _align_compression_context(updated, primary=primary, context_length=context_length, aux_model=aux_model)

    if fallback_chain is not None:
        normalized_chain: list[dict[str, str]] = []
        if not isinstance(fallback_chain, list):
            raise ValueError("fallback_chain must be a list")
        for index, item in enumerate(fallback_chain):
            if not isinstance(item, Mapping) or set(item) != {"provider", "model"}:
                raise ValueError(
                    f"fallback_chain[{index}] must contain only provider and model"
                )
            provider_name = item.get("provider")
            model_name = item.get("model")
            if (
                not isinstance(provider_name, str)
                or not provider_name.strip()
                or not isinstance(model_name, str)
                or not model_name.strip()
            ):
                raise ValueError(
                    f"fallback_chain[{index}] provider and model must be non-empty strings"
                )
            normalized_chain.append({
                "provider": provider_name.strip(),
                "model": model_name.strip(),
            })
        updated["fallback_providers"] = normalized_chain

    if fallback is not None:
        raw_chain = updated.get("fallback_providers")
        chain = list(raw_chain) if isinstance(raw_chain, list) else []
        chain = [
            item
            for item in chain
            if not (
                isinstance(item, Mapping)
                and str(item.get("provider", "")).lower() in {"custom:turbofit", "turbofit"}
            )
        ]
        if fallback:
            chain.append(
                {
                    "provider": "custom:turbofit",
                    "model": "auto",
                }
            )
        updated["fallback_providers"] = chain

    return updated


def configure_aux_model(
    config: Mapping[str, Any],
    *,
    aux_model: str,
    base_url: str | None = None,
    context_length: int | None = None,
) -> dict[str, Any]:
    """Rebind auxiliary.compression to a specific Turbofit model ID."""
    updated = copy.deepcopy(dict(config))
    provider = provider_definition(base_url, context_length=context_length, aux_model=aux_model)
    raw_providers = updated.get("providers")
    providers = copy.deepcopy(dict(raw_providers)) if isinstance(raw_providers, Mapping) else {}
    providers["turbofit"] = provider
    updated["providers"] = providers
    existing = updated.get("custom_providers")
    legacy = list(existing) if isinstance(existing, list) else []
    legacy = [
        item
        for item in legacy
        if not (isinstance(item, Mapping) and str(item.get("name", "")).lower() == "turbofit")
    ]
    if legacy:
        updated["custom_providers"] = legacy
    else:
        updated.pop("custom_providers", None)
    _align_compression_context(updated, primary=True, context_length=context_length, aux_model=aux_model)
    return updated


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _provider_flags(config: Mapping[str, Any]) -> tuple[bool, bool, str]:
    model = config.get("model") if isinstance(config.get("model"), Mapping) else {}
    primary = str(model.get("provider", "")).lower() == "custom:turbofit"
    fallback = any(
        isinstance(item, Mapping)
        and str(item.get("provider", "")).lower() in {"custom:turbofit", "turbofit"}
        for item in (config.get("fallback_providers") or [])
    )
    named = config.get("providers") if isinstance(config.get("providers"), Mapping) else {}
    modern = named.get("turbofit") if isinstance(named.get("turbofit"), Mapping) else None
    legacy = config.get("custom_providers") or []
    legacy_match = next((
        item for item in legacy
        if isinstance(item, Mapping) and str(item.get("name", "")).lower() == "turbofit"
    ), None)
    modern_map: Mapping[str, Any] = modern or {}
    legacy_map: Mapping[str, Any] = legacy_match or {}
    endpoint = str(
        modern_map.get("api")
        or modern_map.get("base_url")
        or legacy_map.get("base_url")
        or DEFAULT_BASE_URL
    )
    return primary, fallback, endpoint


def gateway_health(base_url: str = DEFAULT_BASE_URL, timeout: float = 1.5) -> dict[str, Any]:
    endpoint = f"{_validated_base_url(base_url)}/models"
    try:
        with urlopen(endpoint, timeout=timeout) as response:  # noqa: S310 - user-configured local/Tailscale endpoint
            decoded = json.loads(response.read().decode("utf-8"))
        payload = decoded if isinstance(decoded, dict) else {}
        data = payload.get("data")
        ids = [item.get("id") for item in data if isinstance(item, dict)] if isinstance(data, list) else []
        return {"reachable": True, "endpoint": endpoint, "models": ids}
    except Exception as exc:
        return {"reachable": False, "endpoint": endpoint, "error": str(exc)}


def _live_usage() -> dict[str, Any]:
    gpus: list[dict[str, Any]] = []
    try:
        from turbofit_runtime.gpu import probe_gpus

        gpus = [sample.to_dict() for sample in probe_gpus()]
    except Exception:
        pass
    host: dict[str, Any] = {}
    try:
        from turbofit_runtime.hardware import probe_hardware

        hardware = probe_hardware()
        host = {
            "system_ram_mb": hardware.system_ram_mb,
            "host_usable_memory_mb": hardware.host_usable_memory_mb,
            "total_vram_mb": hardware.total_vram_mb,
            "total_usable_memory_mb": hardware.total_usable_memory_mb,
            "topology_key": hardware.topology_key,
        }
    except Exception:
        pass
    runtime = _load_json(RUNTIME_STATE_PATH) or {}
    tps = None
    for key in ("main_tps", "tps", "predicted_per_second"):
        value = runtime.get(key)
        if isinstance(value, (int, float)) and value > 0:
            tps = float(value)
            break
    return {"gpus": gpus, "host": host, "tps": tps, "runtime_keys": sorted(runtime)}


def _provider_catalog(config: Mapping[str, Any]) -> dict[str, Any]:
    named = config.get("providers") if isinstance(config.get("providers"), Mapping) else {}
    subscriptions = []
    for name, spec in named.items():
        token = str(name).strip()
        if not token or token.lower() == "turbofit":
            continue
        body = spec if isinstance(spec, Mapping) else {}
        configured = any(body.get(key) for key in ("api_key", "api", "base_url", "oauth"))
        subscriptions.append({
            "id": token,
            "label": SUBSCRIPTION_LABELS.get(token.lower(), token.replace("_", " ").title()),
            "kind": "nous-subscription" if token.lower() == "nous" else "subscription",
            "configured": bool(configured),
        })
    nous_free = [
        {
            "provider": "nous",
            "model": item["model"],
            "label": NOUS_FREE_LABELS.get(item["model"], item["model"]),
            "kind": "nous-free",
        }
        for item in NOUS_FREE_FALLBACK_CHAIN
    ]
    return {"subscriptions": subscriptions, "nous_free": nous_free}


def _local_scale_ladder(selection: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    requested = ""
    if isinstance(selection, Mapping):
        requested = str(selection.get("profile") or selection.get("requested") or "")
    stem = requested.replace("hardware-", "") if requested.startswith("hardware-") else "8gb"
    path = PLUGIN_ROOT / "runtime-profiles" / f"{stem}.yaml"
    steps: list[dict[str, Any]] = []
    if path.is_file():
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for rung in payload.get("rungs") or []:
                if not isinstance(rung, Mapping):
                    continue
                ident = str(rung.get("id") or "")
                steps.append({
                    "id": ident,
                    "label": ident.replace("local-", "").replace("-", " "),
                    "context": rung.get("context"),
                    "aux_mode": rung.get("aux_mode"),
                    "kind": "local",
                })
        except Exception:
            pass
    if not steps:
        steps = [
            {"id": "local-maple-131072", "label": "maple 131072", "context": 131072, "aux_mode": "shared-main", "kind": "local"},
            {"id": "local-maple-65536", "label": "maple 65536", "context": 65536, "aux_mode": "shared-main", "kind": "local"},
        ]
    steps.append({"id": "nous-free", "label": "Nous keyless free", "context": None, "aux_mode": "api", "kind": "api"})
    return steps


def status_snapshot(config: Mapping[str, Any], *, probe: bool = True) -> dict[str, Any]:
    primary, fallback, endpoint = _provider_flags(config)
    selection = _load_json(SELECTION_PATH)
    runtime = _load_json(RUNTIME_STATE_PATH)
    named_providers = config.get("providers")
    provider_map = named_providers if isinstance(named_providers, Mapping) else {}
    fallback_chain = [
        {"provider": str(item["provider"]), "model": str(item["model"])}
        for item in (config.get("fallback_providers") or [])
        if isinstance(item, Mapping)
        and isinstance(item.get("provider"), str)
        and item.get("provider")
        and isinstance(item.get("model"), str)
        and item.get("model")
    ]
    usage = _live_usage() if probe else {"gpus": [], "host": {}, "tps": None}
    return {
        "ok": True,
        "provider": {
            "registered": "turbofit" in provider_map or any(
                isinstance(item, Mapping) and str(item.get("name", "")).lower() == "turbofit"
                for item in (config.get("custom_providers") or [])
            ),
            "primary": primary,
            "fallback": fallback,
            "base_url": endpoint,
            "fallback_chain": fallback_chain,
        },
        "selection": selection,
        "runtime": runtime,
        "gateway": gateway_health(endpoint) if probe else {"reachable": None, "endpoint": endpoint},
        "tailnet": tailnet_status(),
        "platform": {"os": os.name, "sys_platform": sys.platform},
        "usage": usage,
        "hardware": _hardware_summary(usage),
        "catalog": _provider_catalog(config),
        "scale_ladder": _local_scale_ladder(selection),
        "dials": _dials(selection, usage),
    }


def _hardware_summary(usage: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return a compact inventory from the same live host probe as status."""
    host = usage.get("host") if isinstance(usage, Mapping) else None
    if not isinstance(host, Mapping) or not host:
        return None
    summary = {
        "system_ram_mb": host.get("system_ram_mb"),
        "host_usable_memory_mb": host.get("host_usable_memory_mb"),
        "total_vram_mb": host.get("total_vram_mb"),
        "total_usable_memory_mb": host.get("total_usable_memory_mb"),
        "topology_key": host.get("topology_key"),
        "devices": usage.get("gpus", []) if isinstance(usage, Mapping) else [],
    }
    summary["inventory_available"] = all(
        summary.get(key) is not None
        for key in ("system_ram_mb", "host_usable_memory_mb", "total_vram_mb", "total_usable_memory_mb", "topology_key")
    )
    return summary


def _dials(selection: Mapping[str, Any] | None, usage: Mapping[str, Any] | None) -> dict[str, Any]:
    """The three dials: memory pressure, context window, and the fallback chain.

    Never raises: a status call must still answer when the chain document is missing or
    a probe came back empty.
    """
    try:
        from turbofit_runtime.chain import dials_for_selection

        return dials_for_selection(usage=usage, selection=selection)
    except Exception as exc:  # pragma: no cover - defensive surface
        return {"error": str(exc)}


def select_profile(profile: str) -> dict[str, Any]:
    requested = str(profile or "auto").strip()
    combination_id = None
    if requested != "auto" and not requested.startswith("hardware-") and not requested.startswith("manual-"):
        combination_id = requested
        requested = prepare_manual_profile(requested)
    script = PLUGIN_ROOT / "scripts" / "turbofit-runtime"
    if not script.is_file():
        raise FileNotFoundError(f"missing runtime selector: {script}")
    result = subprocess.run(
        [sys.executable, str(script), "set", requested],
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )
    try:
        parsed = json.loads(result.stdout or result.stderr)
        payload: dict[str, Any] = parsed if isinstance(parsed, dict) else {"output": parsed}
    except ValueError:
        payload = {"output": (result.stdout or result.stderr).strip()}
    if result.returncode:
        raise RuntimeError(payload.get("error") or payload.get("output") or "profile selection failed")
    if combination_id is not None:
        payload["combination_id"] = combination_id
        controller_available = os.name != "nt" and bool(shutil.which("systemctl"))
        active = False
        if controller_available:
            active = subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", "turbofit-controller.service"],
                check=False,
                timeout=15,
            ).returncode == 0
        if active:
            restarted = subprocess.run(
                ["systemctl", "--user", "restart", "turbofit-controller.service"],
                text=True,
                capture_output=True,
                check=False,
                timeout=60,
            )
            if restarted.returncode:
                raise RuntimeError((restarted.stderr or "failed to reload Turbofit controller").strip())
        payload["controller_restarted"] = active
    return payload


def combination_snapshot() -> dict[str, Any]:
    """Return every current exact configuration with fit or incompatibility evidence."""
    script = PLUGIN_ROOT / "scripts" / "turbofit-runtime-recommend"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--json",
            "--limit",
            "10000",
            "--prefer",
            "balanced",
            "--evidence-scope",
            "portable-fit",
        ],
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
        env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
    )
    try:
        rows = json.loads(result.stdout)
    except ValueError as exc:
        raise RuntimeError((result.stderr or "failed to enumerate exact combinations").strip()) from exc
    no_match = result.returncode == 1 and rows == []
    if (result.returncode and not no_match) or not isinstance(rows, list):
        raise RuntimeError((result.stderr or "failed to enumerate exact combinations").strip())
    from turbofit_runtime.catalog_campaign import build_configuration_index
    from turbofit_runtime.model_catalog import ModelCatalog

    catalog = ModelCatalog.load(PLUGIN_ROOT / "references/model-catalog.json")
    configurations = json.loads(
        (PLUGIN_ROOT / "references/configuration-matrix.json").read_text(encoding="utf-8")
    )
    index = build_configuration_index(configurations, catalog)
    models = {item.id: item for item in catalog.models}
    for row in rows:
        configuration = index.get(str(row.get("profile")))
        if configuration is None:
            continue
        main = models[str(configuration["main"])]
        raw_aux = str(configuration["auxiliary"])
        auxiliary = main if raw_aux == "auto" else models[raw_aux]
        row.update({
            "main_catalog_id": main.id,
            "main_name": main.name,
            "main_quantization": main.quantization,
            "main_runtime_features": list(main.runtime_features),
            "aux_catalog_id": raw_aux,
            "aux_name": auxiliary.name if raw_aux != "auto" else f"Shared main ({main.name})",
            "aux_quantization": auxiliary.quantization,
            "aux_runtime_features": list(auxiliary.runtime_features),
        })
    return {
        "ok": True,
        "combinations": rows,
        "compatible": sum(bool(row.get("fit")) for row in rows if isinstance(row, Mapping)),
        "total": len(rows),
        "policy": "current-recipe-evidence-and-physical-fit",
    }


def prepare_manual_profile(profile_id: str) -> str:
    """Materialize one exact validated combination for the adaptive controller."""
    from turbofit_runtime.catalog_campaign import build_configuration_index
    from turbofit_runtime.hardware import probe_hardware
    from turbofit_runtime.manual_profiles import write_manual_profile
    from turbofit_runtime.model_catalog import ModelCatalog
    from turbofit_runtime.recipes import RecipeBook

    choices = combination_snapshot()["combinations"]
    selected = next((item for item in choices if item.get("profile") == profile_id), None)
    if selected is None:
        raise ValueError(f"unknown or stale exact combination: {profile_id}")
    if not selected.get("fit"):
        raise ValueError(str(selected.get("fit_reason") or f"combination does not fit: {profile_id}"))
    profiles = json.loads(
        (PLUGIN_ROOT / "references/successful-runtime-profiles.json").read_text(encoding="utf-8")
    ).get("profiles") or {}
    entry = profiles.get(profile_id)
    if not isinstance(entry, Mapping):
        raise ValueError(f"missing exact runtime profile: {profile_id}")
    configurations = json.loads(
        (PLUGIN_ROOT / "references/configuration-matrix.json").read_text(encoding="utf-8")
    )
    catalog = ModelCatalog.load(PLUGIN_ROOT / "references/model-catalog.json")
    configuration = build_configuration_index(configurations, catalog).get(profile_id)
    if configuration is None:
        raise ValueError(f"exact combination is not canonical: {profile_id}")
    recipe = RecipeBook.load(PLUGIN_ROOT / "references/model-recipes.json").resolve_catalog_configuration(configuration)
    state = _load_json(PLUGIN_ROOT / "references/catalog-campaign-state.json") or {"rows": {}}
    record = (state.get("rows") or {}).get(profile_id) or {}
    enriched = {**entry, "production_recipe_sha256": record.get("recipe_sha256")}
    generated_id = f"manual-{profile_id}"
    write_manual_profile(
        Path.home() / ".config/turbofit",
        profile_id=generated_id,
        profile_entry=enriched,
        recipe=recipe,
        hardware=probe_hardware(),
    )
    return generated_id


def recommendation_snapshot(
    preference: str | None = None,
    *,
    limit: int = 3,
    refresh_hardware: bool = False,
) -> dict[str, Any]:
    """Run TurboFit Check: scan physical hardware and return evidence-backed choices."""

    requested = str(preference or "").strip().lower() or None
    if requested == "quality":
        requested = "intelligence"
    elif requested == "context":
        requested = "balanced"
    if requested not in {None, "intelligence", "balanced", "speed"}:
        raise ValueError("preference must be intelligence, balanced, or speed")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
        raise ValueError("limit must be an integer from 1 to 20")

    hardware = probe_hardware(refresh=refresh_hardware)
    script = PLUGIN_ROOT / "scripts" / "turbofit-runtime-recommend"
    if not script.is_file():
        raise FileNotFoundError(f"missing recommendation engine: {script}")
    preferences = (requested,) if requested else ("intelligence", "balanced", "speed")
    recommendations: dict[str, list[dict[str, Any]]] = {}
    errors: dict[str, str] = {}
    for name in preferences:
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "--json",
                "--fit-only",
                "--limit",
                str(limit),
                "--prefer",
                name,
            ],
            text=True,
            capture_output=True,
            timeout=90,
            check=False,
            env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
        )
        try:
            payload = json.loads(result.stdout)
        except ValueError:
            payload = []
        recommendations[name] = payload if isinstance(payload, list) else []
        if result.returncode and not recommendations[name]:
            errors[name] = (result.stderr or "no evidence-backed configuration fits").strip()

    portable_preference = requested or "balanced"
    portable = subprocess.run(
        [
            sys.executable,
            str(script),
            "--json",
            "--fit-only",
            "--limit",
            str(limit),
            "--prefer",
            portable_preference,
            "--evidence-scope",
            "portable-fit",
        ],
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
        env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
    )
    try:
        portable_payload = json.loads(portable.stdout)
    except ValueError:
        portable_payload = []
    exact_profiles = {
        str(item.get("profile"))
        for rows in recommendations.values()
        for item in rows
        if isinstance(item, Mapping)
    }
    compatible_lanes = [
        item
        for item in (portable_payload if isinstance(portable_payload, list) else [])
        if isinstance(item, Mapping) and str(item.get("profile")) not in exact_profiles
    ]
    if portable.returncode and not compatible_lanes:
        errors["portable_fit"] = (portable.stderr or "no portable local lane fits").strip()
    return {
        "ok": any(recommendations.values()) or bool(compatible_lanes),
        "process": "TurboFit Check",
        "hardware": {
            **asdict(hardware),
            "topology_key": hardware.topology_key,
            "total_vram_mb": hardware.total_vram_mb,
            "total_usable_memory_mb": hardware.total_usable_memory_mb,
        },
        "hardware_cache": hardware_cache_status(),
        "requested_preference": requested,
        "preferences": list(preferences),
        "recommendations": recommendations,
        "compatible_lanes": compatible_lanes,
        "compatible_lane_policy": "only Fit List mains for this topology; dense 27B is not offered on 8 GB VRAM",
        "errors": errors,
    }


def hardware_inventory_snapshot(*, refresh: bool = False) -> dict[str, Any]:
    """Return a safe hardware summary without changing the active selection."""
    hardware = probe_hardware(refresh=refresh)
    return {
        "ok": True,
        "message": "Hardware inventory refreshed; the active selection was not changed."
        if refresh else "Hardware inventory read; the active selection was not changed.",
        "hardware": {
            "os": hardware.os,
            "architecture": hardware.architecture,
            "system_ram_mb": hardware.system_ram_mb,
            "devices": [
                {
                    "index": device.index,
                    "name": device.name,
                    "vendor": device.vendor,
                    "backend": device.backend,
                    "memory_total_mb": device.memory_total_mb,
                    "compute_capability": device.compute_capability,
                }
                for device in hardware.devices
            ],
            "topology_key": hardware.topology_key,
            "total_vram_mb": hardware.total_vram_mb,
            "total_usable_memory_mb": hardware.total_usable_memory_mb,
        },
        "hardware_cache": hardware_cache_status(),
        "selection_unchanged": True,
    }


def hardware_tier_snapshot() -> dict[str, Any]:
    """Return all eight tier candidates with explicit evidence and score status."""
    from turbofit_runtime.hardware import probe_hardware
    from turbofit_runtime.tier_report import build_tier_report

    return build_tier_report(PLUGIN_ROOT, probe_hardware())


def _multimodal_models_root(config: Mapping[str, Any] | None) -> Path:
    """Where local media weights live; overridable through the Turbofit config."""
    turbofit = config.get("turbofit") if isinstance(config, Mapping) else None
    multimodal = turbofit.get("multimodal") if isinstance(turbofit, Mapping) else None
    configured = multimodal.get("models_root") if isinstance(multimodal, Mapping) else None
    if isinstance(configured, str) and configured:
        return Path(configured).expanduser()
    return Path.home() / "Models" / "storage"


def probe_multimodal_runtimes(
    catalog,
    models_root: str | Path,
) -> dict[str, dict[str, Any]]:
    """Probe every local runtime the catalog references, with its pinned weights."""
    from turbofit_runtime import media_pipeline as mp

    states: dict[str, dict[str, Any]] = {}
    for model in catalog.models:
        if model.runtime in mp.DELEGATED_RUNTIMES:
            continue
        weights = mp.catalog_component_paths(model, models_root)
        state = mp.probe_runtime(
            model.runtime,
            weights=weights,
            download_command=mp.catalog_download_command(model, models_root),
        ).as_dict()
        previous = states.get(model.runtime)
        # A runtime shared by several entries is usable if any entry's weights are.
        if previous is None or (state["ready"] and not previous["ready"]):
            states[model.runtime] = state
    return states


HERMES_PROVIDER_KEYS = {"image": "image_gen", "video": "video_gen"}


def apply_hermes_provider_status(
    payload: dict[str, Any], config: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Downgrade builtin Hermes media rows whose provider section is not configured.

    ``hermes`` is a delegated runtime, so Turbofit cannot probe it directly.  The
    config it is handed is the only evidence available: without a provider
    section the option must not be advertised as ready.
    """
    config = config if isinstance(config, Mapping) else {}
    for modality, key in HERMES_PROVIDER_KEYS.items():
        provider = config.get(key)
        configured = isinstance(provider, Mapping) and any(
            value for value in provider.values()
        )
        for row in payload.get("modalities", {}).get(modality, []):
            if row.get("runtime") != "hermes" or configured:
                continue
            row["action"] = "install-adapter"
            row["blocked_by"] = "waiting-config"
            row["fix_command"] = f"set {key} in the Hermes config to a working provider"
    return payload


def multimodal_snapshot(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return hardware-fit multimodal options, runtime readiness and the user's selections."""
    from turbofit_runtime.hardware import probe_hardware
    from turbofit_runtime.multimodal import MultimodalCatalog, recommend_multimodal

    catalog = MultimodalCatalog.load(MULTIMODAL_CATALOG)
    runtimes = probe_multimodal_runtimes(catalog, _multimodal_models_root(config))
    payload = recommend_multimodal(
        hardware=probe_hardware(),
        catalog=catalog,
        runtimes=runtimes,
    )
    payload["runtimes"] = runtimes
    apply_hermes_provider_status(payload, config)
    selected: dict[str, Any] = {}
    if isinstance(config, Mapping):
        turbofit = config.get("turbofit")
        if isinstance(turbofit, Mapping):
            multimodal = turbofit.get("multimodal")
            if isinstance(multimodal, Mapping) and isinstance(multimodal.get("selected"), Mapping):
                selected = dict(multimodal["selected"])
    payload["selected"] = selected
    return payload


def _write_home_config(home: Path, config: Mapping[str, Any]) -> Path:
    """Merge *config* into one home's config.yaml and write it.

    Hermes' ``save_config`` always targets the *active* home (it resolves
    ``get_config_path()``), so calling it once per profile rewrote the current
    home N times and never reached a profile -- a serve/tailnet URL published
    for a profile silently landed in the wrong file. Writing each home's own
    config.yaml is the only way to reach them.
    """
    path = home / "config.yaml"
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = {}
        if isinstance(loaded, Mapping):
            existing = dict(loaded)
    merged = _deep_merge_mapping(existing, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(merged, sort_keys=False, allow_unicode=True),
                    encoding="utf-8")
    return path


def _deep_merge_mapping(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Overlay wins, except where both sides are mappings (then merge)."""
    merged = dict(base)
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge_mapping(current, value)
        else:
            merged[key] = value
    return merged


def ensure_provider_registered(
    *, hermes_home: Path | None = None, base_url: str | None = None,
) -> list[str]:
    """Give every Hermes home ``providers.turbofit``, idempotently.

    A freshly created profile (TurboSouth included) has no Turbofit provider, so
    ``custom:turbofit`` fails with "Unknown provider" on its first request. This
    is the heal that runs at plugin registration.
    """
    touched: list[str] = []
    for home in hermes_homes(hermes_home):
        path = home / "config.yaml"
        payload: dict[str, Any] = {}
        if path.is_file():
            try:
                loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                loaded = {}
            if isinstance(loaded, Mapping):
                payload = dict(loaded)
        providers = payload.get("providers")
        if isinstance(providers, Mapping) and isinstance(providers.get("turbofit"), Mapping):
            continue
        try:
            updated = configure_hermes(payload, base_url=base_url)
        except Exception:  # noqa: BLE001 - a heal must never break registration
            continue
        touched.append(str(_write_home_config(home, updated)))
    return touched


def _save_configuration_to_all_homes(config: dict | str, *, base_url: str | None = None) -> None:
    """Fan a configuration out to every Hermes profile home."""
    if isinstance(config, str):
        # Older callers passed the URL alone; treat it as the base URL.
        config, base_url = {}, (base_url or config)
    if base_url:
        config = dict(config)
        providers = config.get("providers")
        if providers is None:
            providers = {}
        if isinstance(providers, Mapping):
            merged_providers = dict(providers)
            merged_providers["turbofit"] = provider_definition(
                base_url,
                context_length=None,
                aux_model="active:aux",
            )
            config["providers"] = merged_providers
        # A non-mapping providers section is not ours to rewrite: leave the
        # configuration exactly as the caller built it.
    current = Path(os.getenv("HERMES_HOME") or Path.home() / ".hermes")
    default = _default_hermes_home(current)
    for home in hermes_homes(current):
        # A sibling directory without config.yaml may be plugin data or a deleted profile.
        if home not in (default, current) and not (home / "config.yaml").is_file():
            continue
        try:
            _write_home_config(home, config)
        except OSError:
            continue


def apply_configuration(
    *,
    primary: bool,
    fallback: bool | None,
    fallback_chain: list[Mapping[str, Any]] | None = None,
    multimodal: Mapping[str, str] | None = None,
    profile: str | None,
    base_url: str | None,
    install_turbosouth: bool = False,
    install_desktop: bool = False,
    install_lemonade: bool = False,
    install_native: bool = False,
    install_freetoken: bool = False,
    publish_tailnet_routes: bool = True,
    dashboard_local_port: int = 9127,
    provider_local_port: int = 8091,
    dashboard_https_port: int = 9444,
    provider_https_port: int = 9443,
) -> dict[str, Any]:
    from hermes_cli.config import load_config, save_config

    with _CONFIG_LOCK:
        hardware = probe_hardware()
        apple_hardware = profile == "auto" and _apple_mlx_hardware(hardware)
        families = recommended_artifact_families(hardware=hardware) if apple_hardware else None
        apple_family = families[0] if families else None
        apple_mlx = apple_family in ("qwen3-8-27b-gsq-rco-iq3s", "qwen3-8-27b-gsq-rco-iq3xxs")
        if apple_family and "-mlx-" in apple_family and not apple_mlx:
            raise RuntimeError(
                f"managed Apple MLX artifact is not pinned for {apple_family}; setup is blocked"
            )
        if apple_mlx and not install_native:
            raise ValueError(
                "Apple MLX auto activation requires install_native=true because it installs "
                "the pinned runtime and starts loopback model and gateway processes"
            )
        turbosouth = install_turbosouth_profile() if install_turbosouth else None
        desktop = install_desktop_plugin() if install_desktop else None
        lemonade = install_lemonade_runtime() if install_lemonade else None
        native = install_native_runtime() if install_native and not apple_mlx else None
        freetoken = install_freetoken_runtime() if install_freetoken else None
        models = ensure_recommended_models(families=families) if families else ensure_recommended_models()
        mlx_runtime = install_mlx_runtime() if apple_mlx else None
        publication = (
            ensure_tailnet(
                dashboard_local_port=dashboard_local_port,
                provider_local_port=provider_local_port,
                dashboard_https_port=dashboard_https_port,
                provider_https_port=provider_https_port,
            )
            if publish_tailnet_routes
            else None
        )
        # Serving on the tailnet is the default, not an opt-in: every install
        # publishes its endpoint so other TurboFit nodes can reach it. When
        # Tailscale is absent or down, publication reports why and the provider
        # stays on its loopback URL — connected either way, never unconfigured.
        effective_base_url = (publication or {}).get("provider_base_url") or base_url
        original_config = load_config()
        configured = configure_hermes(
            original_config,
            primary=primary,
            fallback=fallback,
            fallback_chain=list(NOUS_FREE_FALLBACK_CHAIN) if fallback_chain is None else fallback_chain,
            base_url=effective_base_url,
        )
        if multimodal is not None:
            from turbofit_runtime.multimodal import MultimodalCatalog, configure_multimodal

            configured = configure_multimodal(
                configured,
                selections=multimodal,
                catalog=MultimodalCatalog.load(MULTIMODAL_CATALOG),
            )
        save_config(configured, merge_existing=False)
        try:
            selected = (
                activate_apple_mlx_stack()
                if apple_mlx
                else (select_profile(profile) if profile else None)
            )
        except Exception:
            save_config(original_config, merge_existing=False)
            raise
    return {
        "ok": True,
        "configured": True,
        "selection": selected,
        "tailnet": publication,
        "turbosouth": turbosouth,
        "desktop_plugin": desktop,
        "lemonade": lemonade,
        "native_runtime": native,
        "mlx_runtime": mlx_runtime,
        "freetoken_runtime": freetoken,
        "models": models,
        "restart_required": True,
    }


def handle_status(_args: dict[str, Any], **_: Any) -> str:
    try:
        from hermes_cli.config import load_config

        return json.dumps(status_snapshot(load_config()))
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)})


def handle_configure(args: dict[str, Any], **_: Any) -> str:
    try:
        primary = args.get("primary", False)
        fallback = args.get("fallback") if "fallback" in args else None
        publish_routes = args.get("publish_tailnet", True)
        install_turbosouth = args.get("install_turbosouth", False)
        install_desktop = args.get("install_desktop", False)
        install_lemonade = args.get("install_lemonade", False)
        install_native = args.get("install_native", False)
        install_freetoken = args.get("install_freetoken", False)
        if (
            not isinstance(primary, bool)
            or (fallback is not None and not isinstance(fallback, bool))
            or not isinstance(publish_routes, bool)
            or not isinstance(install_turbosouth, bool)
            or not isinstance(install_desktop, bool)
            or not isinstance(install_lemonade, bool)
            or not isinstance(install_native, bool)
            or not isinstance(install_freetoken, bool)
        ):
            raise ValueError("setup switches must be booleans")
        profile = args.get("profile")
        base_url = args.get("base_url")
        fallback_chain = args.get("fallback_chain")
        multimodal = args.get("multimodal")
        if profile is not None and not isinstance(profile, str):
            raise ValueError("profile must be a string")
        if base_url is not None and not isinstance(base_url, str):
            raise ValueError("base_url must be a string")
        if fallback_chain is not None and not isinstance(fallback_chain, list):
            raise ValueError("fallback_chain must be a list")
        if multimodal is not None and not isinstance(multimodal, Mapping):
            raise ValueError("multimodal must be an object")
        ports = {
            name: args.get(name, default)
            for name, default in {
                "dashboard_local_port": 9127,
                "provider_local_port": 8091,
                "dashboard_https_port": 9444,
                "provider_https_port": 9443,
            }.items()
        }
        if any(isinstance(value, bool) or not isinstance(value, int) for value in ports.values()):
            raise ValueError("Tailscale ports must be integers")
        result = apply_configuration(
            primary=primary,
            fallback=fallback,
            fallback_chain=fallback_chain,
            multimodal=multimodal,
            profile=profile,
            base_url=base_url,
            publish_tailnet_routes=publish_routes,
            install_turbosouth=install_turbosouth,
            install_desktop=install_desktop,
            install_lemonade=install_lemonade,
            install_native=install_native,
            install_freetoken=install_freetoken,
            **ports,
        )
        return json.dumps(result)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)})

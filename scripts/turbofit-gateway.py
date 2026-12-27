#!/usr/bin/env python3
"""
turbofit-gateway — dynamic local reverse proxy for Hermes Agent.

Sits behind nginx on port 8091 and follows the atomically published local
main/aux routes. The default provider is local-only: unavailable local models
return a clear 503/204 rather than invoking an API model. Legacy API routing
code is disabled unless TURBOFIT_ALLOW_API=true is explicitly set.

Runs on :8091
"""

import hashlib
import http.client
import ipaddress
import json
import math
import select
import socket
import subprocess
import os
import sys
import time
import logging
import threading
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlsplit
import urllib.error
import urllib.request
from urllib.request import urlopen

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [gate] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# pythonw discards stderr, so mirror logs to a rotating file or deaths leave no trace
if os.name == "nt":
    _GATE_LOG_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "hermes" / "logs"
else:
    _GATE_LOG_DIR = Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local/state")) / "turbofit"
try:
    _GATE_LOG_DIR.mkdir(parents=True, exist_ok=True)
    from logging.handlers import RotatingFileHandler

    logging.getLogger().addHandler(
        RotatingFileHandler(
            _GATE_LOG_DIR / "turbofit-gateway.log",
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
    )
except OSError:
    pass  # stderr logging still works if the file is unavailable

log = logging.getLogger("gate")

HOME = os.path.expanduser("~")
CATALOG = os.environ.get("TURBOFIT_CATALOG", f"{HOME}/.config/turbofit/models.yaml")
PREFS = os.environ.get("TURBOFIT_PREFS", f"{HOME}/.config/turbofit/preferences.yaml")
HERMES_HOME = os.environ.get("HERMES_HOME", f"{HOME}/.hermes")
STATE_HOME = os.environ.get("XDG_STATE_HOME", f"{HOME}/.local/state")
FALLBACK_PATH = os.environ.get(
    "TURBOFIT_FALLBACK_MANIFEST",
    f"{HOME}/.config/turbofit/fallback-models.yaml",
)
CONTROLLER_STATUS = os.environ.get(
    "TURBOFIT_CONTROLLER_STATUS",
    f"{STATE_HOME}/turbofit/controller-status.json",
)
RUNTIME_STATE = os.environ.get(
    "TURBOFIT_RUNTIME_STATE",
    f"{STATE_HOME}/turbofit/runtime-state.json",
)
CAMPAIGN_LEASE = os.environ.get(
    "TURBOFIT_CAMPAIGN_LEASE",
    f"{STATE_HOME}/turbofit/campaign-lease.json",
)
CAMPAIGN_GATEWAY = os.environ.get("TURBOFIT_CAMPAIGN_GATEWAY", "0").lower() in {
    "1", "true", "yes", "on",
}
SCRIPT_DIR = Path(__file__).resolve().parent
PROFILES = os.environ.get(
    "TURBOFIT_RUNTIME_PROFILES",
    str(SCRIPT_DIR.parent / "references" / "successful-runtime-profiles.json"),
)
REASONING_POLICIES = os.environ.get(
    "TURBOFIT_REASONING_POLICIES",
    str(SCRIPT_DIR.parent / "references" / "reasoning-policies.json"),
)
sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))
from turbofit_runtime.request_normalisation import (  # noqa: E402
    apply_stream_usage_default,
    caller_controls_reasoning,
    normalise_reasoning_budget,
    reasoning_is_disabled,
    strip_reasoning_effort_if_disabled,
)
RUNTIME_CLI = os.environ.get("TURBOFIT_RUNTIME_CLI", str(SCRIPT_DIR / "turbofit-runtime"))
RECOMMENDER = os.environ.get("TURBOFIT_RECOMMENDER", str(SCRIPT_DIR / "turbofit-runtime-recommend"))
SELF_PORT = int(os.environ.get("TURBOFIT_GATEWAY_PORT", "8091"))  # never pick a model on our own port
ALLOW_API = os.environ.get("TURBOFIT_ALLOW_API", "").strip().lower() in {"1", "true", "yes"}

_activation_lock = threading.Lock()
# Profiles whose activation is still running detached: a request for one is a
# retryable "loading", not an unknown model.
_loading_profiles: set = set()
_inflight_lock = threading.Lock()
_inflight_requests: dict[str, float] = {}

_cache = {"main": None, "aux": None, "ts": 0}
CACHE_TTL = 10


def client_address_allowed(address):
    """Admit loopback, RFC1918/LAN and tailnet (100.64.0.0/10) clients only.

    The gateway is an unauthenticated model proxy. Binding it beyond loopback
    is what makes tailnet federation work, so the exposure is scoped by source
    instead of by interface: a stray port-forward to the public internet still
    cannot use it.
    """
    try:
        ip = ipaddress.ip_address(str(address).split("%", 1)[0])
    except ValueError:
        return False
    if ip.is_loopback or ip.is_private or ip.is_link_local:
        return True
    return ip.version == 4 and ip in ipaddress.ip_network("100.64.0.0/10")


def browser_origin_allowed(origin):
    """Allow browser access only from loopback-hosted Hermes frontends."""
    if not origin:
        return False
    try:
        parsed = urlsplit(str(origin).strip())
    except Exception:
        return False
    return (
        parsed.scheme in {"http", "https"}
        and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    )


def campaign_lease_active():
    """Return true only for a live campaign owner; stale markers fail open."""
    if CAMPAIGN_GATEWAY:
        return False
    try:
        with open(CAMPAIGN_LEASE) as handle:
            lease = json.load(handle)
        if (
            lease.get("schema") != "turbofit.campaign-lease/v1"
            or lease.get("gateway_policy") != "api-fallback-only"
        ):
            return False
        owner_pid = int(lease.get("owner_pid") or 0)
        if owner_pid <= 0:
            return False
        os.kill(owner_pid, 0)
        return True
    except PermissionError:
        return True
    except (FileNotFoundError, ProcessLookupError, OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _peek_flags():
    """Return non-blocking socket peek flags available on the host platform."""
    return socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)

# Graceful-degradation tunables (overridable via env)
STALL_TIMEOUT_S = float(os.environ.get("TURBOFIT_STALL_TIMEOUT", "90"))  # max wait while local loads
STALL_POLL_S = float(os.environ.get("TURBOFIT_STALL_POLL", "2"))  # poll interval while waiting
PROXY_BACKEND_TIMEOUT_S = float(os.environ.get("TURBOFIT_BACKEND_TIMEOUT", "300"))  # per-request upstream timeout
# How long a request waits for a cold model to load before answering "retryable".
# Fifteen minutes of silence is not a latency budget, it is a hang.
ACTIVATION_WAIT_S = float(os.environ.get("TURBOFIT_ACTIVATION_WAIT_S", "25"))
AUX_MAX_TOKENS = int(os.environ.get("TURBOFIT_AUX_MAX_TOKENS", "4096"))  # bound aux work to lifecycle deadlines
AUX_ENABLE_THINKING = os.environ.get("TURBOFIT_AUX_ENABLE_THINKING", "0").lower() in ("1", "true", "yes")
MAIN_ENABLE_THINKING = os.environ.get("TURBOFIT_MAIN_ENABLE_THINKING", "1").lower() in ("1", "true", "yes")
PORT_PROBE_TIMEOUT_S = float(os.environ.get("TURBOFIT_PORT_PROBE", "1.5"))  # TCP connect check


def load_yaml(path):
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def runtime_profiles():
    """Return the tested profile catalog keyed by stable, portable IDs."""
    try:
        with open(PROFILES) as f:
            data = json.load(f)
    except Exception:
        return {}
    profiles = data.get("profiles") or {}
    return profiles if isinstance(profiles, dict) else {}


def reasoning_policy_for(backend):
    """Resolve the opt-in reasoning budget policy for one backend route.

    Policies are keyed by route alias (or route-level ``reasoning_policy``
    metadata published with the route) and are backend-aware: only the
    configured affected backend/model is normalised, never every model.
    """
    if backend.get("is_api"):
        return None
    route_policy = backend.get("reasoning_policy")
    if isinstance(route_policy, dict):
        return route_policy
    alias = str(backend.get("alias") or "").strip()
    if not alias:
        return None
    try:
        with open(REASONING_POLICIES, encoding="utf-8-sig") as f:
            policies = json.load(f)
    except FileNotFoundError:
        if "TURBOFIT_REASONING_POLICIES" in os.environ:
            raise ValueError("configured reasoning policies file is missing")
        return None
    except (OSError, ValueError) as exc:
        raise ValueError("configured reasoning policies file is unreadable or invalid") from exc
    if not isinstance(policies, dict) or not isinstance(policies.get("policies"), dict):
        raise ValueError("reasoning policies must contain a policies mapping")
    policy = policies["policies"].get(alias)
    if policy is not None and (not isinstance(policy, dict) or not policy):
        raise ValueError("configured reasoning policy must be a non-empty mapping")
    return policy


def _discover_local_models() -> list[dict]:
    """Discover models from local runtimes registered in the runtime state."""
    models: list[dict] = []
    try:
        with open(RUNTIME_STATE, encoding="utf-8-sig") as handle:
            state = json.load(handle)
        routes = (state.get("routes") or {}) if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return models
    main_alias = ""
    main_kind = ""
    main_base_url = ""
    main_route = routes.get("main")
    if isinstance(main_route, dict):
        main_alias = str(main_route.get("alias") or "").strip()
        main_kind = str(main_route.get("kind") or "").strip()
        main_base_url = str(main_route.get("base_url") or "").rstrip("/")
        if not main_base_url:
            port = main_route.get("port")
            if isinstance(port, int) and port > 0:
                main_base_url = f"http://127.0.0.1:{port}"
    seen = set()
    for role in ("main", "aux"):
        route = routes.get(role)
        if not isinstance(route, dict):
            continue
        kind = str(route.get("kind") or "").strip()
        alias = str(route.get("alias") or "").strip()
        if role == "aux" and kind == "shared-main":
            # A shared-main aux has no model of its own; it rides on the main
            # route's backing alias and endpoint while keeping role "aux".
            if main_kind != "local" or not main_alias:
                continue
            model_id = main_alias
            mode = "shared-main"
            base_url = main_base_url
        else:
            # Only physical local routes carry a catalogue identity; api-policy
            # and other kinds have no model of their own.
            if kind != "local" or not alias or alias in seen:
                continue
            model_id = alias
            mode = "local"
            base_url = str(route.get("base_url") or "").rstrip("/")
            if not base_url:
                port = route.get("port")
                if isinstance(port, int) and port > 0:
                    base_url = f"http://127.0.0.1:{port}"
        seen.add(model_id)
        ctx = _live_n_ctx(route) or 65536
        models.append({
            "id": model_id,
            "object": "model",
            "owned_by": "turbofit",
            "description": f"Local — {model_id}",
            "context_length": ctx,
            "source": "local",
            "base_url": base_url,
            "metadata": {
                "role": role,
                "backing_model": model_id,
                "residency": "unknown",
                "mode": mode,
                "observed_at": None,
                "freshness": {"age_s": None, "max_age_s": 15.0, "stale": True},
            },
        })
    # Strata engine services run outside the controller (systemd-managed).
    # Discover them on well-known ports so they appear in /v1/models.
    _STRATA_PORTS = (8082, 8083)
    for port in _STRATA_PORTS:
        if not port_is_open(port):
            continue
        try:
            with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as response:
                payload = json.load(response)
        except Exception:
            continue
        for item in payload.get("data", []):
            model_id = str(item.get("id") or "").strip()
            if not model_id or model_id in seen:
                continue
            seen.add(model_id)
            ctx = _positive_context((item.get("meta") or {}).get("n_ctx")) or 65536
            models.append({
                "id": model_id,
                "object": "model",
                "owned_by": "turbofit",
                "description": f"Local — {model_id} (Strata)",
                "context_length": ctx,
                "source": "local",
                "base_url": f"http://127.0.0.1:{port}",
                "metadata": {
                    "role": "main",
                    "backing_model": model_id,
                    "residency": "unknown",
                    "mode": "local",
                    "observed_at": None,
                    "freshness": {"age_s": None, "max_age_s": 15.0, "stale": True},
                },
            })
    return models


# Remote (tailnet) discovery is expensive: it spawns a `tailscale status`
# subprocess, DNS+TCP-probes every online peer, then fetches each peer's
# /v1/models. Running it on every request makes the catalog flaky — any
# transient hiccup (tailscaled lock contention, a MagicDNS stall, a busy
# peer) drops remote models for that one request and turns a live model
# into a 400. Cache the result per peer-configuration with
# stale-while-revalidate instead: while a refresh is in flight or fails,
# serve the last known-good catalog rather than dropping peers.
REMOTE_CACHE_TTL_S = float(os.environ.get("TURBOFIT_REMOTE_CACHE_TTL", "30"))
_remote_cache: dict[tuple, dict] = {}
_remote_cache_lock = threading.Lock()
_remote_discovery_lock = threading.Lock()


_node_advertisement_cache: dict = {}


def node_advertisement_payload() -> dict:
    """This node's memory/capability bands, advertised to tailnet peers.

    Cached: probing hardware shells out to nvidia-smi/rocm-smi/vulkaninfo and
    must not run on every /health or /v1/models call. Failure is reported
    rather than raised — a gateway that cannot probe GPU still serves.
    """
    if _node_advertisement_cache:
        return _node_advertisement_cache
    try:
        from turbofit_runtime.tailnet import node_advertisement

        payload = node_advertisement(provider_port=SELF_PORT)
    except Exception as exc:  # noqa: BLE001 - advertisement is best-effort
        payload = {"error": f"hardware probe unavailable: {exc}", "provider_port": SELF_PORT}
    _node_advertisement_cache.update(payload)
    return _node_advertisement_cache


def _remote_models_or_empty():
    """Cached federated catalog for health reporting. Never triggers discovery."""
    with _remote_cache_lock:
        cached = dict(_remote_cache)
    freshest = None
    for payload in cached.values():
        stamp = payload.get("ts") if isinstance(payload, dict) else None
        if isinstance(stamp, (int, float)) and (freshest is None or stamp > freshest[0]):
            freshest = (stamp, payload.get("models") or [])
    return freshest[1] if freshest else []


def _remote_peers_spec() -> tuple:
    """Stable identity of the peer configuration, used as cache key.

    Keying on the config (not just time) means a live change to
    TURBOFIT_PEERS or TURBOFIT_PEER_DISCOVERY re-discovers immediately
    instead of waiting out the TTL.
    """
    peers_raw = os.environ.get("TURBOFIT_PEERS", "").strip()
    if peers_raw:
        return ("peers", tuple(p.strip() for p in peers_raw.split(",") if p.strip()))
    if os.environ.get("TURBOFIT_PEER_DISCOVERY", "1") != "0":
        return ("auto", ())
    return ("off", ())


def _peer_urls() -> list[str]:
    """Peer gateway URLs from the explicit list or tailnet discovery."""
    spec = _remote_peers_spec()
    peers: list[str] = []
    if spec[0] == "peers":
        peers = list(spec[1])
    elif spec[0] == "auto":
        try:
            from turbofit_runtime.tailnet import discover_turbofit_peers

            peers = [f"{found['host']}:{found['port']}" for found in discover_turbofit_peers()]
        except Exception:
            peers = []
    urls: list[str] = []
    for peer in peers:
        peer = str(peer).strip().rstrip("/")
        if not peer:
            continue
        urls.append(peer if peer.startswith(("http://", "https://")) else f"http://{peer}")
    return urls


def _remote_auto_target() -> str | None:
    """First peer that is healthy enough to answer a router-alias request.

    A node with no GPU is still a legitimate TurboFit provider: it delegates the
    whole ``auto`` decision to a peer that owns the hardware, instead of failing
    the request because it holds no model itself.
    """
    for peer in _peer_urls():
        try:
            with urlopen(peer + "/health", timeout=3.0) as handle:
                payload = json.loads(handle.read().decode())
            if isinstance(payload, dict) and payload.get("ok"):
                return peer
        except Exception:
            continue
    return None


def _discover_remote_models() -> list[dict]:
    """Discover TurboFit instances on the Tailscale network.

    Reads TURBOFIT_PEERS (comma-separated host:port or URL list) or
    auto-discovers online tailnet peers, and queries each peer's
    /v1/models endpoint. Peers that answer add their models to the
    catalog with a remote source tag.

    Results are cached per peer-configuration for REMOTE_CACHE_TTL_S with
    stale-while-revalidate: a failed refresh keeps the last known-good
    catalog, so a transient discovery hiccup can never drop a remote
    model from the catalog mid-session.
    """
    spec = _remote_peers_spec()
    now = time.time()
    with _remote_cache_lock:
        entry = _remote_cache.get(spec)
        if entry and now - entry["ts"] < REMOTE_CACHE_TTL_S:
            return list(entry["models"])

    # Single-flight: another thread is already refreshing. Serve this
    # spec's last known-good catalog (or empty) while it works.
    if not _remote_discovery_lock.acquire(blocking=False):
        with _remote_cache_lock:
            entry = _remote_cache.get(spec)
            return list(entry["models"]) if entry else []

    models: list[dict] = []
    try:
        peers: list[str] = []

        # Explicit peers always win (env override): when set, they fully
        # replace automatic discovery instead of merging with it.
        if spec[0] == "peers":
            peers = list(spec[1])
        elif spec[0] == "auto":
            # Automatic tailnet discovery — no configuration needed
            try:
                from turbofit_runtime.tailnet import discover_turbofit_peers
                for found in discover_turbofit_peers():
                    peers.append(found["host"] + f":{found['port']}")
            except Exception:
                pass

        for peer in peers:
            peer = peer.strip().rstrip("/")
            if not peer:
                continue
            if not peer.startswith(("http://", "https://")):
                peer = f"http://{peer}"
            try:
                with urlopen(peer + "/v1/models", timeout=10.0) as handle:
                    data = json.loads(handle.read().decode())
                # Peers advertise their own memory/capability bands in the
                # catalog envelope. Carry them onto every remote model so a
                # recommendation can weigh RAM/VRAM instead of treating every
                # peer as an unknown box.
                peer_node = data.get("node") if isinstance(data.get("node"), dict) else None
                for item in (data.get("data") or []):
                    # Never relay a peer's remote entries: re-prefixing
                    # them builds nested "host/host/host/..." model IDs
                    # that grow without bound, as every gateway relays
                    # what its peers relay. Each gateway only needs to
                    # advertise its own LOCAL models to the tailnet —
                    # that is what a peer's prefix makes a valid single-
                    # hop remote entry.
                    if item.get("source") == "remote":
                        continue
                    model_id = str(item.get("id") or "").strip()
                    if not model_id or model_id == "auto":
                        continue
                    host = urlsplit(peer).hostname or peer
                    remote_role = str((item.get("metadata") or {}).get("role") or "main").strip()
                    model_metadata = {
                        "role": remote_role,
                        "backing_model": model_id,
                        "residency": "remote",
                        "mode": "tailnet",
                        "observed_at": None,
                        "freshness": {"age_s": None, "max_age_s": 15.0, "stale": False},
                    }
                    if peer_node:
                        model_metadata["peer_node"] = peer_node
                        model_metadata["peer_bands"] = peer_node.get("bands")
                    models.append({
                        "id": f"{host}/{model_id}",
                        "object": "model",
                        "owned_by": "turbofit",
                        "description": f"Remote — {host}: {item.get('description', model_id)}",
                        "context_length": item.get("context_length") or 65536,
                        "source": "remote",
                        "base_url": peer,
                        "remote_model": model_id,
                        "metadata": model_metadata,
                    })
            except Exception:
                continue
    finally:
        _remote_discovery_lock.release()

    with _remote_cache_lock:
        if models:
            _remote_cache[spec] = {"models": models, "ts": now}
            return models
        # Refresh found nothing (all peers down, or none configured).
        # Serve the last known-good catalog if we have one — better than
        # dropping a live model. Cache the empty result too, so a down
        # peer is retried on the TTL cadence instead of every request.
        entry = _remote_cache.get(spec)
        if entry:
            return list(entry["models"])
        _remote_cache[spec] = {"models": [], "ts": now}
        return models


def provider_models():
    """OpenAI-compatible catalog: auto + local models + Tailscale remote models."""
    context_length = active_context_length(role="main")
    models: list[dict] = [
        {
            "id": "auto",
            "object": "model",
            "owned_by": "turbofit",
            "description": "Hardware-matched tested main + auxiliary configuration",
            "context_length": context_length,
            "source": "auto",
        },
    ]
    # Local models. Key on id only: main/aux routes backed by the same
    # model must not double-advertise it (the role is internal routing
    # state, not a distinct model).
    seen = {"auto"}
    for model in _discover_local_models():
        if model["id"] not in seen:
            models.append(model)
            seen.add(model["id"])
    # Remote (Tailscale) models
    for model in _discover_remote_models():
        if model["id"] not in seen:
            models.append(model)
            seen.add(model["id"])
    metadata = provider_model_metadata()
    for index, model in enumerate(models):
        # Remote entries describe another machine's residency. Overwriting them
        # with the local role metadata relabelled a tailnet model as local
        # (mode/residency/freshness) and dropped the peer's advertised bands.
        if model.get("source") == "remote":
            continue
        role = "auto" if index == 0 else model.get("metadata", {}).get("role")
        if role in metadata:
            model["metadata"] = metadata[role]
    return models


def provider_model_metadata():
    """Read published identity and bounded owner observations without admission."""
    from turbofit_runtime.native_lifecycle import (
        LifecycleUnavailable, lifecycle_request, load_endpoint,
    )

    routes = {}
    try:
        with open(RUNTIME_STATE, encoding="utf-8-sig") as handle:
            state = json.load(handle)
        if isinstance(state, dict) and state.get("active") and isinstance(state.get("routes"), dict):
            routes = state["routes"]
    except (OSError, ValueError):
        pass

    status = {}
    if os.getenv("TURBOFIT_LIFECYCLE_REQUIRED", "0").lower() in {"1", "true", "yes"}:
        try:
            endpoint = load_endpoint(os.environ.get(
                "TURBOFIT_NATIVE_STATE", Path.home() / ".local/state/turbofit/native"))
            observed = lifecycle_request(endpoint, {"action": "status"}, timeout=0.5)
            if isinstance(observed, dict) and observed.get("orphaned") is False:
                status = observed.get("roles")
                if not isinstance(status, dict):
                    status = {}
        except (LifecycleUnavailable, OSError, ValueError, TypeError):
            pass

    def finite(value):
        import math
        try:
            return type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            return False

    result = {}
    for role in ("auto", "main", "aux"):
        effective_role = "main" if role == "auto" else role
        route = routes.get(effective_role)
        mode = route.get("kind") if isinstance(route, dict) else None
        if role == "aux" and mode == "shared-main":
            effective_role = "main"
            route = routes.get("main")
        backing = None
        residency = "unknown"
        residency_message = None
        freshness = {"age_s": None, "max_age_s": 15.0, "stale": True}
        observed_at = None
        if isinstance(route, dict) and route.get("kind") == "local":
            alias = route.get("alias")
            if isinstance(alias, str) and alias:
                backing = alias
                observation = status.get(effective_role)
                if isinstance(observation, dict):
                    fresh = observation.get("freshness")
                    bound = (observation.get("backing_model") == alias
                             and type(route.get("context_length")) is int
                             and type(observation.get("context_length")) is int
                             and observation.get("context_length") == route["context_length"])
                    if bound and isinstance(fresh, dict):
                        age, maximum = fresh.get("age_s"), fresh.get("max_age_s")
                        stamp = observation.get("observed_at")
                        valid = (finite(age) and age >= 0 and finite(maximum)
                                 and 0 < maximum <= 15 and finite(stamp))
                        if valid:
                            freshness = {"age_s": age, "max_age_s": maximum,
                                         "stale": fresh.get("stale") is not False or age > maximum}
                            observed_at = stamp
                            if not freshness["stale"] and observation.get("residency") in {
                                "ready", "loading", "idle", "error", "unknown",
                                "insufficient-vram",
                            }:
                                residency = observation["residency"]
                                message = observation.get("residency_message")
                                if isinstance(message, str) and message:
                                    # A named refusal (card admission) is more
                                    # useful to an operator than the bare state.
                                    residency_message = message
        result[role] = {"role": role, "backing_model": backing, "residency": residency,
                        "mode": mode, "observed_at": observed_at, "freshness": freshness}
        if residency_message:
            result[role]["residency_message"] = residency_message
    return result


def _positive_context(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _live_n_ctx(route):
    """Read the running llama-server n_ctx. Main and aux must share this window."""
    base_url = str((route or {}).get("base_url") or "").rstrip("/")
    if not base_url:
        try:
            port = int((route or {}).get("port") or 0)
        except (TypeError, ValueError):
            return None
        if not 0 < port <= 65535 or port == SELF_PORT:
            return None
        base_url = f"http://127.0.0.1:{port}"
    try:
        with urlopen(base_url + "/props", timeout=1.5) as handle:
            data = json.loads(handle.read().decode())
        return _positive_context(
            (data.get("default_generation_settings") or {}).get("n_ctx")
        )
    except Exception:
        return None


def active_context_length(default=65536, *, role="main"):
    """Return the served limit for a role; auto and shared-main use main."""
    if role not in {"main", "aux"}:
        raise ValueError("invalid context role")
    try:
        with open(RUNTIME_STATE, encoding="utf-8-sig") as f:
            state = json.load(f)
        routes = state.get("routes") or {}
        selected_role = role
        if role == "aux" and (routes.get("aux") or {}).get("kind") == "shared-main":
            selected_role = "main"
        value = _positive_context((routes.get(selected_role) or {}).get("context_length"))
        if value:
            return value
        shared = _positive_context(state.get("context_length"))
        if shared:
            return shared
        profile = runtime_profiles().get(state.get("active")) or {}
        key = "auxiliary_context" if selected_role == "aux" else "main_context"
        value = _positive_context(profile.get(key) or profile.get("context"))
        if value:
            return value
    except (OSError, TypeError, ValueError, AttributeError):
        pass
    resolver = resolve_main if role == "main" else resolve_aux
    try:
        return _live_n_ctx(resolver()) or default
    except Exception:
        return default


def parse_provider_model(model):
    """Parse universal IDs. Role suffixes are internal routes, not providers."""
    value = str(model or "auto").strip() or "auto"
    for suffix, role in ((":aux", "aux"), (":main", "main")):
        if value.endswith(suffix):
            return value[:-len(suffix)] or "auto", role
    return value, "main"


ROUTER_ALIASES = frozenset({"", "auto", "active"})


def api_fallback_permitted(model, backend=None):
    """Whether a failed local backend may be answered by a hosted API instead.

    A caller that names a specific model has asked for that model. Substituting a
    hosted one and returning 200 is a lie the client cannot detect from the body, so
    substitution is allowed only for the router aliases (``auto`` / ``active`` /
    ``active:main`` / ``active:aux``), where the contract is "whatever is best here".
    """
    if not ALLOW_API:
        return False
    if isinstance(backend, dict) and backend.get("is_api"):
        return False
    requested, _role = parse_provider_model(model)
    return str(requested).strip() in ROUTER_ALIASES


def active_profile():
    try:
        with open(RUNTIME_STATE, encoding="utf-8-sig") as f:
            return (json.load(f).get("active") or "").strip() or None
    except FileNotFoundError:
        log.error(
            "Runtime state %s is missing; set TURBOFIT_RUNTIME_STATE to the "
            "controller's runtime-state.json for deployments outside $HOME.",
            RUNTIME_STATE,
        )
        return None
    except Exception:
        return None


def recommend_profile():
    """Scan hardware and return the best evidence-backed tested configuration."""
    try:
        result = subprocess.run(
            [RECOMMENDER, "--fit-only", "--limit", "1", "--json"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        # 3 means "evaluated, nothing fits here" - a normal answer on a node with no
        # accelerator, not a crash worth an error line.
        if result.returncode not in (0, 3):
            raise RuntimeError(
                (result.stderr or result.stdout or "").strip()
                or f"recommender exited {result.returncode}"
            )
        rows = json.loads(result.stdout or "[]")
        profile = rows[0].get("profile") if rows else None
        return profile if profile in runtime_profiles() else None
    except Exception as exc:
        log.error("Hardware recommendation failed: %s", exc)
        return None


def activate_profile(profile, *, wait_s=None):
    """Activate one tested main+aux pair by its universal catalog ID.

    A cold profile can take minutes to load. The request path waits at most
    ``wait_s`` seconds and then reports "loading, retry" while activation keeps
    running detached — a client should never sit blocked for the whole load.
    """
    limit = ACTIVATION_WAIT_S if wait_s is None else wait_s
    try:
        proc = subprocess.Popen(
            [RUNTIME_CLI, "use", profile],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    except Exception as exc:
        log.error("Profile activation could not start for %s: %s", profile, exc)
        return False
    deadline = time.time() + max(0.0, limit)
    while time.time() < deadline:
        if proc.poll() is not None:
            _loading_profiles.discard(profile)
            _cache.update({"main": None, "aux": None, "ts": 0})
            if proc.returncode == 0:
                return True
            output = (proc.stdout.read() if proc.stdout else "") or ""
            log.error("Profile activation failed for %s (rc=%s): %s",
                      profile, proc.returncode, output.strip()[:400])
            return False
        time.sleep(0.5)
    # Still loading: leave it running so the next request finds it warm.
    _loading_profiles.add(profile)
    log.info("Profile %s is loading; answered early instead of blocking", profile)
    _cache.update({"main": None, "aux": None, "ts": 0})
    return False


def resolve_requested_profile(model):
    """Resolve/activate a requested provider model and return the active profile.

    ``auto`` reuses an already-active pair so idle/warm requests never rerun a
    free-VRAM fit scan against Turbofit's own loaded models. It invokes the
    hardware recommender only when no runtime is active. ``active:main`` and
    ``active:aux`` likewise follow the selected pair, so auxiliary calls cannot
    undo a manual choice.
    """
    requested, role = parse_provider_model(model)
    if requested == "active":
        target = active_profile() or recommend_profile()
        if not target:
            return None
        with _activation_lock:
            if active_profile() != target and not activate_profile(target):
                return None
        return target

    if requested == "auto":
        target = active_profile()
        if target:
            return target
        if role == "aux":
            return None

    profiles = runtime_profiles()
    if requested == "auto":
        target = recommend_profile()
    elif requested in profiles:
        target = requested
    else:
        return None
    if not target:
        return None

    with _activation_lock:
        if active_profile() != target and not activate_profile(target):
            return None
    return target


# ─── Health probes ────────────────────────────────────────────────────────────

def port_is_open(port, timeout=PORT_PROBE_TIMEOUT_S):
    """Cheap TCP connect check — port is bound, even if the model isn't loaded yet."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except (OSError, socket.timeout):
        return False


def check_port(port):
    """Full HTTP health check — model is actually serving completions."""
    try:
        r = subprocess.run(
            ["curl", "-s", "--max-time", "3", f"http://127.0.0.1:{port}/health"],
            capture_output=True, text=True, timeout=5
        )
        if r.returncode == 0:
            health = r.stdout.strip()
            if health == "ok":
                return True
            try:
                if json.loads(health).get("status") in {"ok", "ready", "healthy", "loaded"}:
                    return True
            except (json.JSONDecodeError, AttributeError):
                pass
        # Some OpenAI servers expose only /v1/models.
        r2 = subprocess.run(
            ["curl", "-s", "--max-time", "3", f"http://127.0.0.1:{port}/v1/models"],
            capture_output=True, text=True, timeout=5
        )
        if r2.returncode == 0 and '"data"' in r2.stdout:
            return True
        return False
    except Exception:
        return False


def served_model_ids(port):
    """Exact model IDs advertised by a local OpenAI-compatible backend."""
    try:
        with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as response:
            payload = json.load(response)
    except Exception:
        return set()
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return set()
    return {
        str(item.get("id"))
        for item in payload["data"]
        if isinstance(item, dict) and item.get("id")
    }


def runtime_override(role, *, include_down=False):
    """Resolve an explicitly activated evidence-backed runtime before catalog roles.

    This lets a model serve as main in one profile and auxiliary in another
    without mutating the global catalog between swaps. With ``include_down`` a
    declared-but-unreachable component is returned with ``state == "down"``
    instead of ``None``, so callers can tell "nothing declared" apart from
    "declared and missing".
    """
    try:
        with open(RUNTIME_STATE, encoding="utf-8-sig") as f:
            state = json.load(f)
    except Exception:
        return None
    if not state.get("active"):
        return None
    routes = state.get("routes")
    if isinstance(routes, dict):
        return _runtime_policy_route(state, role)
    expected = state.get("expected") or {}
    components = state.get("components") or []
    if role == "main":
        component = next((item for item in components if item.get("role") == "main"), None)
        alias = expected.get("main_alias")
        mode = None
    else:
        component = next((item for item in components if item.get("role") == "aux"), None)
        alias = expected.get("aux_alias")
        mode = expected.get("aux_mode")
        if component is None and mode == "shared-main":
            component = next((item for item in components if item.get("role") == "main"), None)
    if not component or not alias:
        return None
    port = int(component.get("port") or 0)
    state_name = backend_state(port, alias)
    if state_name == "down" and not include_down:
        return None
    result = {
        "alias": alias,
        "base_url": f"http://127.0.0.1:{port}",
        "port": port,
        "state": state_name,
        "runtime_profile": state.get("active"),
    }
    if role == "aux":
        result["mode"] = mode or "dedicated"
        if result["mode"] == "shared-main":
            result["shared_main_alias"] = expected.get("main_alias")
    return result


def _runtime_policy_route(state, role):
    """Resolve one atomically published reconciler route without stale caching."""
    routes = state.get("routes") or {}
    route = routes.get(role)
    if not isinstance(route, dict):
        return None
    kind = route.get("kind")
    if role == "aux" and kind == "shared-main":
        main = _runtime_policy_route(state, "main")
        if not main:
            return None
        return {
            **main,
            # Shared auxiliary work uses the same concrete native runtime.
            "alias": main.get("alias", "main"),
            "mode": "shared-main",
            "shared_main_alias": main.get("alias"),
        }
    if kind == "api-policy":
        if not ALLOW_API or route.get("policy") != "api:auto":
            return None
        chain = _api_fallback_chain()
        if not chain:
            return None
        fallback = chain[0]
        result = {
            **fallback,
            "state": "ready",
            "runtime_profile": state.get("active"),
            "runtime_rung": state.get("rung_id"),
        }
        if route.get("context_length"):
            result["context_length"] = route["context_length"]
        if isinstance(route.get("request_policy"), dict):
            result["request_policy"] = dict(route["request_policy"])
        if isinstance(route.get("reasoning_policy"), dict):
            result["reasoning_policy"] = dict(route["reasoning_policy"])
        if role == "aux":
            result["mode"] = "api"
        return result
    alias = str(route.get("alias") or "").strip()
    if not alias:
        return None
    if kind == "local":
        try:
            port = int(route.get("port") or 0)
        except (TypeError, ValueError):
            return None
        model_id = str(route.get("model_id") or alias).strip()
        state_name = backend_state(port, model_id)
        if state_name == "down":
            return None
        result = {
            "alias": alias,
            "base_url": f"http://127.0.0.1:{port}",
            "port": port,
            "state": state_name,
            "runtime_profile": state.get("active"),
            "runtime_rung": state.get("rung_id"),
        }
        model_id = str(route.get("model_id") or "").strip()
        if model_id:
            result["model_id"] = model_id
        if route.get("context_length"):
            result["context_length"] = route["context_length"]
        if isinstance(route.get("request_policy"), dict):
            result["request_policy"] = dict(route["request_policy"])
        if isinstance(route.get("reasoning_policy"), dict):
            result["reasoning_policy"] = dict(route["reasoning_policy"])
        if role == "aux":
            result["mode"] = str(route.get("mode") or "dedicated")
        return result
    if kind == "api":
        if not ALLOW_API:
            return None
        base_url = str(route.get("base_url") or "").rstrip("/")
        model_id = str(route.get("model_id") or "").strip()
        if not base_url.startswith(("https://", "http://")) or not model_id:
            return None
        result = {
            "alias": alias,
            "base_url": base_url.removesuffix("/v1").rstrip("/"),
            "port": 0,
            "state": "ready",
            "is_api": True,
            "model_id": model_id,
            "provider": str(route.get("provider") or ""),
            "runtime_profile": state.get("active"),
            "runtime_rung": state.get("rung_id"),
        }
        if role == "aux":
            result["mode"] = "api"
        return result
    return None


def backend_state(port, expected_model_id=None):
    """Returns one of: 'ready', 'loading', 'down'.

    The port-SELF_PORT guard prevents a model registered on the gateway's own
    port from being picked (which would create a recursive proxy loop).
    Native route publication happens only after its exact process verifies.
    """
    if not port or port == SELF_PORT:
        return "down"
    if not port_is_open(port):
        return "down"
    if check_port(port):
        ids = served_model_ids(port)
        if expected_model_id and expected_model_id not in ids:
            if ids:
                return "down"
            return "loading"
        return "ready"
    return "loading"


# ─── Backend resolvers ────────────────────────────────────────────────────────

def _get_api_key(provider):
    """Resolve refresh-aware Hermes credentials, then legacy static tokens."""
    if not provider:
        return None
    prov_key = provider.replace("custom:", "") if provider.startswith("custom:") else provider
    if prov_key == "nous":
        try:
            from hermes_cli.auth import resolve_nous_runtime_credentials

            credentials = resolve_nous_runtime_credentials(timeout_seconds=15)
            api_key = str(credentials.get("api_key") or "").strip()
            if api_key:
                return api_key
        except Exception as exc:
            log.warning("Nous runtime credential resolution failed: %s", exc)
    auth_file = os.path.join(HERMES_HOME, "auth.json")
    try:
        with open(auth_file) as f:
            auth = json.load(f)
        return auth.get("providers", {}).get(prov_key, {}).get("access_token")
    except Exception:
        return None


def _find_api_fallback_in_profiles():
    """Resolve the explicit Turbofit fallback, then search Hermes profiles.

    OAuth/browser-session endpoints are not valid unattended fallbacks. The
    explicit ``preferences.yaml`` route wins so a profile's current interactive
    provider cannot accidentally become the runtime safety net.
    """
    prefs = load_yaml(PREFS)
    configured = prefs.get("api_fallback", {}) or {}
    url = str(configured.get("base_url") or "").strip()
    default = str(configured.get("main") or "").strip()
    provider = str(configured.get("provider") or "").strip()
    if url and default and "127.0.0.1" not in url and "localhost" not in url:
        return {
            "alias": "api-fallback",
            "base_url": url.rstrip("/").removesuffix("/v1").rstrip("/"),
            "port": 0,
            "is_api": True,
            "model_id": default,
            "provider": provider,
            "source": os.path.relpath(PREFS, HOME),
        }

    candidates = [
        f"{HERMES_HOME}/config.yaml",
        f"{HERMES_HOME}/profiles/senter/config.yaml",
    ]
    # Append other profiles sorted by name for determinism
    profiles_dir = os.path.join(HERMES_HOME, "profiles")
    if os.path.isdir(profiles_dir):
        for name in sorted(os.listdir(profiles_dir)):
            cfg = os.path.join(profiles_dir, name, "config.yaml")
            if cfg not in candidates and os.path.isfile(cfg):
                candidates.append(cfg)

    for cfg in candidates:
        try:
            data = load_yaml(cfg)
            model = data.get("model", {}) or {}
            url = (model.get("base_url") or "").strip()
            default = (model.get("default") or "").strip()
            provider = (model.get("provider") or "").strip()
            if not url or not default:
                continue
            # Skip localhost — we want the API fallback
            if "127.0.0.1" in url or "localhost" in url:
                continue
            if provider in {"openai-codex", "custom:openai-codex"} or "chatgpt.com" in url:
                continue
            return {
                "alias": "api-fallback",
                "base_url": url.rstrip("/").removesuffix("/v1").rstrip("/"),
                "port": 0,
                "is_api": True,
                "model_id": default,
                "provider": provider,
                "source": os.path.relpath(cfg, HOME),
            }
        except Exception:
            continue
    return None


def _load_fallback_manifest():
    """Load the Turbofit fallback manifest generated by turbofit-model-scan."""
    try:
        import yaml

        with open(FALLBACK_PATH) as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


# Minimal static map for providers that Hermes registers as plugins but does
# not expose through config.yaml's providers block.
_KNOWN_PROVIDER_BASE_URLS = {
    "nous": "https://inference-api.nousresearch.com",
    "copilot": "https://api.githubcopilot.com",
    "xai": "https://api.x.ai/v1",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "openrouter": "https://openrouter.ai/api/v1",
    "google": "https://generativelanguage.googleapis.com/v1beta",
    "groq": "https://api.groq.com/openai/v1",
}


def _provider_base_url(provider: str) -> str | None:
    """Resolve a provider name to its base_url."""
    if not provider:
        return None
    # 1. Static map
    static = _KNOWN_PROVIDER_BASE_URLS.get(provider.lower())
    if static:
        return static
    # 2. Hermes config.yaml providers block
    candidates = [
        f"{HERMES_HOME}/config.yaml",
        f"{HERMES_HOME}/profiles/senter/config.yaml",
    ]
    profiles_dir = os.path.join(HERMES_HOME, "profiles")
    if os.path.isdir(profiles_dir):
        for name in sorted(os.listdir(profiles_dir)):
            cfg = os.path.join(profiles_dir, name, "config.yaml")
            if cfg not in candidates and os.path.isfile(cfg):
                candidates.append(cfg)
    for cfg in candidates:
        try:
            data = load_yaml(cfg)
            providers = data.get("providers", {}) or {}
            if provider in providers:
                url = (providers[provider].get("api") or "").strip()
                if url:
                    return url.rstrip("/").removesuffix("/v1").rstrip("/")
        except Exception:
            continue
    return None


def _discover_free_api_fallbacks():
    """Return API fallback dicts from the scanned free-model manifest."""
    manifest = _load_fallback_manifest()
    models = manifest.get("models", {}) or {}
    provider_map = {}
    for model_id, meta in models.items():
        if not isinstance(model_id, str) or not isinstance(meta, dict):
            continue
        provider = str(meta.get("provider") or "").strip()
        if not provider:
            continue
        provider_map.setdefault(provider, []).append(model_id)

    fallbacks = []
    for provider, model_ids in provider_map.items():
        base_url = _provider_base_url(provider)
        if not base_url:
            continue
        # Pick the shortest model id as the representative for this provider
        representative = sorted(model_ids, key=len)[0]
        fallbacks.append(
            {
                "alias": f"free:{representative}",
                "base_url": base_url,
                "port": 0,
                "is_api": True,
                "model_id": representative,
                "provider": provider,
                "source": f"fallback-manifest:{provider}",
            }
        )
    return fallbacks


def _api_fallback_chain(exclude=None):
    """Return the ordered API fallback chain: explicit first, then discovered free."""
    chain = []
    seen = set()
    explicit = _find_api_fallback_in_profiles()
    if explicit:
        key = (explicit.get("base_url"), explicit.get("model_id"))
        if key != (None, None):
            chain.append(explicit)
            seen.add(key)
    for fb in _discover_free_api_fallbacks():
        key = (fb.get("base_url"), fb.get("model_id"))
        if key not in seen:
            chain.append(fb)
            seen.add(key)
    if exclude:
        chain = [fb for fb in chain if fb.get("source") != exclude]
    return chain


def _local_ladder():
    """Build the ordered local-main ladder from preferences + catalog."""
    prefs = load_yaml(PREFS)
    catalog = load_yaml(CATALOG)
    models = catalog.get("models", {}) or {}

    local_cfg = prefs.get("api_fallback", {}).get("local", {}) or {}
    preferred = local_cfg.get("main", "") or ""

    # Prefer the configured main first, then fall through by catalog order
    ladder = [preferred] if preferred else []
    for alias in models:
        if alias != preferred:
            # Only include role=main (or role=either) catalog entries
            role = (models[alias].get("role") or "either").lower()
            if role in ("main", "either"):
                ladder.append(alias)

    # De-dupe while preserving order
    seen, ordered = set(), []
    for a in ladder:
        if a not in seen and a in models:
            seen.add(a)
            ordered.append(a)
    return ordered, models


def resolve_main():
    """Resolve the best available MAIN backend.

    Returns: dict with alias, base_url, port, [is_api, model_id, provider]
             OR None if nothing is reachable.
    """
    if campaign_lease_active():
        # Campaign models are measurement subjects, not production capacity.
        # Never inspect or route to their ports: doing so contaminates evidence
        # and makes Hermes unavailable whenever the benchmark lease owns GPUs.
        if ALLOW_API:
            api = _api_fallback_chain()
            if api and _get_api_key(api[0].get("provider")):
                result = {**api[0], "state": "ready", "campaign_lease": True}
                _cache["main"] = result
                _cache["ts"] = time.time()
                return result
        _cache["main"] = None
        _cache["ts"] = time.time()
        return None

    override = runtime_override("main")
    if override:
        return override
    now = time.time()
    if _cache["main"] and now - _cache["ts"] < CACHE_TTL:
        return _cache["main"]

    ladder, models = _local_ladder()

    # 1. First local that is READY wins
    for alias in ladder:
        m = models.get(alias, {}) or {}
        port = m.get("port", 0)
        state = backend_state(port, alias)
        if state == "ready":
            result = {
                "alias": alias,
                "base_url": f"http://127.0.0.1:{port}",
                "port": port,
                "state": "ready",
            }
            _cache["main"] = result
            _cache["ts"] = now
            return result

    # 2. Any local LOADING? Caller will stall on this — surface it
    for alias in ladder:
        m = models.get(alias, {}) or {}
        port = m.get("port", 0)
        if backend_state(port, alias) == "loading":
            result = {
                "alias": alias,
                "base_url": f"http://127.0.0.1:{port}",
                "port": port,
                "state": "loading",
            }
            _cache["main"] = result
            _cache["ts"] = now
            return result

    # 3. API routing is explicit opt-in; the shipped provider is local-only.
    if ALLOW_API:
        api = _api_fallback_chain()
        if api:
            result = {**api[0], "state": "ready"}
            _cache["main"] = result
            _cache["ts"] = now
            return result

    # 4. No local backend is available — caller returns a clear 503.
    _cache["main"] = None
    _cache["ts"] = now
    return None


def resolve_aux():
    """Resolve the best available AUX backend (read-only resolution; aux failures
    don't stall the request — they degrade silently so the main path keeps working)."""
    if campaign_lease_active():
        main = resolve_main()
        if main and main.get("state") == "ready":
            result = {
                **main,
                "alias": f"auto:{main.get('alias', 'main')}",
                "mode": "shared-main",
                "shared_main_alias": main.get("alias"),
            }
            _cache["aux"] = result
            _cache["ts"] = time.time()
            return result
        return None

    override = runtime_override("aux")
    if override:
        return override
    declared = runtime_override("aux", include_down=True)
    if declared is not None and declared.get("mode") == "dedicated":
        # The active runtime *declares* a dedicated auxiliary (a campaign recipe
        # with a real aux model).  Reusing main here would fabricate an
        # `auto:<main>` route, which is a different benchmark: report the
        # declared auxiliary as down and let the caller name the dead engine.
        declared["declared"] = True
        declared["error"] = (
            f"declared auxiliary {declared.get('alias')!r} is not answering on "
            f"port {declared.get('port')}"
        )
        _cache["aux"] = declared
        _cache["ts"] = time.time()
        return declared
    now = time.time()
    if _cache["aux"] and now - _cache["ts"] < CACHE_TTL:
        return _cache["aux"]

    catalog = load_yaml(CATALOG)
    models = catalog.get("models", {}) or {}

    for alias, model in models.items():
        if (model.get("role") or "either").lower() != "aux":
            continue
        port = model.get("port", 0)
        if backend_state(port, alias) == "ready":
            result = {
                "alias": alias,
                "base_url": f"http://127.0.0.1:{port}",
                "port": port,
                "state": "ready",
                "mode": "dedicated",
            }
            _cache["aux"] = result
            _cache["ts"] = now
            return result

    # `auto` is a real auxiliary policy, not "no route": when no dedicated
    # auxiliary is healthy, reuse the selected main backend. This keeps tool,
    # vision, and background calls working without an external API key while
    # preserving a clear status marker so benchmarks can distinguish shared
    # fallback from a dedicated drafter/auxiliary server.
    main = resolve_main()
    if main and main.get("state") == "ready":
        result = {
            **main,
            "alias": f"auto:{main.get('alias', 'main')}",
            "mode": "shared-main",
            "shared_main_alias": main.get("alias"),
        }
        _cache["aux"] = result
        _cache["ts"] = now
        return result

    _cache["aux"] = None
    _cache["ts"] = now
    return None


# ─── Stall-while-loading ─────────────────────────────────────────────────────

def stall_until_ready(port, deadline_ts, expected_model_id=None):
    """Block (with periodic progress logs) until the exact local model is ready
    OR the deadline elapses. Returns the final state."""
    waited = 0.0
    poll = STALL_POLL_S
    last_log = 0.0
    while time.time() < deadline_ts:
        state = backend_state(port, expected_model_id)
        if state == "ready":
            if waited > 1.0:
                log.info(f"Local backend :{port} ready after {waited:.1f}s stall")
            return state
        if state == "down":
            # Was loading, now down — likely crashed mid-load
            log.warning(f"Local backend :{port} went DOWN while we were waiting")
            return state
        if time.time() - last_log >= 5.0:
            log.info(f"Stalling — :{port} still loading ({waited:.0f}s / {STALL_TIMEOUT_S:.0f}s)")
            last_log = time.time()
        time.sleep(poll)
        waited += poll
        # Gentle backoff capped at 5s
        poll = min(poll * 1.1, 5.0)
    return backend_state(port, expected_model_id)  # final state at deadline


# ─── HTTP handler ─────────────────────────────────────────────────────────────

from turbofit_runtime.native_lifecycle import leased_request


class GatewayHandler(BaseHTTPRequestHandler):
    # The model the caller named, so an API substitution can be refused later.
    _requested_model = None

    server_version = "turbofit-gateway/2.0"

    def do_GET(self):
        self._proxy()
    def do_POST(self):
        self._proxy()
    def do_PUT(self):
        self._proxy()
    def do_DELETE(self):
        self._proxy()
    def do_OPTIONS(self):
        origin = self.headers.get("Origin", "")
        if not browser_origin_allowed(origin):
            self._send_empty(403)
            return
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _proxy(self):
        path = self.path

        if not client_address_allowed(self.client_address[0]):
            self._send_json(403, {
                "error": {
                    "message": (
                        "forbidden: this gateway serves loopback, private-network "
                        "and tailnet clients only"
                    )
                }
            })
            return

        if path == "/v1/models":
            self._send_provider_models()
        elif path == "/v1/props":
            self._send_provider_props()
        elif path.startswith("/v1/models/") and "/" not in path[len("/v1/models/"):]:
            self._send_provider_model(path[len("/v1/models/"):])
        elif path.startswith("/v1/"):
            self._handle_unified(path)
        elif path.startswith("/main/"):
            self._handle_main(path)
        elif path.startswith("/aux/"):
            self._handle_aux(path)
        elif path == "/status":
            self._send_status()
        elif path == "/health":
            self._send_health()
        else:
            self.send_error(404, f"Unknown path: {path}")

    def _send_provider_models(self):
        self._send_json(200, {
            "object": "list",
            "data": provider_models(),
            # Envelope-level advertisement: peers read this to learn what this
            # machine can hold, without a second request.
            "node": node_advertisement_payload(),
        })

    def _send_provider_model(self, model_id):
        model = next((item for item in provider_models() if item["id"] == model_id), None)
        if model is None:
            self._send_json(404, {"error": {"message": f"Unknown model: {model_id}"}})
            return
        self._send_json(200, model)

    def _send_provider_props(self):
        """Adapt llama.cpp's /props endpoint to the /v1/props probe Hermes uses."""
        backend = resolve_main()
        props = None
        if backend and not backend.get("is_api"):
            try:
                with urlopen(f"{backend['base_url']}/props", timeout=3) as response:
                    candidate = json.load(response)
                    if isinstance(candidate, dict):
                        props = candidate
            except Exception:
                props = None
        if props is None:
            props = {
                "model_alias": (backend or {}).get("alias", "auto"),
                "default_generation_settings": {"n_ctx": active_context_length()},
            }
        props["provider_model"] = "auto"
        props["context_length"] = int(
            (props.get("default_generation_settings") or {}).get("n_ctx")
            or (backend or {}).get("context_length")
            or active_context_length()
        )
        self._send_json(200, props)

    def _resolve_local_alias(self, model_id):
        """Resolve a model id that matches a local runtime-state alias.

        Returns (port, alias) when the alias is served by a local runtime,
        or None. This is what lets a gateway route the same model ids it
        advertises in /v1/models.
        """
        try:
            with open(RUNTIME_STATE, encoding="utf-8-sig") as handle:
                state = json.load(handle)
        except (OSError, ValueError):
            return None
        if not isinstance(state, dict):
            return None
        routes = state.get("routes") or {}
        if not isinstance(routes, dict):
            return None
        for role in ("main", "aux"):
            route = routes.get(role)
            if not isinstance(route, dict):
                continue
            alias = str(route.get("alias") or "").strip()
            if alias != model_id:
                continue
            port = route.get("port")
            if not isinstance(port, int) or port <= 0:
                continue
            return port, alias
        return None

    @staticmethod
    def _port_alive(port, timeout=0.3):
        """True when something is listening on 127.0.0.1:port right now.

        runtime-state.json outlives the process a route points at (a stopped
        profile, a reclaimed VRAM budget), so probe before proxying into it.
        """
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=timeout):
                return True
        except OSError:
            return False

    @staticmethod
    def _catalog_models():
        """alias -> entry map from the local model catalogue (external runtimes)."""
        try:
            import yaml
        except Exception:
            return {}
        try:
            with open(CATALOG, encoding="utf-8-sig") as handle:
                cfg = yaml.safe_load(handle) or {}
        except (OSError, ValueError):
            return {}
        models = cfg.get("models") if isinstance(cfg, dict) else None
        return models if isinstance(models, dict) else {}

    def _catalog_alias_port(self, model_id):
        """Port for a catalogue alias served by an external runtime (Strata, vLLM)."""
        entry = self._catalog_models().get(str(model_id).strip())
        if not isinstance(entry, dict):
            return None
        port = entry.get("port")
        return port if isinstance(port, int) and port > 0 else None

    def _proxy_local_port(self, port, path, body=None):
        """Proxy a request straight to a local runtime port."""
        upstream = f"http://127.0.0.1:{port}/v1/{path.lstrip('/')}"
        try:
            req = urllib.request.Request(
                upstream,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST" if body else "GET",
            )
            with urllib.request.urlopen(req, timeout=PROXY_BACKEND_TIMEOUT_S) as resp:
                self._send_json(resp.status, json.loads(resp.read().decode()))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:400]
            self._send_502(f"Local runtime error {exc.code}: {detail}")
        except Exception as exc:
            self._send_502(f"Local runtime error: {exc}")

    def _resolve_remote_model(self, model_id):
        """Resolve a remote Tailscale model to its peer base_url, model name, and role.

        Returns (base_url, remote_model, role) or None.
        """
        for model in provider_models():
            if model["id"] == model_id and model.get("source") == "remote":
                role = str((model.get("metadata") or {}).get("role") or "main").strip()
                return model["base_url"], model["remote_model"], role
        return None

    def _resolve_bare_remote_model(self, model_id):
        """Resolve a bare model name that this node does not serve but a peer does.

        A user who saw `cyber-tiel-coder-35b-a3b` on their laptop should be able to
        name it on their phone. The peer-prefixed form still wins when given; this
        only fills the gap when the node itself holds no such model.
        """
        wanted = str(model_id or "").strip()
        if not wanted or "/" in wanted:
            return None
        matches = [
            model
            for model in _discover_remote_models()
            if str(model.get("remote_model")) == wanted
        ]
        if not matches:
            return None
        chosen = matches[0]
        role = str((chosen.get("metadata") or {}).get("role") or "main").strip()
        return chosen["base_url"], chosen["remote_model"], role

    def _proxy_remote(self, base_url, remote_model, role, path, body=None):
        """Proxy a request to a remote TurboFit peer."""
        upstream = f"{base_url}/{role}/v1/{path.lstrip('/')}"
        # Rewrite the model field so the remote gateway routes correctly
        if body:
            try:
                payload = json.loads(body)
                payload["model"] = remote_model
                body = json.dumps(payload).encode()
            except Exception:
                pass
        try:
            req = urllib.request.Request(
                upstream,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST" if body else "GET",
            )
            with urllib.request.urlopen(req, timeout=PROXY_BACKEND_TIMEOUT_S) as resp:
                self._send_json(resp.status, json.loads(resp.read().decode()))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:400]
            self._send_json(exc.code, {"error": {"message": detail, "type": "remote_peer_error"}})
        except Exception as exc:
            self._send_502(f"Remote peer error: {exc}")

    def _handle_unified(self, path):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else None
        model = "auto"
        if body:
            try:
                model = json.loads(body).get("model") or "auto"
            except Exception:
                self.send_error(400, "Request body must be valid JSON")
                return
        self._requested_model = model

        # Remote Tailscale model — proxy to the peer
        remote = self._resolve_remote_model(model)
        if remote:
            base_url, remote_model, remote_role = remote
            self._proxy_remote(base_url, remote_model, remote_role, path[len("/v1/"):], body=body)
            return

        # Local runtime alias — proxy straight to the serving port
        local = self._resolve_local_alias(model)
        if local:
            port, _alias = local
            self._proxy_local_port(port, path[len("/v1/"):], body=body)
            return

        # No local model here: a router alias delegates to a peer that has one, so
        # `auto` keeps meaning "whatever is best on this tailnet" instead of 400.
        if str(model).strip() in {"auto", "active", "active:main"}:
            peer = _remote_auto_target()
            if peer:
                self._proxy_remote(peer, "auto", "main", path[len("/v1/"):], body=body)
                return

        bare_remote = self._resolve_bare_remote_model(model)
        if bare_remote:
            base_url, remote_model, remote_role = bare_remote
            self._proxy_remote(base_url, remote_model, remote_role, path[len("/v1/"):], body=body)
            return

        # Catalogue alias for a model an external runtime serves itself (Strata,
        # vLLM). Placed after runtime-state resolution so the reconciler's route
        # always wins, and only for an exact alias match: `auto` is never
        # rewritten here.
        catalog_port = self._catalog_alias_port(model)
        if catalog_port and self._port_alive(catalog_port):
            self._proxy_local_port(catalog_port, path[len("/v1/"):], body=body)
            return


        profile_id, role = parse_provider_model(model)
        selected = resolve_requested_profile(model)
        if not selected:
            if profile_id in _loading_profiles or "auto" in _loading_profiles:
                self._send_503(
                    f"Model {profile_id} is loading; retry shortly",
                    tried=profile_id,
                    retryable=True,
                )
                return
            self.send_error(400, f"Unknown or unavailable Turbofit model: {profile_id}")
            return
        suffix = path[len("/v1/"):]
        routed_path = f"/{role}/v1/{suffix}"
        if role == "aux":
            self._handle_aux(routed_path, body=body, required=True)
        else:
            self._handle_main(routed_path, body=body)

    @leased_request("main")
    def _handle_main(self, path, body=None):
        upstream_path = path[len("/main/"):] or "/"

        deadline = time.time() + STALL_TIMEOUT_S
        stalled = False

        backend = resolve_main()
        if not backend:
            self._send_503("No local backend available", tried=None)
            return

        # Stall-while-loading: if local is loading, wait up to STALL_TIMEOUT_S
        if backend.get("state") == "loading":
            port = backend.get("port", 0)
            log.info(f"Stall-while-loading: :{port} (timeout {STALL_TIMEOUT_S:.0f}s)")
            stalled = True
            new_state = stall_until_ready(
                port,
                deadline,
                backend.get("model_id") or backend.get("alias"),
            )
            if new_state == "ready":
                backend["state"] = "ready"
            else:
                # Still not ready / went down — invalidate cache, try to resolve again
                _cache["main"] = None
                _cache["ts"] = 0
                backend = resolve_main()
                if not backend:
                    self._send_503("Local model failed to load and no API fallback",
                                   tried=f"local :{port} ({new_state})")
                    return
                if backend.get("state") == "loading":
                    # Still loading after the stall timeout. API use remains opt-in, and an
                    # explicitly requested model is never substituted.
                    api_chain = (
                        _api_fallback_chain(exclude=backend.get("source"))
                        if api_fallback_permitted(self._requested_model, backend)
                        else []
                    )
                    for api in api_chain:
                        backend = {**api, "state": "ready"}
                        break
                    else:
                        self._send_503("Local model still loading and no API fallback",
                                       tried=f"local :{port}")
                        return

        tried = [backend.get("alias") or backend.get("source") or "?"]
        result = self._proxy_to(backend, upstream_path, body=body, role="main")
        status = result["status"]
        if result.get("response_sent"):
            return

        # API fallback is disabled by default; explicit opt-in preserves legacy behavior,
        # and never overrides a model the caller named.
        if status >= 400 and api_fallback_permitted(self._requested_model, backend):
            for api in _api_fallback_chain(exclude=backend.get("source")):
                if api.get("source") in tried:
                    continue
                tried.append(api.get("source"))
                log.warning(f"Local {backend.get('alias')} returned {status} — falling back to API ({api.get('source')})")
                result = self._proxy_to({**api, "state": "ready"}, upstream_path, body=body, role="main")
                status = result["status"]
                if result.get("response_sent"):
                    return

        if status >= 400:
            asked = (self._requested_model or "auto").strip()
            detail = (
                f"{asked} is local-only and cannot be substituted"
                if not api_fallback_permitted(asked, backend)
                else "All backends failed"
            )
            self._send_503(f"{detail} (last status {status})", tried=" → ".join(tried))

    @leased_request("aux")
    def _handle_aux(self, path, body=None, required=False):
        upstream_path = path[len("/aux/"):] or "/"
        backend = resolve_aux()
        if not backend:
            if required:
                self._send_503("Required auxiliary backend is unavailable", tried="active:aux")
                return
            # Aux failures are non-fatal — return 200 with a structured "no aux" marker
            # so the main path's request still completes
            self._send_empty(204, {"X-Turbofit-Aux": "unavailable"})
            return
        result = self._proxy_to(backend, upstream_path, body=body, role="aux")
        if result.get("response_sent"):
            return
        if result["status"] >= 400 and not backend.get("is_api") and ALLOW_API:
            for api in _api_fallback_chain(exclude=backend.get("source")):
                result = self._proxy_to({**api, "state": "ready"}, upstream_path, body=body, role="aux")
                if result.get("response_sent"):
                    return
        # If even the aux fallback failed, optional internal auxiliary work may
        # degrade silently. A universal-provider active:aux request is required
        # work and must return a retryable error instead of a false success.
        if required:
            self._send_503("Required auxiliary backend failed", tried=backend.get("alias"))
        else:
            self._send_empty(204, {"X-Turbofit-Aux": "unavailable"})

    def _proxy_to(self, backend, upstream_path, body=None, role=None):
        target = f"{backend['base_url']}/{upstream_path.lstrip('/')}"
        if body is None:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length) if content_length > 0 else None
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in ("host", "transfer-encoding", "content-length", "content-encoding",
                                        "authorization")}  # we re-inject auth below

        stream_requested = False
        # Universal provider IDs are profile IDs, not backend model filenames.
        # Rewrite every request to the selected backend's actual model ID.
        if body:
            try:
                payload = json.loads(body)
                stream_requested = payload.get("stream") is True
                # TF4: streaming requests without a caller preference ask the
                # backend for a final usage frame; explicit false survives.
                payload = apply_stream_usage_default(payload)
                force_thinking_off = False
                aux_controls_reasoning = False
                if role == "main":
                    force_thinking_off = (
                        not MAIN_ENABLE_THINKING and not caller_controls_reasoning(payload)
                    )
                    if force_thinking_off:
                        template_kwargs = dict(payload.get("chat_template_kwargs") or {})
                        template_kwargs.update(enable_thinking=False, thinking_mode="disabled")
                        payload["chat_template_kwargs"] = template_kwargs
                        payload["reasoning_format"] = "none"
                        payload["think"] = False
                elif role == "aux":
                    aux_controls_reasoning = caller_controls_reasoning(payload)
                    force_thinking_off = not AUX_ENABLE_THINKING and not aux_controls_reasoning
                    if force_thinking_off:
                        template_kwargs = dict(payload.get("chat_template_kwargs") or {})
                        template_kwargs.update(enable_thinking=False, thinking_mode="disabled")
                        payload["chat_template_kwargs"] = template_kwargs
                        payload["reasoning_format"] = "none"
                        payload["think"] = False

                # Effort metadata is not a template-level control. Strip it
                # whenever either route has disabled reasoning, including an
                # explicit aux request, while preserving caller template flags.
                payload = strip_reasoning_effort_if_disabled(
                    payload, force_disabled=force_thinking_off
                )
                if role == "main":
                    # TF3: backend-aware finite reasoning budget. Only the
                    # configured affected backend is normalised: explicit
                    # budgets win after clamping, disabled maps to 0, effort
                    # maps to a finite budget.
                    policy = reasoning_policy_for(backend)
                    if policy:
                        payload = normalise_reasoning_budget(payload, policy)
                if role == "aux" and AUX_MAX_TOKENS > 0:
                    requested = payload.get("max_tokens")
                    if isinstance(requested, bool) or not isinstance(requested, int) or requested <= 0:
                        payload["max_tokens"] = AUX_MAX_TOKENS
                    else:
                        payload["max_tokens"] = min(requested, AUX_MAX_TOKENS)
                    if "n_predict" in payload:
                        requested_predict = payload["n_predict"]
                        if isinstance(requested_predict, bool) or not isinstance(requested_predict, int) or requested_predict <= 0:
                            payload["n_predict"] = AUX_MAX_TOKENS
                        else:
                            payload["n_predict"] = min(requested_predict, AUX_MAX_TOKENS)
                    template_kwargs = payload.get("chat_template_kwargs")
                    if not isinstance(template_kwargs, dict):
                        template_kwargs = {}
                    else:
                        template_kwargs = dict(template_kwargs)
                    aux_thinking_disabled = reasoning_is_disabled(
                        payload, force_disabled=force_thinking_off
                    )
                    default_aux_thinking = (
                        not aux_thinking_disabled
                        if aux_controls_reasoning
                        else AUX_ENABLE_THINKING and not aux_thinking_disabled
                    )
                    template_kwargs.setdefault("enable_thinking", default_aux_thinking)
                    template_kwargs.setdefault(
                        "thinking_mode",
                        "enabled" if default_aux_thinking else "disabled",
                    )
                    payload["chat_template_kwargs"] = template_kwargs
                    payload.setdefault("reasoning_format", "none")
                payload["model"] = (
                    backend.get("model_id") or backend.get("alias")
                ) or payload.get("model")
                body = json.dumps(payload).encode()
            except (ValueError, TypeError, AttributeError, OverflowError) as exc:
                self._send_json(400, {"error": "invalid_request_or_policy", "message": str(exc)})
                return {"status": 400, "ms": 0, "response_sent": True}

        # API fallback also needs the real provider credential.
        if backend.get("is_api"):
            api_key = _get_api_key(backend.get("provider"))
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        request_key = self._request_key(target, body)
        if request_key and not self._claim_request(request_key):
            self._send_json(
                409,
                {
                    "error": "request_in_progress",
                    "message": "An identical request is already running",
                    "retryable": True,
                },
                {"Retry-After": "1", "X-Turbofit-Deduplicated": "true"},
            )
            return {"status": 409, "ms": 0, "response_sent": True, "deduplicated": True}

        timeout_s = self._backend_timeout(backend, body)
        parsed = urlsplit(target)
        connection_class = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        connection = connection_class(parsed.hostname, parsed.port, timeout=timeout_s)
        target_path = parsed.path or "/"
        if parsed.query:
            target_path += f"?{parsed.query}"
        disconnected = threading.Event()
        monitor_stop = threading.Event()
        monitor = threading.Thread(
            target=self._monitor_disconnect,
            args=(connection, disconnected, monitor_stop),
            daemon=True,
        )
        start = time.time()
        try:
            connection.request(self.command, target_path, body=body, headers=headers)
            monitor.start()
            response = connection.getresponse()
            try:
                content_type = response.headers.get("Content-Type", "")
                streaming = stream_requested or content_type.lower().startswith("text/event-stream")
                if response.status >= 400:
                    return {
                        "status": response.status,
                        "ms": int((time.time() - start) * 1000),
                        "error_body": response.read(),
                    }

                self.send_response(response.status)
                sent_headers = set()
                for key, value in response.headers.items():
                    normalized = key.lower()
                    if normalized in (
                        "transfer-encoding",
                        "connection",
                        "content-length",
                        "access-control-allow-origin",
                        "access-control-allow-credentials",
                    ):
                        # content-encoding is relayed: the body below is the upstream's
                        # bytes, and dropping the header hands the client gzip it cannot
                        # decode (observed against a hosted backend that compresses).
                        continue
                    if normalized in sent_headers:
                        continue
                    sent_headers.add(normalized)
                    self.send_header(key, value)
                self.send_header(
                    "X-Turbofit-Backend",
                    str(backend.get("alias") or backend.get("source") or "api"),
                )
                self.send_header(
                    "X-Turbofit-Latency-Ms",
                    str(int((time.time() - start) * 1000)),
                )
                self.send_header("X-Turbofit-Timeout-S", str(round(timeout_s, 3)))
                self._send_cors_headers()
                if streaming:
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()
                    try:
                        while True:
                            chunk = response.read1(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        log.info(f"Client disconnected from streaming proxy for {target}")
                        disconnected.set()
                        self._close_upstream(connection)
                        return {
                            "status": 499,
                            "ms": int((time.time() - start) * 1000),
                            "client_disconnected": True,
                            "response_sent": True,
                        }
                    return {
                        "status": response.status,
                        "ms": int((time.time() - start) * 1000),
                        "response_sent": True,
                    }

                response_body = response.read()
                self.send_header("Content-Length", str(len(response_body)))
                self.end_headers()
                self._write_body(response_body)
                return {
                    "status": response.status,
                    "ms": int((time.time() - start) * 1000),
                    "response_sent": True,
                }
            finally:
                try:
                    response.close()
                except Exception:
                    pass
        except (TimeoutError, socket.timeout, http.client.HTTPException, OSError) as exc:
            if disconnected.is_set():
                log.info(f"Cancelled upstream request after client disconnect: {target}")
                return {
                    "status": 499,
                    "ms": int((time.time() - start) * 1000),
                    "client_disconnected": True,
                    "response_sent": True,
                }
            log.error(f"Proxy error for {target}: {exc}")
            return {
                "status": 502,
                "ms": int((time.time() - start) * 1000),
                "error": str(exc),
            }
        except Exception as exc:
            if disconnected.is_set():
                log.info(f"Cancelled upstream request after client disconnect: {target}")
                return {
                    "status": 499,
                    "ms": int((time.time() - start) * 1000),
                    "client_disconnected": True,
                    "response_sent": True,
                }
            log.error(f"Unexpected error for {target}: {exc}")
            return {
                "status": 500,
                "ms": int((time.time() - start) * 1000),
                "error": str(exc),
            }
        finally:
            monitor_stop.set()
            self._close_upstream(connection)
            if request_key:
                with _inflight_lock:
                    _inflight_requests.pop(request_key, None)

    def _request_key(self, target, body):
        if self.command != "POST" or not target.endswith("/v1/chat/completions") or not body:
            return None
        return hashlib.sha256(target.encode() + b"\0" + body).hexdigest()

    def _claim_request(self, key):
        with _inflight_lock:
            if key in _inflight_requests:
                return False
            _inflight_requests[key] = time.time()
            return True

    def _backend_timeout(self, backend, body):
        policy = backend.get("request_policy")
        if not isinstance(policy, dict):
            return PROXY_BACKEND_TIMEOUT_S
        base = float(policy.get("initial_response_timeout_s") or PROXY_BACKEND_TIMEOUT_S)
        floor = float(policy.get("prefill_tokens_per_second_floor") or 0)
        maximum = float(policy.get("maximum_timeout_s") or max(base, PROXY_BACKEND_TIMEOUT_S))
        grace = float(policy.get("generation_grace_s") or 120)
        if floor <= 0 or not body:
            return min(base, maximum)
        try:
            payload = json.loads(body)
            prompt_chars = len(json.dumps(payload.get("messages") or [], ensure_ascii=False))
            prompt_chars += len(json.dumps(payload.get("tools") or [], ensure_ascii=False))
            chars_per_token = float(policy.get("estimated_chars_per_token") or 3.0)
            estimated_tokens = max(1, math.ceil(prompt_chars / chars_per_token))
            return min(maximum, max(base, grace + estimated_tokens / floor))
        except (TypeError, ValueError, json.JSONDecodeError):
            return min(base, maximum)

    def _monitor_disconnect(self, upstream, disconnected, stop):
        while not stop.wait(0.1):
            try:
                readable, _, _ = select.select([self.connection], [], [], 0)
                if not readable:
                    continue
                data = self.connection.recv(1, _peek_flags())
                if data:
                    continue
                disconnected.set()
                self._close_upstream(upstream)
                return
            except (BlockingIOError, InterruptedError):
                continue
            except OSError:
                disconnected.set()
                self._close_upstream(upstream)
                return

    @staticmethod
    def _close_upstream(connection):
        upstream_socket = getattr(connection, "sock", None)
        if upstream_socket is not None:
            try:
                upstream_socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        try:
            connection.close()
        except Exception:
            pass

    def _send_502(self, message):
        self._send_json(502, {"error": {"message": message, "type": "bad_gateway"}})

    def _send_503(self, reason, tried=None, retryable=False):
        payload = {
            "error": "no_backend",
            "message": reason,
            "tried": tried,
            "hint": "If this persists, run `scripts/turbofit-runtime status` and verify the configured API login.",
        }
        if retryable:
            payload["retryable"] = True
            log.info(f"503 (retryable): {reason} (tried={tried})")
        else:
            log.error(f"503: {reason} (tried={tried})")
        self._send_json(503, payload, {"Retry-After": "15" if retryable else "5"})

    def _send_status(self):
        main = resolve_main()
        aux = resolve_aux()
        response = {
            "main": main or {"alias": "none", "type": "down"},
            "aux": aux or {"alias": "none", "type": "down"},
            "stall_timeout_s": STALL_TIMEOUT_S,
            "backend_timeout_s": PROXY_BACKEND_TIMEOUT_S,
            "gateway": "turbofit-gateway/2.0",
        }
        self._send_json(200, response)

    @staticmethod
    def _declared_local_route(role: str) -> dict | None:
        """The local backend the controller published for this role, if any."""
        try:
            with open(RUNTIME_STATE, encoding="utf-8-sig") as handle:
                state = json.load(handle)
        except (OSError, ValueError):
            return None
        if not isinstance(state, dict):
            return None
        route = (state.get("routes") or {}).get(role)
        if isinstance(route, dict) and route.get("kind") == "local":
            return {**route, "rung_id": state.get("rung_id")}
        return None

    @staticmethod
    def _controller_released() -> bool:
        try:
            with open(CONTROLLER_STATUS, encoding="utf-8-sig") as handle:
                return bool(json.load(handle).get("released"))
        except (OSError, ValueError, AttributeError):
            return False

    def _send_health(self):
        main = resolve_main()
        aux = resolve_aux()
        remote = _remote_models_or_empty()
        ok = (main is not None) or (aux is not None) or bool(remote)
        declared = self._declared_local_route("main")
        is_api = bool((main or {}).get("is_api"))
        if main is None and remote:
            # A federation node holds no local model of its own; it is healthy when
            # at least one peer is serving one, and saying "down" there is wrong.
            main_state = "federated"
        elif is_api and declared:
            # The controller published a local rung but it is not serving: either it
            # yielded residency to external GPU pressure or it fell back. Saying
            # "ready" here hid a hosted answer behind a local promise (observed on
            # omarchy: main=ready while every token came from the Nous API).
            main_state = "yielded" if self._controller_released() else "api-fallback"
        else:
            main_state = (main or {}).get("state", "down")
        payload = {
            "ok": ok,
            "main": main_state,
            "aux": (aux or {}).get("state", "down"),
            "remote_models": len(remote),
            "backend": "api-fallback" if is_api else ("local" if main else "none"),
            "local": bool(main) and not is_api,
            "cloud_fallback": is_api,
            "node": node_advertisement_payload(),
        }
        try:
            from turbofit_runtime.tailnet import last_peer_scan

            scan = last_peer_scan()
            if scan:
                payload["federation"] = {
                    "peers_seen": scan.get("peers_seen", 0),
                    "gateways_up": len(scan.get("peers") or []),
                    "gateway_down": [p.get("host") for p in (scan.get("gateway_down") or [])],
                    "unreachable": [p.get("host") for p in (scan.get("unreachable") or [])],
                    "error": scan.get("error"),
                }
        except Exception:  # noqa: BLE001 - health must answer even if discovery is unavailable
            payload["federation"] = {"error": "discovery diagnostics unavailable"}
        try:
            from turbofit_runtime import hermes_bridge

            bridge = hermes_bridge.report()
            payload["hermes_runtime"] = {
                "summary": bridge["summary"],
                "adopted": bridge["adopted"],
            }
        except Exception:  # noqa: BLE001 - health must answer even if the bridge does not
            payload["hermes_runtime"] = {"summary": "unavailable"}
        if declared and is_api:
            payload["declared_rung"] = declared.get("rung_id")
            payload["note"] = (
                "the local rung yielded to external GPU pressure; this node is "
                "answering from a hosted API"
                if main_state == "yielded"
                else "the local rung is not serving; this node is answering from a hosted API"
            )
        self._send_json(200 if ok else 503, payload)

    def _send_json(self, status, payload, extra_headers=None):
        body = json.dumps(payload, indent=2).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            return self._write_body(body)
        except (BrokenPipeError, ConnectionResetError):
            return False

    def _send_empty(self, status, extra_headers=None):
        try:
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self._send_cors_headers()
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False

    def _send_cors_headers(self):
        origin = self.headers.get("Origin", "")
        if browser_origin_allowed(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def _write_body(self, body):
        try:
            self.wfile.write(body)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False

    def log_message(self, format, *args):
        try:
            log.info(f"{self.command} {self.path}")
        except Exception:
            pass


if __name__ == "__main__":
    port = int(os.environ.get("TURBOFIT_GATEWAY_PORT", "8091"))
    # Federation requires the port to be reachable from other machines. Bind
    # every interface by default: a loopback gateway works locally and is
    # invisible to every tailnet peer, so discovery silently drops the node.
    # Set TURBOFIT_GATEWAY_HOST=127.0.0.1 to opt back in to local-only.
    host = os.environ.get("TURBOFIT_GATEWAY_HOST", "0.0.0.0")
    server = ThreadingHTTPServer((host, port), GatewayHandler)
    log.info(f"turbofit-gateway/2.0 on {host}:{port} — graceful degradation active")
    if host in {"127.0.0.1", "localhost", "::1"}:
        log.warning(
            "bound to loopback: tailnet peers cannot discover or reach this "
            "gateway; set TURBOFIT_GATEWAY_HOST=0.0.0.0 to federate"
        )
    else:
        log.info(f"  federating: tailnet peers probe {port} on this node")
    log.info(f"  /main/ → stall-while-loading ({STALL_TIMEOUT_S:.0f}s) → API fallback")
    log.info(f"  /aux/  → ready-or-skip (no stall)")
    log.info(f"  /status → JSON, /health → 200/503")
    # Warm the remote-discovery cache in the background before serving,
    # so the first request doesn't eat a cold discovery run (and a
    # cold-discovery failure can't 400 a live model).
    threading.Thread(target=_discover_remote_models, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("shutdown")
        server.shutdown()

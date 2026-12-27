"""Stable, topology-aware hardware identity for runtime recommendations."""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import re
import subprocess
import tempfile
import threading
import time
from collections import Counter
from contextlib import suppress
from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path
from typing import Callable

NVIDIA_INVENTORY_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,uuid,name,memory.total,compute_cap,pci.bus_id",
    "--format=csv,noheader,nounits",
]
ROCM_INVENTORY_QUERY = [
    "rocm-smi",
    "--showproductname",
    "--showuniqueid",
    "--showmeminfo",
    "vram",
    "--showbus",
    "--json",
]
VULKAN_INVENTORY_QUERY = ["vulkaninfo"]
HARDWARE_CACHE_TTL_SECONDS = 60 * 60
_HARDWARE_CACHE_SCHEMA = 1
_HARDWARE_CACHE_LOCK = threading.RLock()


@dataclass(frozen=True)
class AcceleratorDevice:
    index: int
    uuid: str
    name: str
    vendor: str
    backend: str
    memory_total_mb: int
    compute_capability: str | None
    bus_id: str | None

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
            raise ValueError("accelerator index must be a non-negative integer")
        if (
            isinstance(self.memory_total_mb, bool)
            or not isinstance(self.memory_total_mb, int)
            or self.memory_total_mb <= 0
        ):
            raise ValueError("memory_total_mb must be a positive integer")
        for name in ("uuid", "name", "vendor", "backend"):
            if not getattr(self, name):
                raise ValueError(f"{name} must be non-empty")


@dataclass(frozen=True)
class HardwareFingerprint:
    os: str
    architecture: str
    system_ram_mb: int
    devices: tuple[AcceleratorDevice, ...] = ()

    def __post_init__(self) -> None:
        if not self.os or not self.architecture:
            raise ValueError("os and architecture must be non-empty")
        if (
            isinstance(self.system_ram_mb, bool)
            or not isinstance(self.system_ram_mb, int)
            or self.system_ram_mb <= 0
        ):
            raise ValueError("system_ram_mb must be a positive integer")
        ordered = tuple(sorted(self.devices, key=lambda item: (item.bus_id or "", item.index)))
        for field in ("index", "uuid"):
            values = [getattr(device, field) for device in ordered]
            if len(values) != len(set(values)):
                raise ValueError(f"duplicate accelerator {field}")
        bus_ids = [device.bus_id for device in ordered if device.bus_id is not None]
        if len(bus_ids) != len(set(bus_ids)):
            raise ValueError("duplicate accelerator bus_id")
        object.__setattr__(self, "devices", ordered)

    @property
    def total_vram_mb(self) -> int:
        return sum(device.memory_total_mb for device in self.devices)

    @property
    def host_reserve_mb(self) -> int:
        """RAM kept available for the OS and non-model processes."""
        return min(8192, max(1024, round(self.system_ram_mb * 0.05)))

    @property
    def host_usable_memory_mb(self) -> int:
        return max(0, self.system_ram_mb - self.host_reserve_mb)

    @property
    def unified_memory(self) -> bool:
        return any(
            device.vendor == "apple"
            or device.uuid == "apple-unified-memory"
            or "unified memory" in device.name.lower()
            or "gb10" in device.name.lower()
            or "dgx spark" in device.name.lower()
            for device in self.devices
        )

    @property
    def shared_memory_pool(self) -> bool:
        return not self.devices or self.unified_memory

    @property
    def memory_pool_kind(self) -> str:
        if not self.devices:
            # Apple Silicon has no discrete device to enumerate, but its RAM *is*
            # the GPU's memory: classify it as unified so the MoE ladder engages
            # instead of falling through to the CPU chain.
            if self.os == "darwin" and self.architecture.lower() in {"arm64", "aarch64"}:
                return "unified"
            return "cpu"
        return "unified" if self.unified_memory else "dedicated"

    @property
    def total_usable_memory_mb(self) -> int:
        """Memory usable by local inference without double-counting unified RAM."""
        return (
            self.host_usable_memory_mb
            if self.shared_memory_pool
            else self.host_usable_memory_mb + self.total_vram_mb
        )

    @property
    def vendors(self) -> tuple[str, ...]:
        return tuple(sorted({device.vendor for device in self.devices}))

    @property
    def backends(self) -> tuple[str, ...]:
        return tuple(sorted({device.backend for device in self.devices}))

    @property
    def topology_key(self) -> str:
        if not self.devices:
            return "no-accelerator"
        counts = Counter(device.memory_total_mb for device in self.devices)
        return "+".join(
            f"{counts[memory]}x{memory}mb" for memory in sorted(counts)
        )

    @property
    def recommendation_key(self) -> str:
        backends = "+".join(self.backends) or "none"
        capabilities = "+".join(
            sorted(
                {
                    device.compute_capability
                    for device in self.devices
                    if device.compute_capability
                }
            )
        ) or "unknown"
        return (
            f"{self.os}:{self.architecture}:{backends}:{self.topology_key}:"
            f"cap-{capabilities}:ram-{self.system_ram_mb}mb"
        )


def parse_nvidia_inventory_csv(raw: str) -> tuple[AcceleratorDevice, ...]:
    devices: list[AcceleratorDevice] = []
    for row_number, row in enumerate(csv.reader(StringIO(raw)), start=1):
        if not row or not any(item.strip() for item in row):
            continue
        if len(row) != 6:
            raise ValueError(
                f"expected six NVIDIA inventory columns on row {row_number}"
            )
        index, uuid, name, memory_total, compute_capability, bus_id = (
            item.strip() for item in row
        )
        try:
            parsed_index = int(index)
        except ValueError as exc:
            raise ValueError(f"invalid NVIDIA numeric field on row {row_number}") from exc
        # DGX Spark (GB10) and other unified-memory parts report memory.total
        # as "[N/A]" via nvidia-smi -- the GPU shares system RAM, so fall back
        # to that. Mirrors the existing [N/A] handling for compute_capability
        # and bus_id just below.
        if memory_total in {"", "N/A", "[N/A]"}:
            parsed_memory = _system_ram_mb()
        else:
            try:
                parsed_memory = int(memory_total)
            except ValueError as exc:
                raise ValueError(
                    f"invalid NVIDIA numeric field on row {row_number}"
                ) from exc
        devices.append(
            AcceleratorDevice(
                index=parsed_index,
                uuid=uuid,
                name=name,
                vendor="nvidia",
                backend="cuda",
                memory_total_mb=parsed_memory,
                compute_capability=None
                if compute_capability in {"", "N/A", "[N/A]"}
                else compute_capability,
                bus_id=None if bus_id in {"", "N/A", "[N/A]"} else bus_id,
            )
        )
    return tuple(sorted(devices, key=lambda item: (item.bus_id or "", item.index)))


def parse_rocm_smi_json(raw: str) -> tuple[AcceleratorDevice, ...]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid rocm-smi JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("rocm-smi inventory must be an object")
    devices: list[AcceleratorDevice] = []
    for key, value in payload.items():
        if not isinstance(key, str) or not key.lower().startswith("card") or not isinstance(value, dict):
            continue
        suffix = key[4:]
        if not suffix.isdigit():
            raise ValueError(f"invalid rocm-smi card key: {key}")
        index = int(suffix)
        name = str(value.get("Card series") or value.get("Card model") or "").strip()
        uuid = str(value.get("Unique ID") or value.get("Serial Number") or "").strip()
        bus = str(value.get("PCI Bus") or value.get("PCI Bus ID") or "").strip()
        memory = value.get("VRAM Total Memory (B)")
        if not name or not uuid or memory is None:
            raise ValueError(f"incomplete rocm-smi inventory for {key}")
        try:
            memory_mb = int(str(memory).strip()) // (1024 * 1024)
        except ValueError as exc:
            raise ValueError(f"invalid rocm-smi VRAM for {key}") from exc
        devices.append(AcceleratorDevice(
            index=index,
            uuid=uuid,
            name=name,
            vendor="amd",
            backend="rocm",
            memory_total_mb=memory_mb,
            compute_capability=None,
            bus_id=bus or None,
        ))
    return tuple(sorted(devices, key=lambda item: (item.bus_id or "", item.index)))


def parse_vulkaninfo_text(raw: str) -> tuple[AcceleratorDevice, ...]:
    """Extract stable Vulkan device identity and dedicated heap capacity."""
    blocks = re.finditer(
        r"^GPU(?P<index>\d+):\s*$\n(?P<body>.*?)(?=^GPU\d+:\s*$|\Z)",
        raw,
        flags=re.MULTILINE | re.DOTALL,
    )
    devices: list[AcceleratorDevice] = []
    vendor_names = {"0x1002": "amd", "0x10de": "nvidia", "0x8086": "intel"}
    integrated_indices: set[int] = set()
    for block in blocks:
        body = block.group("body")
        name_match = re.search(r"^\s*deviceName\s*=\s*(.+)$", body, re.MULTILINE)
        uuid_match = re.search(r"^\s*deviceUUID\s*=\s*(\S+)$", body, re.MULTILINE)
        vendor_match = re.search(r"^\s*vendorID\s*=\s*(0x[0-9a-fA-F]+)$", body, re.MULTILINE)
        heaps_match = re.search(r"^\s*memoryHeaps:.*?\n(?P<heaps>.*?)(?=^\s*memoryTypes:)", body, re.MULTILINE | re.DOTALL)
        if not (name_match and uuid_match and vendor_match and heaps_match):
            continue
        integrated = "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU" in body
        device_local_bytes = 0
        for heap in re.finditer(
            r"^\s*memoryHeaps\[\d+\]:\s*$\n(?P<body>.*?)(?=^\s*memoryHeaps\[\d+\]:|\Z)",
            heaps_match.group("heaps"),
            re.MULTILINE | re.DOTALL,
        ):
            heap_body = heap.group("body")
            size_match = re.search(r"^\s*size\s*=\s*(\d+)", heap_body, re.MULTILINE)
            if size_match and "MEMORY_HEAP_DEVICE_LOCAL_BIT" in heap_body:
                device_local_bytes += int(size_match.group(1))
        if device_local_bytes <= 0:
            continue
        if integrated:
            integrated_indices.add(int(block.group("index")))
        vendor_id = vendor_match.group(1).lower()
        devices.append(AcceleratorDevice(
            index=int(block.group("index")),
            uuid=uuid_match.group(1),
            name=name_match.group(1).strip(),
            vendor=vendor_names.get(vendor_id, "vulkan"),
            backend="vulkan",
            memory_total_mb=device_local_bytes // (1024 * 1024),
            compute_capability=None,
            bus_id=None,
        ))
    if not devices:
        raise ValueError("no Vulkan devices with dedicated memory heaps")
    # An integrated GPU's device-local heap is system RAM: it is a display
    # device, not dedicated inference VRAM. Drop it only when discrete GPUs
    # are present; keep it on iGPU-only machines where it is the pool.
    discrete_indices = {device.index for device in devices} - integrated_indices
    if integrated_indices and discrete_indices:
        devices = [device for device in devices if device.index not in integrated_indices]
    if not devices:
        raise ValueError("no Vulkan devices with dedicated memory heaps")
    return tuple(sorted(devices, key=lambda item: item.index))


def probe_hardware(
    *,
    command_runner: Callable[[list[str]], str] | None = None,
    os_name: str | None = None,
    architecture: str | None = None,
    system_ram_mb: int | None = None,
    kernel_release: str | None = None,
    refresh: bool = False,
) -> HardwareFingerprint:
    """Return physical hardware identity, cached locally for one hour by default.

    Live pressure/usage is intentionally not part of this cache. Pass
    ``refresh=True`` after a hardware change; injected probe arguments bypass the
    cache so tests and explicit platform probes stay deterministic.
    """
    if any(value is not None for value in (
        command_runner, os_name, architecture, system_ram_mb, kernel_release,
    )):
        return _probe_hardware_uncached(
            command_runner=command_runner,
            os_name=os_name,
            architecture=architecture,
            system_ram_mb=system_ram_mb,
            kernel_release=kernel_release,
        )

    with _HARDWARE_CACHE_LOCK:
        if not refresh:
            cached = _read_hardware_cache(_hardware_cache_now())
            if cached is not None:
                return cached[0]
        hardware = _probe_hardware_uncached()
        # An empty device list can mean a transient inventory failure because
        # platform probe errors are intentionally converted to no devices.
        # Never persist that negative result as a one-hour hardware identity.
        if hardware.devices:
            _write_hardware_cache(hardware, _hardware_cache_now())
        elif refresh:
            # A forced rescan must not leave the old topology looking current.
            clear_hardware_cache()
        return hardware


def _probe_hardware_uncached(
    *,
    command_runner: Callable[[list[str]], str] | None = None,
    os_name: str | None = None,
    architecture: str | None = None,
    system_ram_mb: int | None = None,
    kernel_release: str | None = None,
) -> HardwareFingerprint:
    runner = command_runner or _run_command
    normalized_os = (os_name or platform.system()).lower()
    normalized_architecture = (architecture or platform.machine()).lower()
    memory_mb = system_ram_mb or _system_ram_mb()
    release = (kernel_release or platform.release()).lower()
    try:
        devices = parse_nvidia_inventory_csv(runner(list(NVIDIA_INVENTORY_QUERY)))
    except (FileNotFoundError, OSError, ValueError, subprocess.SubprocessError):
        devices = ()
    if not devices and normalized_os == "linux":
        try:
            devices = parse_rocm_smi_json(runner(list(ROCM_INVENTORY_QUERY)))
        except (FileNotFoundError, OSError, ValueError, subprocess.SubprocessError):
            devices = ()
    # Intel discrete GPUs answer to xpu-smi; when it reports devices they are
    # authoritative, because vulkaninfo device-local heaps charge an integrated
    # part's shared aperture as dedicated VRAM. Integrated parts are excluded
    # and counted through host RAM only.
    xpu_answered = False
    if not devices and normalized_os == "linux":
        from .intel_xpu import probe_xpu_devices  # local import: avoids cycle
        try:
            rows = probe_xpu_devices(runner)
        except (FileNotFoundError, OSError, ValueError, subprocess.SubprocessError):
            rows = ()
        if rows:
            xpu_answered = True
            devices = tuple(row.device for row in rows if not row.integrated)
    if not devices and normalized_os in {"windows", "linux"} and not xpu_answered:
        try:
            devices = parse_vulkaninfo_text(runner(list(VULKAN_INVENTORY_QUERY)))
        except (FileNotFoundError, OSError, ValueError, subprocess.SubprocessError):
            devices = ()
    if not devices and normalized_os == "darwin" and normalized_architecture in {"arm64", "aarch64"}:
        # Metal shares system memory with macOS. Reserve 8 GiB so profile matching
        # never treats memory required by the OS as fully allocatable model VRAM.
        usable_unified_memory_mb = max(1, memory_mb - 8 * 1024)
        devices = (
            AcceleratorDevice(
                index=0,
                uuid="apple-unified-memory",
                name="Apple Silicon Unified Memory",
                vendor="apple",
                backend="metal",
                memory_total_mb=usable_unified_memory_mb,
                compute_capability=None,
                bus_id=None,
            ),
        )
    if normalized_os == "linux" and ("microsoft" in release or os.getenv("WSL_INTEROP")):
        normalized_os = "windows-wsl2"
    return HardwareFingerprint(
        os=normalized_os,
        architecture=normalized_architecture,
        system_ram_mb=memory_mb,
        devices=devices,
    )


def _hardware_cache_now() -> float:
    return time.time()


def _hardware_cache_path() -> Path:
    """Resolve the per-user cache file; callers may override it for packaging/tests."""
    override = os.getenv("TURBOFIT_HARDWARE_CACHE")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        root = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "turbofit" / "hardware-fingerprint.json"


def _read_hardware_cache(now: float) -> tuple[HardwareFingerprint, float] | None:
    try:
        payload = json.loads(_hardware_cache_path().read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != _HARDWARE_CACHE_SCHEMA:
            return None
        cached_at = float(payload["cached_at"])
        if (
            not math.isfinite(cached_at)
            or cached_at > now
            or now - cached_at >= HARDWARE_CACHE_TTL_SECONDS
        ):
            return None
        record = payload["fingerprint"]
        if not isinstance(record, dict):
            return None
        devices = record["devices"]
        if not isinstance(devices, list) or any(not isinstance(device, dict) for device in devices):
            return None
        hardware = HardwareFingerprint(
            os=record["os"],
            architecture=record["architecture"],
            system_ram_mb=record["system_ram_mb"],
            devices=tuple(AcceleratorDevice(**device) for device in devices),
        )
        # Older versions persisted failed/empty probes. Treat those records as
        # misses so an available accelerator can be discovered immediately.
        if not hardware.devices:
            return None
        return hardware, cached_at
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None


def _write_hardware_cache(hardware: HardwareFingerprint, cached_at: float) -> None:
    path = _hardware_cache_path()
    temporary: Path | None = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(
                {
                    "schema": _HARDWARE_CACHE_SCHEMA,
                    "cached_at": cached_at,
                    "fingerprint": asdict(hardware),
                },
                stream,
                separators=(",", ":"),
                sort_keys=True,
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError:
        # Inventory is still useful when the cache directory is read-only or
        # unavailable (for example, a portable installation on removable media).
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink()


def hardware_cache_status() -> dict[str, int | bool]:
    """Expose cache freshness without revealing the local path or device IDs."""
    with _HARDWARE_CACHE_LOCK:
        cached = _read_hardware_cache(_hardware_cache_now())
    if cached is None:
        return {"cached": False, "ttl_seconds": HARDWARE_CACHE_TTL_SECONDS}
    age = max(0, int(_hardware_cache_now() - cached[1]))
    return {
        "cached": True,
        "age_seconds": age,
        "ttl_seconds": HARDWARE_CACHE_TTL_SECONDS,
    }


def clear_hardware_cache() -> None:
    """Remove the persisted fingerprint so the next default probe scans afresh."""
    with _HARDWARE_CACHE_LOCK:
        with suppress(FileNotFoundError):
            _hardware_cache_path().unlink()


def _command_timeout(command: list[str]) -> int:
    name = Path(command[0]).name.lower() if command else ""
    if name in {"vulkaninfo", "vulkaninfo.exe"}:
        return 30
    return 5


def _run_command(
    command: list[str],
    *,
    check_output: Callable[..., str] | None = None,
    compatibility_library_dir: Callable[[], str | None] | None = None,
) -> str:
    run = check_output or subprocess.check_output
    timeout = _command_timeout(command)
    try:
        return run(command, text=True, timeout=timeout, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError:
        if not command or Path(command[0]).name != "nvidia-smi":
            raise
        find_compatibility_dir = compatibility_library_dir or _nvidia_compatibility_library_dir
        library_dir = find_compatibility_dir()
        if not library_dir:
            raise
        env = os.environ.copy()
        current = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = (
            f"{library_dir}:{current}" if current else library_dir
        )
        return run(
            command,
            text=True,
            timeout=timeout,
            stderr=subprocess.PIPE,
            env=env,
        )


def _nvidia_compatibility_library_dir() -> str | None:
    override = os.getenv("TURBOFIT_NVIDIA_COMPAT_LIB_DIR")
    if override and Path(override).is_dir():
        return override
    try:
        raw_version = Path("/proc/driver/nvidia/version").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"Kernel Module\s+(\d+\.\d+(?:\.\d+)?)", raw_version)
    if not match:
        return None
    candidate = (
        Path.home()
        / ".local"
        / "lib"
        / f"nvidia-{match.group(1)}"
        / "usr"
        / "lib"
        / "x86_64-linux-gnu"
    )
    return str(candidate) if candidate.is_dir() else None


def _sysconf_ram_bytes() -> int:
    """``SC_PHYS_PAGES * SC_PAGE_SIZE``, in-process: no PATH, no fork, nothing to time out.

    0 where the platform does not carry both names -- ``os.sysconf`` raises ValueError for a name
    its libc does not define -- or where the libc declines to answer, which it signals by
    returning -1 rather than raising.
    """
    sysconf = getattr(os, "sysconf", None)
    if sysconf is None:
        return 0
    with suppress(OSError, ValueError):
        pages, page = sysconf("SC_PHYS_PAGES"), sysconf("SC_PAGE_SIZE")
        if pages > 0 and page > 0:
            return pages * page
    return 0


def _windows_ram_bytes() -> int:
    """GlobalMemoryStatusEx. 0 wherever kernel32 is not there to answer."""
    with suppress(AttributeError, OSError, ValueError):
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        # The call reports success in its return value; without checking it, a failed call is
        # read as a 0-byte machine from the zeroed struct.
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullTotalPhys)
    return 0


def _proc_meminfo_ram_bytes() -> int:
    """MemTotal from /proc/meminfo, in kB. The last resort on a Linux libc whose sysconf does
    not carry the page-count names."""
    with suppress(OSError, ValueError, IndexError):
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    return 0


def _system_ram_mb() -> int:
    """Total physical memory in MB, or 0 when no source could answer.

    On unified-memory parts this number *is* the accelerator budget: nvidia-smi reports
    ``memory.total`` as ``[N/A]`` on GB10 and Metal shares system RAM, so both paths above read
    the machine's capacity from here. A bad reading is therefore not a small machine, and the
    probe must not turn one into a crash: ``os.sysconf`` raises on a libc that does not define
    the name and returns -1 when the value is indeterminate, and neither was handled -- the
    first propagated out of ``probe_hardware``, the second reached ``HardwareFingerprint`` as a
    negative capacity. The Windows fallback could not catch either, because it was gated on
    ``hasattr(os, "sysconf")`` alone and so was unreachable on every POSIX host.

    Each source is tried in turn and 0 is the honest "unknown machine" answer.
    """
    for source in (_sysconf_ram_bytes, _windows_ram_bytes, _proc_meminfo_ram_bytes):
        total = source()
        if total > 0:
            return int(total // (1024 * 1024))
    return 0

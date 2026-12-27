"""Per-card GPU admission and mandatory clear gates."""
from __future__ import annotations

import shutil
import subprocess
import json
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Callable, Mapping, Sequence

from .intel_xpu import INTEGRATED_BDF_PREFIX


@dataclass(frozen=True)
class GPUSample:
    gpu: int
    total_mb: int
    used_mb: int
    free_mb: int
    utilization_pct: int

    def to_dict(self) -> dict:
        return {
            "gpu": self.gpu,
            "total_mb": self.total_mb,
            "used_mb": self.used_mb,
            "free_mb": self.free_mb,
            "utilization_pct": self.utilization_pct,
        }


@dataclass(frozen=True)
class GPUClearEvent:
    timestamp: str
    label: str
    passed: bool
    ceilings_mb: dict[int, int]
    snapshot: tuple[GPUSample, ...]
    samples_observed: int

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "label": self.label,
            "passed": self.passed,
            "ceilings_mb": self.ceilings_mb,
            "snapshot": [sample.to_dict() for sample in self.snapshot],
            "samples_observed": self.samples_observed,
        }


class GPUClearTimeout(RuntimeError):
    def __init__(self, event: GPUClearEvent):
        self.event = event
        super().__init__(f"GPU clear gate timed out: {event.to_dict()}")


@dataclass(frozen=True)
class CardFit:
    gpu: int
    required_mb: int
    budget_mb: int
    fits: bool


@dataclass(frozen=True)
class FitResult:
    fits: bool
    cards: dict[int, CardFit]
    reason: str


def parse_nvidia_memory_csv(raw: str) -> tuple[GPUSample, ...]:
    rows = []
    for line in raw.strip().splitlines():
        if not line.strip():
            continue
        values = [int(item.strip()) for item in line.split(",")]
        if len(values) != 5:
            raise ValueError(f"expected five NVIDIA memory columns: {line}")
        gpu, total, used, free, utilization = values
        rows.append(GPUSample(
            gpu=gpu,
            total_mb=total,
            used_mb=used,
            free_mb=free,
            utilization_pct=utilization,
        ))
    return tuple(rows)


def probe_gpus() -> tuple[GPUSample, ...]:
    if platform.system() == "Windows":
        return probe_windows_gpus()
    if shutil.which("nvidia-smi"):
        try:
            raw = subprocess.check_output([
                "nvidia-smi",
                "--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ], text=True)
        except FileNotFoundError:
            return probe_intel_xpu_gpus()
        return parse_nvidia_memory_csv(raw)
    return probe_intel_xpu_gpus()


def parse_xpu_gpu_memory_csv(raw: str) -> tuple[GPUSample, ...]:
    """Parse xpu-smi GPU memory rows, skipping integrated (shared-aperture) parts."""
    rows = []
    for line in raw.strip().splitlines():
        if not line.strip():
            continue
        values = [item.strip() for item in line.split(",")]
        if len(values) != 7:
            raise ValueError(f"expected seven xpu-smi memory columns: {line}")
        gpu, _uuid, bus_id, total, used, free, utilization = values
        if bus_id.startswith(INTEGRATED_BDF_PREFIX):
            continue
        try:
            rows.append(GPUSample(
                gpu=int(gpu),
                total_mb=round(float(total)),
                used_mb=round(float(used)),
                free_mb=round(float(free)),
                utilization_pct=int(round(float(utilization))),
            ))
        except ValueError as exc:
            raise ValueError(f"invalid xpu-smi memory field: {line}") from exc
    return tuple(rows)


def probe_intel_xpu_gpus() -> tuple[GPUSample, ...]:
    from .intel_xpu import XPU_GPU_MEMORY_QUERY  # local import: avoids cycle
    raw = subprocess.check_output(list(XPU_GPU_MEMORY_QUERY), text=True, stderr=subprocess.PIPE)
    samples = parse_xpu_gpu_memory_csv(raw)
    if not samples:
        raise ValueError("xpu-smi GPU memory probe returned no discrete devices")
    return samples


_WINDOWS_ADAPTERRAM_SATURATION_BYTES = 0xFFF00000
_WINDOWS_MIB = 1024 * 1024


def _normalize_adapter_name(value: object) -> str:
    return " ".join(str(value or "").casefold().split())


@lru_cache(maxsize=1)
def _cached_windows_memory_totals_by_name() -> dict[str, int]:
    """Cache immutable physical capacity; telemetry callers may poll at 150 ms."""
    from .hardware import probe_hardware

    totals: dict[str, int] = {}
    ambiguous_names: set[str] = set()
    for device in probe_hardware().devices:
        name = _normalize_adapter_name(device.name)
        if not name or name in ambiguous_names:
            continue
        existing = totals.get(name)
        if existing is not None and existing != device.memory_total_mb:
            totals.pop(name, None)
            ambiguous_names.add(name)
        else:
            totals[name] = device.memory_total_mb
    return totals


def _windows_memory_totals_by_name() -> dict[str, int]:
    """Cache known capacity, but retry an empty inventory on the next poll."""
    totals = _cached_windows_memory_totals_by_name()
    if not totals:
        _cached_windows_memory_totals_by_name.cache_clear()
    return totals


def parse_windows_gpu_memory(
    raw: str,
    *,
    memory_total_mb_by_name: Mapping[str, int] | None = None,
) -> tuple[GPUSample, ...]:
    """Parse Windows usage counters, correcting the uint32 AdapterRAM ceiling.

    ``Win32_VideoController.AdapterRAM`` is a 32-bit field. Drivers commonly
    report 0xFFF00000 (4 GiB minus 1 MiB) for cards with more than 4 GiB, so
    that value must not be treated as the card's physical capacity. Supply the
    authoritative per-adapter totals from the hardware inventory for saturated
    adapters; without one, fail closed rather than under-report VRAM.
    """
    payload = json.loads(raw)
    adapters = payload.get("adapters") or []
    usage = payload.get("usage") or []
    if not isinstance(adapters, list) or not isinstance(usage, list) or not adapters:
        raise ValueError("Windows GPU probe returned no adapters")
    if len(usage) < len(adapters):
        raise ValueError("Windows GPU probe returned incomplete usage counters")
    totals = {
        _normalize_adapter_name(name): int(memory_mb)
        for name, memory_mb in (memory_total_mb_by_name or {}).items()
    }
    samples = []
    for index, adapter in enumerate(adapters):
        reported_total_bytes = int(adapter.get("AdapterRAM") or 0)
        used_bytes = int(usage[index].get("CookedValue") or 0)
        name = _normalize_adapter_name(adapter.get("Name"))
        if reported_total_bytes <= 0:
            raise ValueError("Windows GPU adapter has no usable memory size")
        if reported_total_bytes >= _WINDOWS_ADAPTERRAM_SATURATION_BYTES:
            total_mb = totals.get(name)
            if total_mb is None or total_mb <= 0:
                raise ValueError(
                    "Windows AdapterRAM is capped near 4 GiB and no authoritative "
                    f"GPU memory inventory is available for {name or f'adapter {index}'}"
                )
        else:
            total_mb = reported_total_bytes // _WINDOWS_MIB
        total_bytes = total_mb * _WINDOWS_MIB
        samples.append(GPUSample(
            gpu=index,
            total_mb=total_mb,
            used_mb=used_bytes // _WINDOWS_MIB,
            free_mb=max(0, total_bytes - used_bytes) // _WINDOWS_MIB,
            utilization_pct=0,
        ))
    return tuple(samples)


def probe_windows_gpus() -> tuple[GPUSample, ...]:
    command = (
        "$adapters = @(Get-CimInstance Win32_VideoController | "
        "Where-Object { $_.AdapterRAM -gt 0 } | "
        "Select-Object Name,AdapterRAM); "
        "$usage = @(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' "
        "-ErrorAction Stop | Select-Object -ExpandProperty CounterSamples | "
        "Select-Object InstanceName,CookedValue); "
        "[PSCustomObject]@{adapters=$adapters;usage=$usage} | "
        "ConvertTo-Json -Compress"
    )
    raw = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        text=True,
    )
    payload = json.loads(raw)
    adapters = payload.get("adapters") or []
    memory_totals = None
    if any(
        int(adapter.get("AdapterRAM") or 0) >= _WINDOWS_ADAPTERRAM_SATURATION_BYTES
        for adapter in adapters
    ):
        # WMI's uint32 capacity field saturates; physical inventory is immutable
        # and cached because this probe can run on every telemetry poll.
        memory_totals = _windows_memory_totals_by_name()
    return parse_windows_gpu_memory(raw, memory_total_mb_by_name=memory_totals)


class GPUClearGate:
    def __init__(
        self,
        *,
        sample_fn: Callable[[], Sequence[GPUSample]] = probe_gpus,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sample = sample_fn
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn

    def sample_now(self) -> tuple[GPUSample, ...]:
        """Read one instantaneous sample for baseline-relative campaigns."""
        return tuple(self._sample())

    def wait(
        self,
        *,
        ceilings_mb: Mapping[int, int],
        baseline_mb: Mapping[int, int] | None = None,
        baseline_margin_mb: int = 256,
        settle_samples: int = 3,
        timeout_s: float = 180,
        poll_s: float = 1,
        label: str,
    ) -> GPUClearEvent:
        if settle_samples < 1:
            raise ValueError("settle_samples must be >= 1")
        if baseline_margin_mb < 0:
            raise ValueError("baseline_margin_mb must be >= 0")
        effective_ceilings = {
            gpu: max(
                int(ceiling),
                int(baseline_mb[gpu]) + baseline_margin_mb,
            )
            if baseline_mb is not None and gpu in baseline_mb
            else int(ceiling)
            for gpu, ceiling in ceilings_mb.items()
        }
        started = self._monotonic()
        observed = 0
        consecutive = 0
        snapshot: tuple[GPUSample, ...] = ()
        while self._monotonic() - started <= timeout_s:
            snapshot = tuple(self._sample())
            observed += 1
            clear = not snapshot or all(
                sample.used_mb <= effective_ceilings.get(sample.gpu, 1024)
                for sample in snapshot
            )
            consecutive = consecutive + 1 if clear else 0
            if consecutive >= settle_samples:
                return GPUClearEvent(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    label=label,
                    passed=True,
                    ceilings_mb=effective_ceilings,
                    snapshot=snapshot,
                    samples_observed=observed,
                )
            self._sleep(poll_s)
        event = GPUClearEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            label=label,
            passed=False,
            ceilings_mb=effective_ceilings,
            snapshot=snapshot,
            samples_observed=observed,
        )
        raise GPUClearTimeout(event)


def fit_per_card(
    requirements_mb: Mapping[int, int],
    snapshot: Sequence[GPUSample],
    *,
    safety_floor_mb: int = 1024,
    live: bool,
) -> FitResult:
    samples = {sample.gpu: sample for sample in snapshot}
    cards: dict[int, CardFit] = {}
    reasons = []
    for gpu, required in requirements_mb.items():
        sample = samples.get(gpu)
        available = (sample.free_mb if live else sample.total_mb) if sample else 0
        budget = max(0, available - safety_floor_mb)
        fits = required <= budget
        cards[gpu] = CardFit(gpu=gpu, required_mb=required, budget_mb=budget, fits=fits)
        operator = "<=" if fits else ">"
        reasons.append(f"GPU{gpu} {required} MiB {operator} {budget} MiB")
    return FitResult(
        fits=bool(cards) and all(card.fits for card in cards.values()),
        cards=cards,
        reason="; ".join(reasons),
    )

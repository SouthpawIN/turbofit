from __future__ import annotations

import pytest

from turbofit_runtime.gpu import (
    GPUClearGate,
    GPUClearTimeout,
    GPUSample,
    fit_per_card,
    parse_nvidia_memory_csv,
    parse_windows_gpu_memory,
    probe_windows_gpus,
)


def sample(gpu: int, used: int, free: int = 24_000, total: int = 24_576) -> GPUSample:
    return GPUSample(gpu=gpu, used_mb=used, free_mb=free, total_mb=total, utilization_pct=0)


def test_parse_nvidia_memory_csv() -> None:
    raw = "0, 24576, 530, 24046, 0\n1, 24576, 57, 24519, 2\n"

    parsed = parse_nvidia_memory_csv(raw)

    assert parsed == (
        GPUSample(gpu=0, total_mb=24576, used_mb=530, free_mb=24046, utilization_pct=0),
        GPUSample(gpu=1, total_mb=24576, used_mb=57, free_mb=24519, utilization_pct=2),
    )


def test_parse_windows_gpu_memory_uses_physical_capacity_when_wmi_saturates() -> None:
    raw = (
        '{"adapters":[{"Name":"AMD Radeon RX 6600","AdapterRAM":4293918720}],'
        '"usage":[{"InstanceName":"luid_0_phys_0","CookedValue":1610051584}]}'
    )

    parsed = parse_windows_gpu_memory(
        raw,
        memory_total_mb_by_name={"AMD Radeon RX 6600": 8176},
    )

    assert parsed == (
        GPUSample(gpu=0, total_mb=8176, used_mb=1535, free_mb=6640, utilization_pct=0),
    )


def test_parse_windows_gpu_memory_fails_closed_without_physical_capacity() -> None:
    raw = (
        '{"adapters":[{"Name":"AMD Radeon RX 6600","AdapterRAM":4293918720}],'
        '"usage":[{"InstanceName":"luid_0_phys_0","CookedValue":1610051584}]}'
    )

    with pytest.raises(ValueError, match="capped near 4 GiB"):
        parse_windows_gpu_memory(raw)


def test_probe_windows_gpus_uses_cached_hardware_inventory_for_saturated_adapterram(monkeypatch) -> None:
    from types import SimpleNamespace

    from turbofit_runtime import hardware, gpu

    raw = (
        '{"adapters":[{"Name":"AMD Radeon RX 6600","AdapterRAM":4293918720}],'
        '"usage":[{"InstanceName":"luid_0_phys_0","CookedValue":1610051584}]}'
    )
    monkeypatch.setattr(gpu.subprocess, "check_output", lambda *args, **kwargs: raw)
    calls = 0

    def hardware_probe():
        nonlocal calls
        calls += 1
        return SimpleNamespace(devices=(
            SimpleNamespace(name="AMD Radeon RX 6600", memory_total_mb=8176),
        ))

    monkeypatch.setattr(hardware, "probe_hardware", hardware_probe)
    gpu._cached_windows_memory_totals_by_name.cache_clear()
    try:
        first = probe_windows_gpus()
        second = probe_windows_gpus()
    finally:
        gpu._cached_windows_memory_totals_by_name.cache_clear()

    expected = (
        GPUSample(gpu=0, total_mb=8176, used_mb=1535, free_mb=6640, utilization_pct=0),
    )
    assert first == expected
    assert second == expected
    assert calls == 1


def test_probe_windows_gpus_retries_after_empty_hardware_inventory(monkeypatch) -> None:
    from types import SimpleNamespace

    from turbofit_runtime import hardware, gpu

    raw = (
        '{"adapters":[{"Name":"AMD Radeon RX 6600","AdapterRAM":4293918720}],'
        '"usage":[{"InstanceName":"luid_0_phys_0","CookedValue":1610051584}]}'
    )
    monkeypatch.setattr(gpu.subprocess, "check_output", lambda *args, **kwargs: raw)
    calls = 0

    def hardware_probe():
        nonlocal calls
        calls += 1
        devices = () if calls == 1 else (
            SimpleNamespace(name="AMD Radeon RX 6600", memory_total_mb=8176),
        )
        return SimpleNamespace(devices=devices)

    monkeypatch.setattr(hardware, "probe_hardware", hardware_probe)
    gpu._cached_windows_memory_totals_by_name.cache_clear()
    try:
        with pytest.raises(ValueError, match="capped near 4 GiB"):
            probe_windows_gpus()
        recovered = probe_windows_gpus()
    finally:
        gpu._cached_windows_memory_totals_by_name.cache_clear()

    assert recovered[0].total_mb == 8176
    assert calls == 2


def test_clear_gate_requires_three_consecutive_clear_samples() -> None:
    samples = iter([
        (sample(0, 800), sample(1, 100)),
        (sample(0, 700), sample(1, 90)),
        (sample(0, 650), sample(1, 80)),
    ])
    gate = GPUClearGate(sample_fn=lambda: next(samples), sleep_fn=lambda _: None)

    event = gate.wait(ceilings_mb={0: 1024, 1: 1024}, settle_samples=3, timeout_s=10, label="test")

    assert event.passed is True
    assert event.samples_observed == 3
    assert event.snapshot[0].used_mb == 650


def test_clear_gate_resets_streak_after_vram_spike() -> None:
    samples = iter([
        (sample(0, 800), sample(1, 100)),
        (sample(0, 700), sample(1, 90)),
        (sample(0, 3000), sample(1, 80)),
        (sample(0, 650), sample(1, 80)),
        (sample(0, 640), sample(1, 70)),
        (sample(0, 630), sample(1, 60)),
    ])
    gate = GPUClearGate(sample_fn=lambda: next(samples), sleep_fn=lambda _: None)

    event = gate.wait(ceilings_mb={0: 1024, 1: 1024}, settle_samples=3, timeout_s=10, label="spike")

    assert event.samples_observed == 6
    assert event.snapshot[0].used_mb == 630


def test_clear_gate_timeout_reports_last_snapshot() -> None:
    clock = iter([0.0, 0.5, 1.0, 1.5, 2.0])
    gate = GPUClearGate(
        sample_fn=lambda: (sample(0, 3000), sample(1, 2000)),
        sleep_fn=lambda _: None,
        monotonic_fn=lambda: next(clock),
    )

    with pytest.raises(GPUClearTimeout) as error:
        gate.wait(ceilings_mb={0: 1024, 1: 1024}, settle_samples=2, timeout_s=1, label="busy")

    assert error.value.event.passed is False
    assert error.value.event.snapshot[0].used_mb == 3000


def test_per_card_fit_never_uses_aggregate_vram() -> None:
    snapshot = (
        GPUSample(gpu=0, total_mb=24576, used_mb=20000, free_mb=4576, utilization_pct=0),
        GPUSample(gpu=1, total_mb=24576, used_mb=1000, free_mb=23576, utilization_pct=0),
    )

    result = fit_per_card({0: 6000, 1: 12000}, snapshot, safety_floor_mb=1024, live=True)

    assert result.fits is False
    assert result.cards[0].fits is False
    assert result.cards[1].fits is True
    assert "GPU0" in result.reason


def test_clear_card_fit_uses_total_minus_safety_floor() -> None:
    snapshot = (sample(0, used=500, total=24576), sample(1, used=100, total=24576))

    result = fit_per_card({0: 23000, 1: 23553}, snapshot, safety_floor_mb=1024, live=False)

    assert result.cards[0].fits is True
    assert result.cards[0].budget_mb == 23552
    assert result.cards[1].fits is False


def test_clear_gate_can_use_a_pre_run_baseline_for_desktop_residency() -> None:
    samples = iter([
        (sample(0, 1566),),
        (sample(0, 1700),),
        (sample(0, 1700),),
        (sample(0, 1700),),
    ])
    gate = GPUClearGate(sample_fn=lambda: next(samples), sleep_fn=lambda _: None)

    event = gate.wait(
        ceilings_mb={0: 1024},
        baseline_mb={0: 1566},
        baseline_margin_mb=256,
        settle_samples=3,
        timeout_s=10,
        label="baseline-relative",
    )

    assert event.passed is True
    assert event.ceilings_mb == {0: 1822}
    assert event.snapshot[0].used_mb == 1700


def test_clear_gate_rejects_negative_baseline_margin() -> None:
    gate = GPUClearGate(sample_fn=lambda: (sample(0, 0),))

    with pytest.raises(ValueError, match="baseline_margin_mb"):
        gate.wait(ceilings_mb={0: 1024}, baseline_margin_mb=-1, label="invalid")

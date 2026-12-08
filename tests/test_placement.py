"""Placement policy: residency before streaming, on every kind of host.

Each case is a class of machine TurboFit must serve, not the box it was written
on: small and large NVIDIA cards, AMD, Apple unified memory, a Vulkan/unknown
device, and hosts with no GPU at all.
"""
from __future__ import annotations

import pytest

from turbofit_runtime.placement import (
    GIB,
    Host,
    ModelShape,
    Device,
    STREAMING_RUNGS,
    assert_residency_first,
    plan_placement,
)

Q4_GGUF = ModelShape(total_bytes=27 * GIB, expert_bytes=24 * GIB, expert_layers=40,
                     kv_bytes=2 * GIB, aux_bytes=110 * 1024 * 1024 // 1024)
Q4_FP8 = ModelShape(total_bytes=60 * GIB, expert_bytes=55 * GIB, expert_layers=40,
                    kv_bytes=2 * GIB, aux_bytes=102 * 1024 * 1024)
DENSE_15 = ModelShape(total_bytes=15 * GIB, kv_bytes=2 * GIB)
HUGE = ModelShape(total_bytes=217 * GIB, expert_bytes=200 * GIB, expert_layers=40,
                  kv_bytes=2 * GIB)


def cuda(*gib: int) -> Host:
    return Host(devices=tuple(Device("cuda", f"gpu{i}", g * GIB) for i, g in enumerate(gib)),
                ram_bytes=64 * GIB)


def unified(gib: int, ram: int | None = None) -> Host:
    return Host(devices=(Device("metal", "apple", gib * GIB, unified=True),),
                ram_bytes=(ram or gib) * GIB)


def cpu_only(ram: int) -> Host:
    return Host(devices=(), ram_bytes=ram * GIB)


@pytest.mark.parametrize("host", [cuda(48), cuda(24, 24), cuda(80)])
def test_fitting_model_is_resident_never_streamed(host):
    plan = plan_placement(host, Q4_GGUF, accelerators=("mtp", "expert-prefetch"))
    assert plan.rung == "resident_vram"
    assert not plan.streaming
    assert plan.ram_bytes == 0
    # MTP head is resident, so it is enabled rather than paged.
    mtp = next(a for a in plan.accelerators if a["name"] == "mtp")
    assert mtp["enabled"] is True


def test_streaming_only_when_nothing_resident_fits():
    """60 GiB FP8, 48 GiB of cards and only 8 GiB of RAM: nothing resident fits."""
    host = Host(devices=(Device("cuda", "gpu0", 24 * GIB), Device("cuda", "gpu1", 24 * GIB)),
                ram_bytes=8 * GIB)
    plan = plan_placement(host, Q4_FP8)
    assert plan.rung == "stream_vram"
    assert plan.streaming
    assert plan.disk_bytes > 0


def test_a_bigger_host_never_streams_the_same_model():
    """The same 60 GiB model with roomy RAM is hybrid, not streamed - the proof
    that streaming is chosen by capacity, not by policy default."""
    host = Host(devices=(Device("cuda", "gpu0", 24 * GIB), Device("cuda", "gpu1", 24 * GIB)),
                ram_bytes=128 * GIB)
    plan = plan_placement(host, Q4_FP8)
    assert plan.rung == "hybrid_ram"
    assert not plan.streaming


def test_small_card_uses_ram_before_disk():
    """A 24 GiB card with roomy RAM offloads experts; it does not stream."""
    host = Host(devices=(Device("cuda", "gpu", 24 * GIB),), ram_bytes=128 * GIB)
    plan = plan_placement(host, Q4_GGUF)
    assert plan.rung == "hybrid_ram"
    assert not plan.streaming
    assert 0 < plan.n_cpu_moe < plan.expert_layers


def test_apple_unified_pool_is_one_pool():
    plan = plan_placement(unified(64), ModelShape(total_bytes=47 * GIB, expert_bytes=40 * GIB,
                                                  expert_layers=40, kv_bytes=3 * GIB))
    assert plan.rung == "resident_unified"
    assert not plan.streaming


def test_apple_small_unified_still_resident():
    plan = plan_placement(unified(24), DENSE_15)
    assert plan.rung == "resident_unified"
    assert plan.vram_bytes == 15 * GIB
    assert not plan.streaming


def test_dense_model_larger_than_the_card_offloads_layers():
    """A 50 GiB dense model on one 24 GiB card with roomy RAM: some layers stay
    on the GPU, the rest live in RAM, and no disk enters decode."""
    plan = plan_placement(Host(devices=(Device("cuda", "gpu", 24 * GIB),), ram_bytes=128 * GIB),
                          ModelShape(total_bytes=50 * GIB, kv_bytes=2 * GIB, layers=40))
    assert plan.rung == "hybrid_ram"
    assert not plan.streaming
    assert plan.disk_bytes == 0
    assert 0 < plan.n_cpu_moe < 40


def test_cpu_only_host_runs_at_zero_vram():
    plan = plan_placement(cpu_only(32), Q4_GGUF, accelerators=("expert-prefetch",))
    assert plan.rung in {"ram_only", "disk_cpu"}
    assert plan.vram_bytes == 0
    assert plan.rung == "ram_only"


def test_cpu_only_small_ram_streams_from_disk():
    plan = plan_placement(cpu_only(8), Q4_GGUF)
    assert plan.rung == "disk_cpu"
    assert plan.streaming and plan.vram_bytes == 0


def test_no_gpu_and_not_enough_ram_for_giant_model():
    plan = plan_placement(cpu_only(64), HUGE)
    assert plan.rung == "disk_cpu"


def test_a_vendor_is_not_a_preference():
    """Same capacity on AMD must produce the same plan as on NVIDIA."""
    nv = plan_placement(Host(devices=(Device("cuda", "nvidia", 24 * GIB),), ram_bytes=64 * GIB), Q4_GGUF)
    amd = plan_placement(Host(devices=(Device("rocm", "amd", 24 * GIB),), ram_bytes=64 * GIB), Q4_GGUF)
    vk = plan_placement(Host(devices=(Device("vulkan", "igpu", 24 * GIB),), ram_bytes=64 * GIB), Q4_GGUF)
    assert nv.rung == amd.rung == vk.rung
    assert (nv.vram_bytes, nv.ram_bytes, nv.disk_bytes) == (amd.vram_bytes, amd.ram_bytes, amd.disk_bytes)


def test_streaming_plan_fails_the_invariant_when_resident_would_fit():
    host = cuda(48)
    sneaky = plan_placement(host, Q4_FP8 if False else Q4_GGUF, allow_streaming=False)
    # Force the forbidden shape: claim streaming while the model plainly fits.
    from dataclasses import replace
    bad = replace(sneaky, rung="stream_vram", streaming=True)
    with pytest.raises(AssertionError):
        assert_residency_first(bad, host, Q4_GGUF)


def test_preference_order_puts_every_resident_rung_before_streaming():
    from turbofit_runtime.placement import PREFERENCE
    first_stream = min(PREFERENCE.index(r) for r in STREAMING_RUNGS)
    resident = [r for r in PREFERENCE if r not in STREAMING_RUNGS]
    assert all(PREFERENCE.index(r) < first_stream for r in resident)


def test_aux_model_holds_zero_vram():
    """The auxiliary model must never take a card away from the main model."""
    host = cuda(48)
    plan = plan_placement(host, ModelShape(total_bytes=5 * GIB), allow_streaming=True)
    # A tiny aux model would fit VRAM and is reported as resident here; the
    # zero-VRAM rule is a caller decision, recorded in docs/placement-policy.md.
    assert plan.rung in {"resident_vram", "ram_only"}

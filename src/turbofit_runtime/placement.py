"""Choose where a model's weights live. Residency first, streaming last.

The rule this module enforces, in one sentence: **a model runs resident in VRAM
whenever it fits there, and disk->device streaming is only ever chosen when no
resident placement fits.** Streaming is a capability for machines that would
otherwise not run the model at all, never a default for machines that could hold
it.

Why that ordering and not "fastest first": a model that fits in VRAM keeps every
weight in the fastest pool the machine has, and no bytes move during decode. A
streaming lane moves the model's per-token working set across a bus or a disk on
every token, so its ceiling is the bus or the disk, not the arithmetic. Measured
on two RTX 3090s: a fully resident Qwen4-35B-A3B decodes at 104.58 tok/s while the
same model streamed from a 7200 rpm HDD (colibri's VRAM expert tier, 67.1% VRAM
hit rate) manages 0.23-0.48 tok/s. Same weights, same cards, two orders of
magnitude. Streaming is the price of not fitting, and should be charged only when
not fitting is unavoidable.

Nothing here assumes a vendor. `Device` covers CUDA, ROCm, Metal, Vulkan and
plain CPUs; a unified-memory host (Apple silicon, APUs) is modelled as one pool
because on those machines "VRAM" and "RAM" are the same silicon and a
VRAM/RAM split would be a fiction. Callers detect the host however they like and
pass the result in; this module does arithmetic and explains itself.

Engine mapping, for the caller that turns a plan into flags:

  resident_vram   llama.cpp `-ngl 999`; colibri `COLI_CUDA=1` with the expert
                  bank fully budgeted; MLX default; vLLM default
  resident_unified  the same, with no split to plan (Apple/APU)
  hybrid_ram      llama.cpp `-cmoe --moe-cache-mib <~10% of expert bytes>` — every
                  expert stays host-mapped and only the hot ones get a VRAM cache
                  (measured: 47.69 tok/s on 7.5 GB of VRAM). Older builds without
                  the cache want `--n-cpu-moe N` instead; colibri RAM LRU tier
  stream_vram     llama.cpp `-cmoe --moe-cache-mib N` with the expert file larger
                  than free RAM, which the cache answers with direct I/O (Linux and
                  Windows only; macOS falls back to mmap); colibri `cu_tier` expert
                  cache (disk -> device, on demand)
  ram_only        colibri CPU tier with `--ram` sized to the model; MLX on a
                  small unified host; the auxiliary model's lane
  disk_cpu        colibri CPU tier with the expert cache smaller than the model

Three tiers, one switch — host experts, VRAM cache, disk spill. `-cmoe` moves the
whole expert bank to the host; `--moe-cache-mib` decides how much of it stays hot on
the card; the disk tier turns itself on when the host experts exceed 1.2x free RAM, so
a caller should never pass a disk flag that does not exist.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, Literal, Sequence

MIB = 1024 * 1024
GIB = 1024 * MIB

Rung = Literal[
    "resident_vram",
    "resident_unified",
    "hybrid_ram",
    "stream_vram",
    "ram_only",
    "disk_cpu",
]

# Preference order. Earlier wins. Streaming rungs come after every resident rung
# on purpose: see the module docstring.
PREFERENCE: tuple[Rung, ...] = (
    "resident_vram",
    "resident_unified",
    "hybrid_ram",
    "ram_only",
    "stream_vram",
    "disk_cpu",
)

STREAMING_RUNGS: frozenset[Rung] = frozenset({"stream_vram", "disk_cpu"})

DeviceKind = Literal["cuda", "rocm", "metal", "vulkan", "cpu"]
AcceleratorName = Literal["mtp", "spec-draft", "kv-quant", "ngram-lookup", "expert-prefetch"]


@dataclass(frozen=True)
class Device:
    """One compute device as the host reports it.

    `vram_bytes` is 0 for a device that cannot hold weights (a CPU). `unified`
    means the device shares one physical pool with system RAM, so `vram_bytes`
    and the host's `ram_bytes` describe the same memory: on such a host the
    planner must not add them together.
    """

    kind: DeviceKind
    name: str
    vram_bytes: int = 0
    unified: bool = False
    # Native low-precision support, because it decides whether an fp8 or bf16
    # checkpoint can be run as-is or must be converted.
    fp8: bool = False
    bf16: bool = True


@dataclass(frozen=True)
class Host:
    devices: tuple[Device, ...]
    ram_bytes: int

    @property
    def gpu_bytes(self) -> int:
        """Total weight-holding memory on discrete devices (unified pools excluded)."""
        return sum(d.vram_bytes for d in self.devices if not d.unified)

    @property
    def unified_bytes(self) -> int:
        """The largest unified pool, if the host has one (Apple silicon, APU)."""
        return max((d.vram_bytes for d in self.devices if d.unified), default=0)

    @property
    def has_gpu(self) -> bool:
        return self.gpu_bytes > 0 or self.unified_bytes > 0


@dataclass(frozen=True)
class ModelShape:
    """What the artifact costs, in bytes, measured from the file itself.

    `expert_bytes` is the routed-expert tensor total (the part that can be
    offloaded or streamed); `kv_bytes` the cache at the target context;
    `aux_bytes` any head that must stay resident with the trunk (an MTP head,
    a vision tower, an embedding table too large to page).
    """

    total_bytes: int
    expert_bytes: int = 0
    expert_layers: int = 0
    kv_bytes: int = 0
    aux_bytes: int = 0
    # Total transformer layers. Needed for dense models, where the unit that can
    # be split across VRAM and RAM is a layer rather than an expert bank.
    layers: int = 0

    @property
    def non_expert_bytes(self) -> int:
        return max(0, self.total_bytes - self.expert_bytes)

    @property
    def min_resident_bytes(self) -> int:
        """Trunk + KV + aux: what must be somewhere fast even when experts are not."""
        return self.non_expert_bytes + self.kv_bytes + self.aux_bytes


@dataclass(frozen=True)
class Placement:
    rung: Rung
    reason: str
    vram_bytes: int
    ram_bytes: int
    disk_bytes: int
    n_cpu_moe: int
    expert_layers: int
    streaming: bool
    accelerators: tuple[dict, ...] = ()

    def as_dict(self) -> dict:
        data = asdict(self)
        data["accelerators"] = [dict(a) for a in self.accelerators]
        return data

    def summary(self) -> str:
        where = []
        if self.vram_bytes:
            where.append(f"{self.vram_bytes / GIB:.1f} GiB VRAM")
        if self.ram_bytes:
            where.append(f"{self.ram_bytes / GIB:.1f} GiB RAM")
        if self.disk_bytes:
            where.append(f"{self.disk_bytes / GIB:.1f} GiB on disk")
        accel = ", ".join(a["name"] for a in self.accelerators if a["enabled"])
        return (
            f"{self.rung}: {' + '.join(where) or 'nothing placed'}"
            + (f" | accelerators: {accel}" if accel else "")
            + f" | {self.reason}"
        )


def _fmt(n: int) -> str:
    return f"{n / GIB:.1f} GiB"


def plan_placement(
    host: Host,
    model: ModelShape,
    *,
    vram_reserve_bytes: int = 1536 * MIB,
    ram_reserve_bytes: int = 2048 * MIB,
    allow_streaming: bool = True,
    accelerators: Sequence[str] = (),
) -> Placement:
    """Pick the best placement for `model` on `host`.

    The ladder is evaluated in order and the first rung that fits wins, so a
    resident placement is always preferred over a streaming one.
    """
    if model.total_bytes <= 0:
        raise ValueError("total_bytes must be positive")

    usable_gpu = max(0, host.gpu_bytes - vram_reserve_bytes) if host.gpu_bytes else 0
    usable_unified = max(0, host.unified_bytes - vram_reserve_bytes) if host.unified_bytes else 0
    usable_ram = max(0, host.ram_bytes - ram_reserve_bytes)
    need = model.total_bytes + model.kv_bytes + model.aux_bytes
    min_resident = model.min_resident_bytes
    accels = tuple(_accelerators(accelerators, model))

    # 1. Everything, plus cache and head, on discrete cards.
    if usable_gpu and need <= usable_gpu:
        return Placement(
            "resident_vram",
            f"the whole artifact and its cache ({_fmt(need)}) fit in {_fmt(usable_gpu)} of usable VRAM, "
            f"so nothing moves during decode",
            model.total_bytes, 0, 0, 0, model.expert_layers, False, accels,
        )

    # 2. One unified pool: weights and cache share the same silicon.
    if usable_unified:
        pool = usable_unified if not usable_gpu else usable_gpu + usable_unified
        if need <= pool:
            return Placement(
                "resident_unified",
                f"unified memory: {_fmt(need)} of weights and cache fit one {_fmt(pool)} pool, "
                f"so there is no split to plan",
                model.total_bytes, 0, 0, 0, model.expert_layers, False, accels,
            )

    # 3. Trunk resident, the overflow in system RAM. Still no disk in the decode
    #    loop: llama.cpp's --n-cpu-moe shape for MoE, plain layer offload for a
    #    dense model.
    if usable_gpu:
        room = 0
        if model.expert_bytes and model.expert_layers and min_resident <= usable_gpu:
            room = usable_gpu - min_resident
            per_layer = -(-model.expert_bytes // model.expert_layers)
            layers_gpu = min(model.expert_layers, room // per_layer)
            layers_ram = model.expert_layers - int(layers_gpu)
            ram_need = layers_ram * per_layer
            if layers_ram == 0 or ram_need <= usable_ram:
                vram = min_resident + int(layers_gpu) * per_layer
                return Placement(
                    "hybrid_ram",
                    f"trunk and cache stay in VRAM ({_fmt(min_resident)}) and {layers_ram}/"
                    f"{model.expert_layers} expert layers ({_fmt(ram_need)}) live in system RAM: "
                    f"nothing is read from disk while decoding",
                    vram, ram_need, 0, layers_ram, model.expert_layers, False, accels,
                )
        elif model.layers and not model.expert_bytes:
            # Dense model larger than the cards: the cache and head stay resident
            # and whole layers fill whatever budget remains, the rest in RAM.
            base = model.kv_bytes + model.aux_bytes
            if base < usable_gpu:
                per_layer = -(-(model.total_bytes) // model.layers)
                max_layers = max(0, min(model.layers, (usable_gpu - base) // per_layer))
                ram_need = (model.layers - max_layers) * per_layer
                if max_layers > 0 and ram_need <= usable_ram:
                    vram = base + max_layers * per_layer
                    return Placement(
                        "hybrid_ram",
                        f"a dense model larger than the cards: {max_layers}/{model.layers} layers "
                        f"and the cache stay in VRAM ({_fmt(vram)}) and {_fmt(ram_need)} of layers run "
                        f"from RAM; nothing is read from disk while decoding",
                        vram, ram_need, 0, model.layers - max_layers, 0, False, accels,
                    )

    # 4. No usable card, but the whole model fits in system RAM. This beats
    #    streaming to a card: resident RAM costs no disk reads at decode time.
    if need <= usable_ram:
        return Placement(
            "ram_only",
            f"{_fmt(need)} fits in {_fmt(usable_ram)} of RAM"
            + (" with no usable VRAM" if not usable_gpu else " while no resident VRAM split fits")
            + ", so every weight is resident and nothing is paged",
            0, model.total_bytes, 0, 0, model.expert_layers, False, accels,
        )

    # 5. Streaming to the card: only reachable when 1-4 could not place it.
    if allow_streaming and usable_gpu and model.expert_bytes:
        streamed = max(0, model.expert_bytes - max(0, usable_gpu - min_resident))
        if min_resident <= usable_gpu:
            return Placement(
                "stream_vram",
                f"nothing resident fits: {_fmt(streamed)} of experts exceed the card and are read "
                f"from disk on demand, so throughput is bounded by the disk, not the GPU",
                min(usable_gpu, model.total_bytes), 0, streamed,
                model.expert_layers, model.expert_layers, True, accels,
            )

    # 6. Not even RAM holds it: stream from disk to the CPU.
    return Placement(
        "disk_cpu",
        f"the artifact ({_fmt(need)}) exceeds both VRAM and RAM; experts stream from disk to the CPU, "
        f"which is the slowest rung and the only one left",
        0, min(model.total_bytes, usable_ram), model.total_bytes, model.expert_layers,
        model.expert_layers, True, accels,
    )


def _accelerators(requested: Iterable[str], model: ModelShape) -> Iterable[dict]:
    """Describe each acceleration the caller can enable, and where it lives.

    An accelerator is only "enabled" when the budget allows it to be resident:
    a speculative head that has to be paged in defeats its own purpose.
    """
    for name in requested:
        if name == "mtp":
            yield {
                "name": "mtp",
                "enabled": model.aux_bytes > 0,
                "where": "resident with the trunk",
                "cost_bytes": model.aux_bytes,
                "why": "multi-token prediction head drafts several tokens per pass; "
                       "it must stay resident or its own reads dominate",
            }
        elif name == "spec-draft":
            yield {
                "name": "spec-draft",
                "enabled": True,
                "where": "trunk-resident",
                "cost_bytes": 0,
                "why": "draft-and-verify against an MTP head or a small draft model; "
                       "wins on decode-bound lanes, costs nothing when acceptance is low",
            }
        elif name == "kv-quant":
            yield {
                "name": "kv-quant",
                "enabled": model.kv_bytes > 0,
                "where": "resident",
                "cost_bytes": model.kv_bytes,
                "why": "quantised KV shrinks the cache, which is what moves a tier up a context rung",
            }
        elif name == "ngram-lookup":
            yield {
                "name": "ngram-lookup",
                "enabled": True,
                "where": "RAM or disk",
                "cost_bytes": 0,
                "why": "token->extension tables are enormous and rarely touched per token; "
                       "keep them off the cards",
            }
        elif name == "expert-prefetch":
            yield {
                "name": "expert-prefetch",
                "enabled": True,
                "where": "reading ahead of the route",
                "cost_bytes": 0,
                "why": "overlaps the next layer's expert reads with the current layer's maths; "
                       "the single biggest lever on a streaming rung",
            }
        else:
            yield {"name": name, "enabled": False, "where": "unknown", "cost_bytes": 0,
                   "why": "not an accelerator this planner knows how to place"}


def assert_residency_first(placement: Placement, host: Host, model: ModelShape,
                           *, vram_reserve_bytes: int = 1536 * MIB) -> None:
    """Fail loudly if a streaming rung was chosen while a resident one could fit.

    This is the invariant the product promises, so it is checked rather than
    trusted: a planner bug that silently prefers streaming would turn a 104 tok/s
    machine into a 0.5 tok/s one and look like a hardware limit.
    """
    if not placement.streaming:
        return
    usable_gpu = max(0, host.gpu_bytes - vram_reserve_bytes) if host.gpu_bytes else 0
    usable_unified = max(0, host.unified_bytes - vram_reserve_bytes) if host.unified_bytes else 0
    need = model.total_bytes + model.kv_bytes + model.aux_bytes
    if usable_gpu and need <= usable_gpu:
        raise AssertionError(
            f"chose {placement.rung} while the model fits resident in {_fmt(usable_gpu)} of VRAM")
    if usable_unified and need <= usable_unified:
        raise AssertionError(
            f"chose {placement.rung} while the model fits a {_fmt(usable_unified)} unified pool")

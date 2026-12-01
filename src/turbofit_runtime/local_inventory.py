"""Catalog the model artifacts that are actually present on this machine.

Turbofit's shipped catalog (`references/model-catalog.json`) is a *recommendation*
list: what the project would download for a given hardware tier.  It says nothing
about what a user's disk actually holds.  The gap between the two is where real
sessions are lost: a model listed as available turns out to be three of four
shards, a "whisper" directory turns out to be empty, and a TTS GGUF turns out to
be in a format llama.cpp cannot read.

This module answers the on-disk question directly. It walks the configured model
roots, reads each GGUF's own header for architecture / context / expert count,
groups shard sets, detects truncated and duplicated downloads, and names the
engine that can actually execute each artifact.  Nothing here downloads,
selects, or activates anything — it is evidence collection only.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Sequence

SCHEMA = "turbofit.local-inventory/v1"

#: Directories whose GGUFs are engine test fixtures, not user models.
FIXTURE_MARKERS = (
    "/third_party/llama.cpp/",
    "/prism-llama.cpp/",
    "/llama.cpp-fork/",
    "/runtimes/llama.cpp-",
    "/runtimes/ik-llama.cpp-",
    "/runtimes/prism-llama.cpp-",
    "/runtimes/strata/third_party/",
    "/tests/",
)

SHARD_RES = (
    re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$"),
    re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.safetensors$"),
    # llama.cpp `--split` output: shard1.gguf, shard2.gguf, ... in one directory.
    re.compile(r"^(?P<stem>shard)(?P<index>\d+)\.gguf$"),
)
SHARD_RE = SHARD_RES[0]

#: Longest-first so UD-Q4_K_XL wins over Q4_K and Q4_K_XL over Q4_K.
QUANT_PATTERNS = (
    "UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_M", "UD-IQ3_XXS",
    "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-Q4_K_XL", "UD-Q4_K_S", "UD-Q5_K_XL", "UD-Q6_K_XL",
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
    "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_XS", "IQ4_NL",
    "Q2_K_XL", "Q2_K_S", "Q3_K_XL", "Q3_K_S", "Q3_K_M", "Q3_K_L",
    "Q4_K_XL", "Q4_K_S", "Q4_K_M", "Q5_K_XL", "Q5_K_S", "Q5_K_M",
    "Q6_K_XL", "Q6_K", "Q8_K_XL", "Q8_0", "Q5_0", "Q5_1", "Q4_0", "Q4_1",
    "PTQ1_0", "PQ2_0", "TQ2_0", "TQ1_0", "BF16", "F16", "F32",
)

ARCH_ENGINE = {
    "audiocpp": "audio.cpp",
    "acestep-dit": "ace-step",
    "acestep": "ace-step",
    "acestep-lm": "ace-step",
    "acestep-text-enc": "ace-step",
    "clip": "projector",
    "dspark": "sidecar",
    "dflash": "sidecar",
    "llama": "llama.cpp",
    "qwen2vl": "llama.cpp",
    "qwen35": "llama.cpp",
    "qwen35moe": "llama.cpp",
    "qwen4exp": "llama.cpp",
    "deepseek41": "llama.cpp",
    "maple": "llama.cpp",
    "nemotron_h_moe": "llama.cpp",
}

ENGINE_LOCALITIES = {
    "llama.cpp": "native-cpp",
    "strata": "native-cpp",
    "audio.cpp": "native-cpp",
    "ace-step": "torch",
    "diffusers": "torch",
    "transformers": "torch",
    "projector": "companion",
    "sidecar": "companion",
    "tooling": "aux-data",
}

DEFAULT_ROOTS = (
    "~/Models",
    "~/models",
    "~/Strata-data/models",
    "~/Strata-data-darwin/models",
    "~/.cache/huggingface/hub",
    "~/packs",
)

WEIGHT_SUFFIXES = (".gguf", ".safetensors", ".strata")


@dataclass
class Artifact:
    """One model file, or one shard-set, with what its own header claims."""

    family: str
    path: str
    files: list[str] = field(default_factory=list)
    size_bytes: int = 0
    engine: str = "unknown"
    engine_locality: str = "unknown"
    arch: str = ""
    name: str = ""
    quant: str = ""
    context_length: int = 0
    expert_count: int = 0
    experts_used: int = 0
    roles: list[str] = field(default_factory=list)
    complete: bool = True
    issues: list[str] = field(default_factory=list)

    @property
    def size_gib(self) -> float:
        return round(self.size_bytes / 2**30, 2)

    @property
    def primary_file(self) -> str:
        return self.files[0] if self.files else ""

    def as_dict(self) -> dict:
        data = asdict(self)
        data["size_gib"] = self.size_gib
        data["primary_file"] = self.primary_file
        return data


@dataclass
class Finding:
    """Something the operator has to act on, ranked by how much it costs."""

    severity: str  # critical | warning | note
    kind: str
    detail: str
    paths: list[str] = field(default_factory=list)
    reclaimable_bytes: int = 0

    def as_dict(self) -> dict:
        data = asdict(self)
        data["reclaimable_gib"] = round(self.reclaimable_bytes / 2**30, 2)
        return data


@dataclass
class LocalInventory:
    roots: list[str] = field(default_factory=list)
    artifacts: list[Artifact] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    hf_repos: list[dict] = field(default_factory=list)
    unreadable: list[dict] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(a.size_bytes for a in self.artifacts)

    def by_engine(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for artifact in self.artifacts:
            totals[artifact.engine] = round(
                totals.get(artifact.engine, 0.0) + artifact.size_gib, 2
            )
        return dict(sorted(totals.items(), key=lambda kv: -kv[1]))

    def as_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "roots": self.roots,
            "totals": {
                "artifacts": len(self.artifacts),
                "bytes": self.total_bytes,
                "gib": round(self.total_bytes / 2**30, 2),
                "by_engine_gib": self.by_engine(),
            },
            "artifacts": [a.as_dict() for a in self.artifacts],
            "findings": [f.as_dict() for f in self.findings],
            "hf_cache_repos": self.hf_repos,
            "unreadable": self.unreadable,
        }


def is_fixture(path: str) -> bool:
    """True for engine test fixtures that no operator considers a model."""
    return any(marker in path for marker in FIXTURE_MARKERS)


def quant_of(filename: str) -> str:
    """Longest quant tag in the filename, else empty."""
    upper = filename.upper()
    for quant in QUANT_PATTERNS:
        if quant in upper:
            return quant
    return ""


def _arch_meta(metadata: dict, suffix: str) -> object:
    arch = metadata.get("general.architecture")
    if not arch:
        return None
    return metadata.get(f"{arch}.{suffix}")


def _int_meta(metadata: dict, suffix: str) -> int:
    """``<arch>.<suffix>`` as an int, or 0 when absent or not numeric."""
    value = _arch_meta(metadata, suffix)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _read_header(path: Path) -> tuple[dict, str]:
    """Return (metadata, arch) from a GGUF header, or ({}, '') when unreadable."""
    from .gguf_footprint import GGUFFormatError, read_gguf_index

    try:
        index = read_gguf_index(path)
    except (GGUFFormatError, OSError, ValueError):
        return {}, ""
    metadata = dict(index.metadata or {})
    arch = str(metadata.get("general.architecture") or "")
    return metadata, arch


def _read_config(directory: Path) -> tuple[dict, str]:
    """Return (config.json, arch) for a directory of Hugging Face weights.

    ``archs`` here is not a GGUF architecture string — it is the transformers
    architecture class, which is what a ``.safetensors`` tree can honestly say
    about itself.
    """
    for candidate in (directory / "config.json", directory.parent / "config.json"):
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        archs = payload.get("architectures") or payload.get("model_type") or ""
        if isinstance(archs, (list, tuple)):
            arch = str(archs[0]) if archs else ""
        else:
            arch = str(archs)
        return payload, arch
    return {}, ""


def _engine_for(arch: str, path: str) -> tuple[str, str]:
    if path.endswith(".strata"):
        return "strata", ENGINE_LOCALITIES["strata"]
    engine = ARCH_ENGINE.get(arch, "unknown")
    return engine, ENGINE_LOCALITIES.get(engine, "unknown")


def _roles_for(filename: str, arch: str, engine: str) -> list[str]:
    roles: list[str] = []
    lower = filename.lower()
    if engine == "projector" or "mmproj" in lower:
        roles.append("vision-projector")
    if "dspark" in lower or "dflash" in lower:
        roles.append("speculative-drafter")
    if "-mtp" in lower or lower.startswith("mtp-"):
        roles.append("mtp-head")
    if not roles:
        roles.append("main")
    return roles


def _walk(root: Path, include_fixtures: bool) -> Iterable[Path]:
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            lower = filename.lower()
            if not lower.endswith(WEIGHT_SUFFIXES):
                continue
            full = os.path.join(dirpath, filename)
            if not include_fixtures and is_fixture(full):
                continue
            yield Path(full)


def _group_shards(paths: Sequence[Path]) -> list[list[Path]]:
    """Group split GGUF/safetensors by (directory, stem) and keep singles separate."""
    sets: dict[tuple[str, str], list[Path]] = {}
    singles: list[list[Path]] = []
    for path in paths:
        match = next((m for m in (r.match(path.name) for r in SHARD_RES) if m), None)
        if match is None:
            singles.append([path])
            continue
        sets.setdefault((str(path.parent), match.group("stem")), []).append(path)
    groups = [sorted(files, key=lambda p: p.name) for files in sets.values()]
    return groups + singles


def _artifact_from_group(family: str, files: Sequence[Path]) -> Artifact:
    total = 0
    for path in files:
        try:
            total += path.stat().st_size
        except OSError:
            pass
    primary = files[0]
    suffix = primary.suffix.lower()
    # A split GGUF carries its header in the first shard only, so measure that one.
    first_shard = min(files, key=lambda p: _shard_index(p.name))
    if suffix == ".gguf":
        metadata, arch = _read_header(first_shard)
    else:
        # Community .safetensors / .strata trees carry config.json, not a GGUF header.
        metadata, arch = _read_config(primary.parent)
    engine, locality = _engine_for(arch, str(primary))
    if engine == "unknown" and suffix == ".safetensors":
        engine, locality = "transformers", ENGINE_LOCALITIES["transformers"]
    if engine == "unknown" and "imatrix" in primary.name.lower():
        engine, locality = "tooling", ENGINE_LOCALITIES["tooling"]
    if engine == "unknown" and suffix == ".gguf" and _shard_index(primary.name) > 1:
        # A GGUF continuation shard is a llama.cpp-style split by construction.
        engine, locality = "llama.cpp", ENGINE_LOCALITIES["llama.cpp"]
    quant = quant_of(primary.name) or str(metadata.get("general.quantization_version") or "")
    if not quant and suffix == ".safetensors":
        quant = str(metadata.get("torch_dtype") or "safetensors")
    artifact = Artifact(
        family=family,
        path=str(primary.parent),
        files=[p.name for p in files],
        size_bytes=total,
        engine=engine,
        engine_locality=locality,
        arch=arch,
        name=str(metadata.get("general.name") or ""),
        quant=quant,
        context_length=_int_meta(metadata, "context_length"),
        expert_count=_int_meta(metadata, "expert_count"),
        experts_used=_int_meta(metadata, "expert_used_count"),
        roles=_roles_for(primary.name, arch, engine),
    )
    artifact.issues.extend(_completeness(artifact, files))
    artifact.complete = not any(issue.startswith("missing-shard") for issue in artifact.issues)
    return artifact


def _shard_index(filename: str) -> int:
    """The shard number in a split filename, or 0 when it is not a shard."""
    for pattern in SHARD_RES:
        match = pattern.match(filename)
        if match:
            return int(match.group("index"))
    return 0


def _compress(numbers: Sequence[int]) -> str:
    """Format shard indices as a compact range list: ``00029-00131``."""
    if not numbers:
        return ""
    parts: list[str] = []
    start = prev = numbers[0]
    for value in numbers[1:]:
        if value == prev + 1:
            prev = value
            continue
        parts.append(f"{start:05d}" if start == prev else f"{start:05d}-{prev:05d}")
        start = prev = value
    parts.append(f"{start:05d}" if start == prev else f"{start:05d}-{prev:05d}")
    return ",".join(parts)


def _completeness(artifact: Artifact, files: Sequence[Path]) -> list[str]:
    """Truncated shard sets and unreadable headers, as actionable strings."""
    issues: list[str] = []
    for path in files:
        match = next((m for m in (r.match(path.name) for r in SHARD_RES) if m), None)
        if match is None or "count" not in match.groupdict():
            # `shardN.gguf` naming records no total; a gap can only be inferred
            # from the highest index, which is already visible in the artifact.
            continue
        expected = int(match.group("count"))
        have = set()
        for inner_path in files:
            inner = next(
                (m for m in (r.match(inner_path.name) for r in SHARD_RES) if m), None
            )
            if inner:
                have.add(int(inner.group("index")))
        missing = sorted(set(range(1, expected + 1)) - have)
        if missing:
            numbers = _compress(missing)
            issues.append(f"missing-shard {numbers} of {expected:05d}")
        break
    # A continuation shard has no GGUF header of its own: only complain about an
    # unreadable header when the shard that is supposed to carry it is present.
    if not artifact.arch and _shard_index(files[0].name) <= 1:
        issues.append("unreadable-header")
    if artifact.size_bytes == 0:
        issues.append("empty")
    return issues


def _findings(inventory: LocalInventory, roots: Sequence[Path]) -> list[Finding]:
    findings: list[Finding] = []
    # 1. truncated shard sets
    for artifact in inventory.artifacts:
        missing = [i for i in artifact.issues if i.startswith("missing-shard")]
        if missing:
            findings.append(
                Finding(
                    severity="critical",
                    kind="incomplete-download",
                    detail=(
                        f"{artifact.family}/{artifact.primary_file} is incomplete "
                        f"({'; '.join(missing)}) — cannot be loaded"
                    ),
                    paths=[os.path.join(artifact.path, f) for f in artifact.files],
                )
            )
    # 2b. the same weights published under two names (identical shard size sets)
    # Sizes are rounded to 1 MiB: the same GGUF republished with a different
    # general.name is a few bytes longer in shard 1 (metadata only), and tensor
    # data is unchanged, so exact byte equality would miss a real duplicate.
    signatures: dict[tuple[int, ...], list[Artifact]] = {}
    for artifact in inventory.artifacts:
        if artifact.size_bytes < 2**30 or len(artifact.files) < 2:
            continue
        sizes = []
        for filename in artifact.files:
            try:
                sizes.append(os.path.getsize(os.path.join(artifact.path, filename)) // 2**20)
            except OSError:
                sizes.append(-1)
        if not sizes or any(size < 0 for size in sizes):
            continue
        signatures.setdefault(tuple(sorted(sizes)), []).append(artifact)
    for sizes, group in signatures.items():
        if len(group) < 2:
            continue
        first, *rest = group
        findings.append(
            Finding(
                severity="warning",
                kind="duplicate-model",
                detail=(
                    f"{first.family}/{first.primary_file} and "
                    f"{', '.join(a.family + '/' + a.primary_file for a in rest)} hold "
                    f"the same {len(sizes)}-shard weights "
                    f"({sum(sizes) * 2**20 / 2**30:.1f} GiB) under different names"
                ),
                paths=[os.path.join(a.path, f) for a in group for f in a.files],
                reclaimable_bytes=sum(sizes) * 2**20 * (len(group) - 1),
            )
        )
    # 2. byte-identical duplicates (same file name and size in two places)
    seen: dict[tuple[str, int], list[str]] = {}
    for artifact in inventory.artifacts:
        for filename in artifact.files:
            full = os.path.join(artifact.path, filename)
            try:
                size = os.path.getsize(full)
            except OSError:
                continue
            seen.setdefault((filename, size), []).append(full)
    for (filename, size), copies in seen.items():
        if len(copies) < 2:
            continue
        findings.append(
            Finding(
                severity="warning",
                kind="duplicate-download",
                detail=f"{filename} exists {len(copies)} times ({size / 2**30:.1f} GiB each)",
                paths=copies,
                reclaimable_bytes=size * (len(copies) - 1),
            )
        )
    # 3. aborted background downloads
    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, _filenames in os.walk(root):
            for dirname in list(dirnames):
                if dirname.endswith(".tmp"):
                    full = Path(dirpath) / dirname
                    held = sum(
                        p.stat().st_size
                        for p in full.rglob("*")
                        if p.is_file() and not p.is_symlink()
                    )
                    findings.append(
                        Finding(
                            severity="warning",
                            kind="aborted-download",
                            detail=f"{full} is an abandoned {'.tmp'} staging directory",
                            paths=[str(full)],
                            reclaimable_bytes=held,
                        )
                    )
                    dirnames.remove(dirname)
    # 4. empty model directories (a snapshot that produced no weights)
    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            here = Path(dirpath)
            if here == root:
                continue
            if is_fixture(str(here) + "/"):
                dirnames[:] = []
                continue
            has_metadata = (here / ".cache" / "huggingface").is_dir()
            if not has_metadata or here.name.endswith(".tmp"):
                continue
            has_weights = any(
                p.is_file() and p.name.lower().endswith(WEIGHT_SUFFIXES)
                for p in here.rglob("*")
            )
            if not has_weights:
                findings.append(
                    Finding(
                        severity="critical",
                        kind="empty-model-dir",
                        detail=(
                            f"{here} has Hugging Face download metadata but no weight files"
                        ),
                        paths=[str(here)],
                    )
                )
                dirnames[:] = []
    findings.sort(key=lambda f: ({"critical": 0, "warning": 1, "note": 2}[f.severity], -f.reclaimable_bytes))
    return findings


def _hf_repos(root: Path) -> list[dict]:
    """Sizes of models--* throughput in a Hugging Face cache root."""
    repos: list[dict] = []
    if not root.exists():
        return repos
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not entry.name.startswith("models--"):
            continue
        total = 0
        files = 0
        snapshots = entry / "snapshots"
        base = snapshots if snapshots.exists() else entry
        for dirpath, _dirnames, filenames in os.walk(base):
            for filename in filenames:
                full = Path(dirpath) / filename
                try:
                    target = full.resolve() if full.is_symlink() else full
                    total += target.stat().st_size
                    files += 1
                except OSError:
                    pass
        repos.append(
            {
                "repo": entry.name.replace("models--", "").replace("--", "/"),
                "bytes": total,
                "files": files,
            }
        )
    repos.sort(key=lambda r: -r["bytes"])
    return repos


def scan(
    roots: Sequence[str | Path] | None = None,
    *,
    include_fixtures: bool = False,
) -> LocalInventory:
    """Catalog every model weight file under ``roots`` (defaults to the usual places)."""
    resolved = [Path(os.path.expanduser(str(root))) for root in (roots or DEFAULT_ROOTS)]
    inventory = LocalInventory(roots=[str(root) for root in resolved])
    for root in resolved:
        if not root.exists():
            continue
        if root.name == "hub":
            inventory.hf_repos.extend(_hf_repos(root))
            continue
        paths = list(_walk(root, include_fixtures))
        for group in _group_shards(paths):
            family = group[0].parent.name
            artifact = _artifact_from_group(family, group)
            if not artifact.arch and artifact.issues:
                inventory.unreadable.append(
                    {"path": str(group[0]), "issues": list(artifact.issues)}
                )
            inventory.artifacts.append(artifact)
    inventory.artifacts.sort(key=lambda a: -a.size_bytes)
    inventory.findings = _findings(inventory, resolved)
    for repo in inventory.hf_repos:
        repo["gib"] = round(repo["bytes"] / 2**30, 2)
    return inventory


def reconcile(inventory: LocalInventory, catalog_path: str | Path) -> dict:
    """Compare on-disk artifacts with the shipped recommendation catalog.

    Returns the model ids the catalog recommends for which no artifact exists on
    disk, plus the artifacts that no catalog entry names.  Matching is by artifact
    filename and by catalog family name, so a partial download still matches.
    """
    path = Path(os.path.expanduser(str(catalog_path)))
    if not path.is_file():
        return {"catalog": str(path), "available": False}
    payload = json.loads(path.read_text(encoding="utf-8"))
    models = payload.get("models", payload if isinstance(payload, list) else [])
    on_disk_files = {name for a in inventory.artifacts for name in a.files}
    on_disk_families = {a.family.lower() for a in inventory.artifacts}
    present, missing = [], []
    for model in models:
        if not isinstance(model, dict):
            continue
        artifact = str(model.get("artifact") or "")
        family = str(model.get("family") or "").lower()
        family_tokens = [t for t in re.split(r"[^a-z0-9.]+", family) if t]
        family_hit = bool(family_tokens) and all(
            any(token in disk_family for disk_family in on_disk_families)
            for token in family_tokens
        )
        entry = {
            "id": model.get("id"),
            "name": model.get("name"),
            "family": model.get("family"),
            "artifact": artifact,
            "source": model.get("source"),
        }
        (present if (artifact in on_disk_files or family_hit) else missing).append(entry)
    return {
        "catalog": str(path),
        "available": True,
        "catalog_entries": len(models),
        "present": present,
        "missing": missing,
    }


def render_markdown(inventory: LocalInventory, reconciliation: dict | None = None) -> str:
    """A human table of the inventory, ordered by size."""
    totals = inventory.as_dict()["totals"]
    lines = [
        "# Local model inventory",
        "",
        f"Generated by `scripts/turbofit-inventory` from {len(inventory.roots)} root(s).",
        "",
        f"**{totals['artifacts']} artifacts · {totals['gib']:.1f} GiB**",
        "",
        "| engine | GiB | locality |",
        "|---|---:|---|",
    ]
    localities = {a.engine: a.engine_locality for a in inventory.artifacts}
    for engine, size in totals["by_engine_gib"].items():
        lines.append(f"| {engine} | {size:.1f} | {localities.get(engine, '?')} |")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "| family | file | GiB | engine | arch | quant | ctx | experts | roles | status |",
            "|---|---|---:|---|---|---|---:|---:|---|---|",
        ]
    )
    for artifact in inventory.artifacts:
        status = "ok" if artifact.complete else "**INCOMPLETE**"
        experts = (
            f"{artifact.experts_used}/{artifact.expert_count}"
            if artifact.expert_count
            else "-"
        )
        lines.append(
            "| {family} | {file} | {size:.1f} | {engine} | {arch} | {quant} | {ctx} | "
            "{experts} | {roles} | {status} |".format(
                family=artifact.family,
                file=artifact.primary_file,
                size=artifact.size_gib,
                engine=artifact.engine,
                arch=artifact.arch or "-",
                quant=artifact.quant or "-",
                ctx=artifact.context_length or "-",
                experts=experts,
                roles=",".join(artifact.roles),
                status=status,
            )
        )
    if inventory.findings:
        lines.extend(["", "## Findings", ""])
        for finding in inventory.findings:
            reclaim = (
                f" (reclaims {finding.reclaimable_bytes / 2**30:.1f} GiB)"
                if finding.reclaimable_bytes
                else ""
            )
            lines.append(f"- **{finding.severity}** · `{finding.kind}` · {finding.detail}{reclaim}")
    if reconciliation and reconciliation.get("available"):
        lines.extend(
            [
                "",
                "## Catalog reconciliation",
                "",
                f"Shipped catalog: `{reconciliation['catalog']}` "
                f"({reconciliation['catalog_entries']} entries) — "
                f"{len(reconciliation['present'])} present on disk, "
                f"{len(reconciliation['missing'])} not downloaded.",
                "",
            ]
        )
        if reconciliation["missing"]:
            lines.append("Not on disk:")
            lines.append("")
            for entry in reconciliation["missing"]:
                lines.append(f"- `{entry['id']}` — {entry['name']} ({entry['source']})")
            lines.append("")
    if inventory.hf_repos:
        lines.extend(["", "## Hugging Face cache", "", "| repo | GiB | files |", "|---|---:|---:|"])
        for repo in inventory.hf_repos[:40]:
            lines.append(f"| {repo['repo']} | {repo.get('gib', 0):.2f} | {repo['files']} |")
        lines.append("")
    return "\n".join(lines) + "\n"

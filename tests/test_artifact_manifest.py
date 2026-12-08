from __future__ import annotations

import json
import re
from pathlib import Path

from turbofit_runtime.model_catalog import ModelCatalog
from turbofit_runtime.recipes import RecipeBook

ROOT = Path(__file__).parents[1]


def test_artifact_manifest_covers_every_executable_matrix_file() -> None:
    matrix = json.loads((ROOT / "references/configuration-matrix.json").read_text())["rows"]
    book = RecipeBook.load(ROOT / "references/model-recipes.json", backend_name="cpu")
    expected: set[str] = set()
    for row in matrix:
        for component in book.resolve_catalog_configuration(row).components:
            expected.add(component.model_path)
            if component.projector_path:
                expected.add(component.projector_path)
            command = list(component.command)
            if "--model-draft" in command:
                expected.add(command[command.index("--model-draft") + 1])

    payload = json.loads((ROOT / "references/artifact-manifest.json").read_text())
    model_root = Path.home() / "Models/storage/gguf"
    expected_destinations = {str(Path(path).relative_to(model_root)) for path in expected}
    actual = {item["destination"] for item in payload["artifacts"]}

    # A recipe names the shard the engine is pointed at; llama.cpp loads the whole shard set. The
    # manifest tracks every shard, so a `-00002-of-00002` sibling of a named destination is covered by
    # that destination -- otherwise this test demands the impossible choice between an incompletely
    # pinned checkpoint and a false failure.
    def shard_sibling_of_expected(destination: str) -> bool:
        name = Path(destination).name
        pattern = re.search(r"-\d{5}-of-\d{5}\.gguf$", name)
        if pattern is None:
            return False
        stem = name[: pattern.start()]
        return any(
            Path(other).parent == Path(destination).parent and Path(other).name.startswith(stem + "-")
            for other in expected_destinations
        )
    mlx_destinations = {
        item["destination"]
        for item in payload["artifacts"]
        if "qwen3-8-27b-uncensored-mlx-8bit" in item.get("families", [])
    }
    # Catalog entries tracked in the manifest before their recipe rows are
    # automatable: MiniMax M3 has no local matrix row, and Darwin 180B RSI
    # is a PLE/SSD-streamed checkpoint awaiting its dedicated runtime flavor.
    known_non_matrix_repos = {
        "unsloth/MiniMax-M3-GGUF",
        "Baekpica/Darwin-180B-RSI-Mixed-Quant-GGUF",
        # POCKET Darwin: llama.cpp-intended UD-Q4_K_XL shards, served by
        # Strata with an index-only pack (docs/pocket-darwin-strata.md).
        "FINAL-Bench/POCKET-Darwin-180B-GGUF",
        # vLLM serves the checkpoint directory as a unit; the manifest tracks it
        # with a snapshot digest rather than one row per safetensors shard.
        "thinkingmachines/Inkling-2-Small",
    }
    known_non_matrix_destinations = {
        item["destination"]
        for item in payload["artifacts"]
        if item.get("repo_id") in known_non_matrix_repos
    }

    assert payload["schema"] == "turbofit.artifact-manifest/v1"
    assert expected_destinations <= actual
    shard_siblings = {destination for destination in actual if shard_sibling_of_expected(destination)}
    assert actual == expected_destinations | known_non_matrix_destinations | mlx_destinations | shard_siblings
    assert mlx_destinations
    assert all(
        len(item["sha256"]) == 64
        or (
            item["sha256"].startswith("snapshot:")
            and len(item["sha256"].removeprefix("snapshot:")) == 40
        )
        for item in payload["artifacts"]
    )
    assert all(len(item["revision"]) == 40 for item in payload["artifacts"])
    assert all(item["size_bytes"] > 0 for item in payload["artifacts"])


def test_model_catalog_pins_every_source_revision() -> None:
    catalog = ModelCatalog.load(ROOT / "references/model-catalog.json")

    # 86, not 87: LiquidAI/LFM2.5-24B-A2B-GGUF@7be3a8c 404s at the pinned revision -- the repo is gone
    # upstream, so the family could never be fetched or measured and was retired rather than left in the
    # catalog as a name that resolves to nothing. The count is asserted exactly so a silent deletion or a
    # silent addition both fail here.
    assert len(catalog.models) == 86  # Carwin Nano's two aux-only entries retired: Maple is the only auxiliary
    assert all(len(model.revision) == 40 for model in catalog.models)



def test_drafter_artifacts_are_fully_pinned_and_owned_by_one_family() -> None:
    """Speculative-decoding drafters obey the same pinning rules as base weights.

    This replaces a lookup for `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`, which stopped existing when the
    qwen3-8-27b-q4-dflash2 family was retired -- the test had been raising StopIteration ever since, so
    it guarded nothing. The invariants it should have enforced are stated here instead: a drafter is
    immutable (40-hex revision, sha256) and belongs to exactly one family, so it can never leak into
    another model's footprint or be served from an unpinned float.
    """
    manifest = json.loads((ROOT / "references/artifact-manifest.json").read_text())
    drafters = [
        item
        for item in manifest["artifacts"]
        if "dflash" in item["path"].lower() or "draft" in item["path"].lower() or "mtp" in item["path"].lower()
    ]
    for item in drafters:
        assert len(item["revision"]) == 40, item["path"]
        assert len(item["sha256"]) == 64, item["path"]
        assert len(item["families"]) == 1, item["path"]

    # Bonsai's dspark heads are drafters too, and must never be attributed to the retired Qwen3.8-27B
    # families: the old test's whole point was keeping those lineages apart.
    bonsai = [item for item in manifest["artifacts"] if "Bonsai-27B-dspark" in item["path"]]
    assert bonsai
    assert all("qwen3-8-27b" not in item["families"] for item in bonsai)

    # The retired family must not come back half-pinned: no artifact may claim it without a revision.
    retired = "qwen3-8-27b-q4-dflash2"
    for item in manifest["artifacts"]:
        if retired in (item.get("families") or []):
            raise AssertionError(f"retired family {retired} re-added by {item['path']}")

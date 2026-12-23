from __future__ import annotations

import json
from pathlib import Path

import pytest

from turbofit_runtime.model_catalog import (
    CONTEXTS,
    ModelCatalog,
    ModelVariant,
    build_configuration_matrix,
    validate_configuration_matrix,
)

ROOT = Path(__file__).parents[1]
CATALOG_PATH = ROOT / "references" / "model-catalog.json"
MATRIX_PATH = ROOT / "references" / "configuration-matrix.json"


def test_catalog_has_every_requested_main_and_auxiliary_variant() -> None:
    catalog = ModelCatalog.load(CATALOG_PATH)
    assert len(catalog.main_models) == 104
    maple = next(item for item in catalog.main_models if item.id == "maple-preview-tq2")
    assert maple.source == "https://huggingface.co/stamsam/maple-preview-gguf"
    assert maple.revision == "0afcb98771d39ab4de25252ee006ea9f9eab1920"
    assert maple.artifact == "maple-tq2_0.gguf"
    assert maple.quantization == "TQ2_0"
    assert maple.runtime_features == ("maple",)
    assert maple.supported_contexts == (65536, 131072)
    gsq_rco = next(item for item in catalog.main_models if item.id == "qwen3-8-27b-gsq-rco-iq3s")
    assert gsq_rco.source == "https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF"
    assert gsq_rco.upstream_source == "https://huggingface.co/Qwen/Qwen3.8-27B"
    assert gsq_rco.quantization == "GSQ-RCO-IQ3_S"
    assert catalog.contexts == CONTEXTS
    assert catalog.auxiliary_options == ("maple-preview-tq2",)
    assert all(item.source.startswith("https://huggingface.co/") for item in catalog.models)


def test_auxiliary_options_are_concrete_models_only() -> None:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    for bogus in (
        ["maple-preview-tq2", "auto"],
        ["auto"],
        ["not-a-catalog-model"],
        ["maple-preview-tq2", "maple-preview-tq2"],
        [],
    ):
        raw["auxiliary_options"] = bogus
        with pytest.raises(ValueError):
            ModelCatalog(
                models=tuple(ModelVariant.from_mapping(item) for item in raw["models"]),
                contexts=tuple(raw["contexts"]),
                auxiliary_options=tuple(raw["auxiliary_options"]),
            ).validate()


def test_complete_matrix_is_generated_not_hand_maintained() -> None:
    catalog = ModelCatalog.load(CATALOG_PATH)
    matrix = json.loads(MATRIX_PATH.read_text())
    validate_configuration_matrix(matrix, catalog)
    expected = 354
    assert len(matrix["rows"]) == expected
    assert len({item["id"] for item in matrix["rows"]}) == expected
    assert {item["context"] for item in matrix["rows"]} == set(CONTEXTS)
    assert {item["auxiliary"] for item in matrix["rows"]} == {"maple-preview-tq2"}


def test_matrix_rejects_missing_configuration() -> None:
    catalog = ModelCatalog.load(CATALOG_PATH)
    matrix = build_configuration_matrix(catalog)
    matrix["rows"].pop()
    with pytest.raises(ValueError, match="stale or incomplete"):
        validate_configuration_matrix(matrix, catalog)

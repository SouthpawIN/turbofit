"""On-disk model inventory: completeness, duplicates, engine mapping."""
from __future__ import annotations

import json
import struct

import pytest

from turbofit_runtime.local_inventory import (
    quant_of,
    reconcile,
    render_markdown,
    scan,
)

MIB = 2**20


def _gguf_string(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _gguf_value(value: object) -> bytes:
    if isinstance(value, bool):
        return struct.pack("<I", 7) + struct.pack("<?", value)
    if isinstance(value, int):
        return struct.pack("<I", 5) + struct.pack("<i", value)
    if isinstance(value, str):
        return struct.pack("<I", 8) + _gguf_string(value)
    raise TypeError(value)


def write_gguf(path, tensors, metadata=None, *, alignment: int = 32):
    """A minimal well-formed GGUF v3 with sparse tensor data (no real disk cost)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"general.architecture": "test", **(metadata or {})}
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", len(payload) + 1)
    for key, value in payload.items():
        out += _gguf_string(key) + _gguf_value(value)
    out += _gguf_string("general.alignment") + _gguf_value(alignment)
    offsets, running = [], 0
    for _name, size in tensors:
        offsets.append(running)
        running += size
    for (name, _size), offset in zip(tensors, offsets):
        out += _gguf_string(name)
        out += struct.pack("<I", 2)
        out += struct.pack("<QQ", 1, 1)
        out += struct.pack("<I", 0)
        out += struct.pack("<Q", offset)
    out += b"\0" * ((-len(out)) % alignment)
    with path.open("wb") as handle:
        handle.write(bytes(out))
        handle.truncate(len(out) + running)
    return path


def _shard(model_dir, stem, index, count, *, metadata=None, size=MIB):
    name = f"{stem}-{index:05d}-of-{count:05d}.gguf"
    return write_gguf(
        model_dir / name,
        [("blk.0.attn_q.weight", size)],
        metadata=metadata,
    )


def test_quant_of_prefers_longest_tag():
    assert quant_of("Model-UD-Q4_K_XL-00001-of-00004.gguf") == "UD-Q4_K_XL"
    assert quant_of("Model-IQ3_XXS.gguf") == "IQ3_XXS"
    assert quant_of("Model-BF16.gguf") == "BF16"
    assert quant_of("Model.gguf") == ""


def test_complete_shard_set_is_not_flagged(tmp_path):
    model = tmp_path / "Complete-27B"
    for index in (1, 2, 3):
        _shard(model, "Complete-27B-Q4_K_M", index, 3)
    inventory = scan([tmp_path])
    assert len(inventory.artifacts) == 1
    artifact = inventory.artifacts[0]
    assert artifact.complete
    assert artifact.issues == []
    assert len(artifact.files) == 3


def test_missing_shard_makes_the_set_unloadable(tmp_path):
    model = tmp_path / "Broken-27B"
    for index in (1, 2, 4):
        _shard(model, "Broken-27B-Q4_K_M", index, 4)
    inventory = scan([tmp_path])
    artifact = inventory.artifacts[0]
    assert not artifact.complete
    assert artifact.issues == ["missing-shard 00003 of 00004"]
    critical = [f for f in inventory.findings if f.severity == "critical"]
    assert [f.kind for f in critical] == ["incomplete-download"]


def test_a_lone_final_shard_is_incomplete(tmp_path):
    """One shard that names itself 7 of 7 means six shards are absent."""
    model = tmp_path / "Partial"
    _shard(model, "Partial-Q3_K_M", 7, 7)
    inventory = scan([tmp_path])
    artifact = inventory.artifacts[0]
    assert not artifact.complete
    assert artifact.issues == ["missing-shard 00001-00006 of 00007"]


def test_identical_weights_under_two_names_are_a_duplicate(tmp_path):
    """Republishing a GGUF with a new general.name changes bytes, not tensors."""
    first = tmp_path / "vendor-a"
    second = tmp_path / "vendor-b"
    gib = 1024 * MIB
    for index in (1, 2):
        _shard(first, "Weights-UD-Q4_K_XL", index, 2, size=gib)
        # Same tensor sizes, one extra metadata byte shifts the file length.
        _shard(
            second,
            "Weights-UD-Q4_K_XL",
            index,
            2,
            size=gib,
            metadata={"general.name": "renamed"},
        )
    inventory = scan([tmp_path])
    duplicates = [f for f in inventory.findings if f.kind == "duplicate-model"]
    assert len(duplicates) == 1
    assert duplicates[0].reclaimable_bytes >= 2 * gib


def test_audiocpp_gguf_maps_to_audio_cpp_engine(tmp_path):
    model = tmp_path / "Soprano-1.1-80M-GGUF"
    write_gguf(
        model / "soprano-1.1-80m-q8_0.gguf",
        [("blk.0.attn_q.weight", MIB)],
        metadata={"general.architecture": "audiocpp", "general.name": "Soprano 1.1"},
    )
    artifact = scan([tmp_path]).artifacts[0]
    assert artifact.engine == "audio.cpp"
    assert artifact.engine_locality == "native-cpp"
    assert artifact.roles == ["main"]


def test_moe_metadata_and_roles_come_from_the_header(tmp_path):
    model = tmp_path / "MoE-35B"
    write_gguf(
        model / "MoE-35B-Q4_K_M.gguf",
        [("blk.0.ffn_gate_exps.weight", MIB)],
        metadata={
            "general.architecture": "qwen35moe",
            "qwen35moe.context_length": 262144,
            "qwen35moe.expert_count": 128,
            "qwen35moe.expert_used_count": 8,
        },
    )
    write_gguf(
        model / "mmproj-MoE-35B-BF16.gguf",
        [("mm.0.weight", MIB)],
        metadata={"general.architecture": "clip"},
    )
    inventory = scan([tmp_path])
    main = next(a for a in inventory.artifacts if a.arch == "qwen35moe")
    assert main.context_length == 262144
    assert (main.expert_count, main.experts_used) == (128, 8)
    assert main.engine == "llama.cpp"
    projector = next(a for a in inventory.artifacts if a.arch == "clip")
    assert projector.roles == ["vision-projector"]
    assert projector.engine_locality == "companion"


def test_engine_test_fixtures_are_excluded_by_default(tmp_path):
    fixture = tmp_path / "runtime" / "third_party" / "llama.cpp" / "models"
    write_gguf(fixture / "stories260K.gguf", [("t", MIB)])
    real = tmp_path / "Real-7B"
    write_gguf(real / "Real-7B-Q4_K_M.gguf", [("t", MIB)])
    assert [a.family for a in scan([tmp_path]).artifacts] == ["Real-7B"]
    widened = scan([tmp_path], include_fixtures=True)
    assert len(widened.artifacts) == 2


def test_directory_with_metadata_but_no_weights_is_critical(tmp_path):
    hollow = tmp_path / "whisper-large-v3-GGUF" / ".cache" / "huggingface"
    hollow.mkdir(parents=True)
    (hollow / "download").mkdir()
    inventory = scan([tmp_path])
    critical = [f for f in inventory.findings if f.kind == "empty-model-dir"]
    assert len(critical) == 1
    assert "whisper-large-v3-GGUF" in critical[0].detail


def test_aborted_tmp_download_reports_reclaimable_space(tmp_path):
    staging = tmp_path / "Model.tmp" / "blob"
    staging.mkdir(parents=True)
    (staging / "part").write_bytes(b"x" * 4096)
    inventory = scan([tmp_path])
    aborted = [f for f in inventory.findings if f.kind == "aborted-download"]
    assert len(aborted) == 1
    assert aborted[0].reclaimable_bytes == 4096


def test_reconcile_reports_catalog_entries_missing_from_disk(tmp_path):
    model = tmp_path / "Bonsai-27B"
    write_gguf(model / "Bonsai-27B-Q4_K_M.gguf", [("t", MIB)])
    catalog = tmp_path / "model-catalog.json"
    catalog.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "bonsai-27b",
                        "name": "Bonsai 27B",
                        "family": "Bonsai",
                        "artifact": "Bonsai-27B-Q4_K_M.gguf",
                        "source": "prism-ml/Bonsai-27B-gguf",
                    },
                    {
                        "id": "underdog-27b",
                        "name": "Underdog 27B",
                        "family": "Underdog",
                        "artifact": "Underdog-27B-Q4_K_M.gguf",
                        "source": "acme/Underdog-27B-GGUF",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    comparison = reconcile(scan([tmp_path]), catalog)
    assert comparison["catalog_entries"] == 2
    assert [e["id"] for e in comparison["present"]] == ["bonsai-27b"]
    assert [e["id"] for e in comparison["missing"]] == ["underdog-27b"]


def test_reconcile_without_a_catalog_is_not_an_error(tmp_path):
    write_gguf(tmp_path / "Real-7B" / "Real-7B.gguf", [("t", MIB)])
    comparison = reconcile(scan([tmp_path]), tmp_path / "absent.json")
    assert comparison["available"] is False


def test_markdown_marks_incomplete_sets(tmp_path):
    model = tmp_path / "Broken-27B"
    _shard(model, "Broken-27B-Q4_K_M", 1, 2)
    inventory = scan([tmp_path])
    report = render_markdown(inventory, reconcile(inventory, tmp_path / "absent.json"))
    assert "Broken-27B" in report
    assert "INCOMPLETE" in report
    assert "## Findings" in report


def test_payload_is_json_serialisable(tmp_path):
    model = tmp_path / "Real-7B"
    write_gguf(model / "Real-7B-Q4_K_M.gguf", [("t", 4 * MIB)])
    payload = scan([tmp_path]).as_dict()
    assert payload["schema"] == "turbofit.local-inventory/v1"
    assert payload["totals"]["artifacts"] == 1
    assert json.loads(json.dumps(payload))["artifacts"][0]["size_bytes"] > 0

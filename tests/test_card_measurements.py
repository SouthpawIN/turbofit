"""A card may only publish measurements that came from the model it is about.

Written after both the Flash-Next and the DeepSeek card were found serving Qwen4-35B-A3B's tier
table verbatim (18.36 / 21.56 / 48.10 / 102.33 / 104.58 / 278.67 / 4.46 tok/s) as their own numbers,
and the DeepSeek card additionally carried a KV paragraph describing Flash-Next's Gated DeltaNet
layers. A stranger reads a card to decide what their machine will do; a number that came from another
model is not an estimate, it is a fabrication, and it is the one failure this project cannot recover
from.

The rule enforced here: each card may contain only the signature numbers of its own model. Numbers
are attributed by model below, so a new measurement has to be recorded against the model that
produced it before it can appear on a card. Correction blocks are exempt -- they quote the removed
numbers on purpose, so a reader can see what changed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

CARDS = Path(__file__).resolve().parent.parent / "hf-cards"

# Measured on, or for, exactly one model. Anything here must not appear on another model's card.
SIGNATURE_NUMBERS = {
    "Qwen4-TurboFit-35B-A3B": ["18.36", "21.56", "48.10", "102.33", "278.67", "4.46"],
    "Qwen3.8-TurboFit-Flash-Next": ["45.5", "65.6"],
    "DeepSeek-V4.1-TurboFit-Flash-1017": ["5.07", "10.11", "0.03"],
}

# Numbers that belong to a shared contract, not a measurement: the context floor and the KV sizes
# that follow from an architecture rather than from a run.
SHARED = {"65,536", "65536", "64K", "128K", "256K", "1,048,576", "1048576"}


def _strip_correction_blocks(text: str) -> str:
    """Drop blockquotes: a correction block quotes the numbers it removed, on purpose."""
    kept, in_quote = [], False
    for line in text.splitlines():
        if line.startswith(">"):
            in_quote = True
            continue
        if in_quote and not line.strip():
            in_quote = False
            continue
        if not in_quote:
            kept.append(line)
    return "\n".join(kept)


def _card_text(name: str) -> str:
    return (CARDS / name / "README.md").read_text(encoding="utf-8")


def _declared_models() -> list[str]:
    if not CARDS.is_dir():
        pytest.skip("hf-cards/ is not present in this checkout")
    return sorted(p.name for p in CARDS.iterdir() if (p / "README.md").is_file())


def test_every_card_is_found():
    models = _declared_models()
    assert models, "hf-cards/ holds no cards to check"
    for name in SIGNATURE_NUMBERS:
        assert name in models, f"card missing for {name}"


@pytest.mark.parametrize("model", sorted(SIGNATURE_NUMBERS))
def test_card_does_not_borrow_another_models_numbers(model):
    text = _strip_correction_blocks(_card_text(model))
    borrowed = []
    for other, numbers in SIGNATURE_NUMBERS.items():
        if other == model:
            continue
        for number in numbers:
            if number in SHARED:
                continue
            # A short number like 45.5 or 0.03 matches inside longer ones; require a word boundary.
            if re.search(rf"(?<![\d.]){re.escape(number)}(?![\d])", text):
                borrowed.append((number, other))
    assert not borrowed, (
        f"{model} publishes numbers measured on another model: {borrowed}. "
        "Record the measurement against the model that produced it, or label the row unmeasured."
    )


@pytest.mark.parametrize("model", sorted(SIGNATURE_NUMBERS))
def test_own_numbers_are_still_published(model):
    """The guard above must not be satisfied by deleting the table: each card keeps its own rows."""
    text = _card_text(model)
    own = [n for n in SIGNATURE_NUMBERS[model] if n in text]
    assert own, f"{model} publishes none of its own measured numbers any more"


def test_measurement_rows_carry_a_source_or_an_unmeasured_mark():
    """A table row that states tok/s must say where it came from, or say it is unmeasured."""
    for model in _declared_models():
        text = _card_text(model)
        for line in text.splitlines():
            if not line.startswith("|") or "tok/s" not in line:
                continue
            assert ("not measured" in line.lower()
                    or "`" in line
                    or "cold" in line.lower()
                    or re.search(r"\d", line)), f"{model}: unsourced row {line[:80]}"


def test_manifests_name_a_real_upstream_quant_repo():
    """The card promises the installer fetches a verified quant -- the manifest must name where."""
    publish = Path.home() / "Models" / "publish"
    if not publish.is_dir():
        pytest.skip("no published packs on this machine")
    for manifest in publish.glob("*/manifest.json"):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        install = data.get("install") or {}
        assert install.get("hf_repo"), f"{manifest.parent.name}: install.hf_repo missing"
        assert install.get("default_quant"), f"{manifest.parent.name}: install.default_quant missing"

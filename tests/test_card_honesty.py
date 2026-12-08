"""A Hugging Face card is a promise about files. Check it offline.

`hf-cards/*/README.md` is what a stranger reads before downloading dozens of gigabytes, and its
"what is in this repo" section names concrete paths. Those paths have lied before: all three cards
advertised `engine/colibri-qwen38` and `engine/colibri-deepseek_v41`, binaries that exist in no repo
and nowhere on disk, so anyone looking for the C engine found a 404 (or, worse, concluded the engine
shipped and that their own download was broken).

The check runs against `hf-cards/inventory.json`, a snapshot of the live Hub listings written by
`scripts/audit-hf-cards --refresh`, so the test needs no network and still fails the moment a card
names something the Hub does not serve. Refresh the snapshot in the same commit as any upload that
adds or removes files.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
CARDS = ROOT / "hf-cards"
INVENTORY = CARDS / "inventory.json"
CLAIM_RE = re.compile(r"`((?:weights|adapters|engine)/[A-Za-z0-9._-]+/?)`")
TOP_LEVEL = ("install.sh", "HASHES.sha256", "manifest.json")
LADDER = ("128K", "256K", "1M")


def _cards() -> list[Path]:
    return sorted(path for path in CARDS.iterdir() if (path / "README.md").is_file())


def _inventory() -> dict[str, dict]:
    return json.loads(INVENTORY.read_text())["repos"]


def test_every_card_has_a_hub_inventory_snapshot() -> None:
    listed = set(_inventory())
    on_disk = {card.name for card in _cards()}
    assert on_disk == listed, f"snapshot is stale: re-run scripts/audit-hf-cards --refresh ({on_disk ^ listed})"


def test_no_card_names_a_file_the_hub_does_not_serve() -> None:
    inventory = _inventory()
    missing: list[str] = []
    for card in _cards():
        served = set(inventory[card.name]["names"]) | {"README.md", ".gitattributes"}
        text = (card / "README.md").read_text()
        for claim in sorted(set(CLAIM_RE.findall(text))):
            if claim.endswith("/"):
                if not any(name.startswith(claim) for name in served):
                    missing.append(f"{card.name}: {claim} has no files")
            elif claim not in served:
                missing.append(f"{card.name}: {claim}")
        for required in TOP_LEVEL:
            if f"`{required}`" in text and required not in served:
                missing.append(f"{card.name}: {required}")
    assert not missing, "cards promise files the Hub does not serve: " + ", ".join(missing)


def test_every_served_quant_is_documented_on_its_card() -> None:
    inventory = _inventory()
    undocumented: list[str] = []
    for card in _cards():
        served = {
            name.split("/", 1)[1].split("/", 1)[0]
            for name in inventory[card.name]["names"]
            if name.startswith("weights/")
        }
        text = (card / "README.md").read_text()
        documented = set(re.findall(r"`weights/([A-Za-z0-9._-]+)/`", text))
        undocumented += [f"{card.name}: weights/{quant}/" for quant in sorted(served - documented)]
    assert not undocumented, "undocumented downloads: " + ", ".join(undocumented)


def test_cards_state_the_context_ladder() -> None:
    """§1.6: the ladder climbs. Banner parity and "64K only" live in test_card_banners.py;
    what is checked here is that an above-64K rung is named and nothing is promised for later."""
    for card in _cards():
        text = (card / "README.md").read_text()
        assert any(rung in text for rung in LADDER), f"{card.name}: no 128K/256K/1M rung"
        assert "coming soon" not in text.lower(), f"{card.name}: promises something as coming soon"


def test_an_incomplete_pack_says_so_out_loud() -> None:
    """Four components per pack; a pack missing one must name the gap, not stay quiet."""
    inventory = _inventory()
    honest = re.compile(
        r"not included|no c engine|no harness adapter|no loop adapter|incomplete|"
        r"not on board|does not ship|ships the TurboFit layer|fetch|not in this pack|"
        r"installs? (?:a|the) verified quant",
        re.I,
    )
    silent: list[str] = []
    for card in _cards():
        names = inventory[card.name]["names"]
        text = (card / "README.md").read_text()
        missing = [
            label
            for label, present in {
                "quants": any(n.startswith("weights/") for n in names),
                "C engine": any(n.startswith("engine/") and "colibri" in n for n in names),
                "loop adapter": any(n.startswith("adapters/") and "loop" in n for n in names),
                "harness adapter": any(n.startswith("adapters/") and "harness" in n for n in names),
            }.items()
            if not present
        ]
        if missing and not honest.search(text):
            silent.append(f"{card.name}: missing {', '.join(missing)}")
    assert not silent, "packs are incomplete without saying so: " + ", ".join(silent)

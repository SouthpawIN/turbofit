"""docs/GOALS.md §8: every Hugging Face card must look like the same product as the repo.

The banners on the three cards are a **copy** of the README's support block, not a re-typed
variant, and TurboFit is named at the top of the card before the model is described. Both rules
were written down and both quietly drifted anyway — the cards ended up with a hand-written
one-liner ending and a model-first heading. A promise in a document does not survive; a failing
test does. The card copies live in `hf-cards/`, so this runs without Hugging Face credentials.
"""

from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CARDS = ROOT / "hf-cards"

SUPPORT_HEADING = "## Support the work"
REPO_LINK = "github.com/SouthpawIN/turbofit"
# Phrases the goal document explicitly bans from shipped surfaces.
STALE_PHRASES = ("64K only", "64k only")


def _support_block(text: str) -> str:
    """The README's support section, from its heading to the next `## ` or EOF."""
    start = text.index(SUPPORT_HEADING)
    tail = text[start + len(SUPPORT_HEADING):]
    nxt = re.search(r"\n## ", tail)
    block = text[start:start + len(SUPPORT_HEADING) + (nxt.start() if nxt else len(tail))]
    return block.strip()


def _body(text: str) -> str:
    """Card text with YAML frontmatter removed."""
    return re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S).lstrip()


def _cards() -> list[pathlib.Path]:
    return sorted(CARDS.glob("*/README.md"))


def test_cards_are_versioned() -> None:
    cards = _cards()
    assert cards, "no card copies found under hf-cards/ — nothing to check means nothing is enforced"
    assert len(cards) == 3, f"expected the three shipped cards, found {[c.parent.name for c in cards]}"


@pytest.mark.parametrize("card", _cards(), ids=lambda p: p.parent.name)
def test_card_banner_is_readme_block_verbatim(card: pathlib.Path) -> None:
    want = _support_block((ROOT / "README.md").read_text())
    assert _support_block(card.read_text()) == want, (
        f"{card.parent.name}: the support block drifted from README.md. Copy the block in, "
        "do not re-type it (§8)."
    )


@pytest.mark.parametrize("card", _cards(), ids=lambda p: p.parent.name)
def test_card_names_turbofit_before_the_model(card: pathlib.Path) -> None:
    body = _body(card.read_text())
    first = body.splitlines()[0]
    assert first.startswith("# TurboFit —"), f"{card.parent.name}: card opens with {first!r}, not TurboFit (§8.1)"
    head = "\n".join(body.splitlines()[:8])
    assert REPO_LINK in head, f"{card.parent.name}: no TurboFit repo link in the first lines (§8.1)"


@pytest.mark.parametrize("card", _cards(), ids=lambda p: p.parent.name)
def test_card_has_no_stale_status(card: pathlib.Path) -> None:
    low = card.read_text().lower()
    for phrase in STALE_PHRASES:
        assert phrase.lower() not in low, (
            f"{card.parent.name}: contains {phrase!r}; the ladder starts at 64K and climbs (§1.6, §10)"
        )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))

"""The cards promise a one-command installer; these tests make that promise checkable.

The failure this exists for: three live Hugging Face cards said "the engine and a one-command
installer are included", and no pack on disk contained an installer at all. Prose that describes a
file is not the file. So the pack's installer is pinned here — same bytes as the repo copy, a manifest
that gives it real upstream data, and a card that shows the actual command.

Packs live outside the repo (~/Models/publish); when they are absent these tests skip rather than
fail, so the suite still runs on a machine that only has the repo.
"""
import hashlib
import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
PUBLISH = pathlib.Path.home() / "Models" / "publish"
INSTALLER = REPO / "scripts" / "turbofit-install"
PACKS = [
    "Qwen4-TurboFit-35B-A3B",
    "Qwen3.8-TurboFit-Flash-Next",
    "DeepSeek-V4.1-TurboFit-Flash-1017",
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(name):
    return PUBLISH / name


def present(name):
    p = pack(name)
    if not p.is_dir():
        pytest.skip(f"pack not built on this machine: {p}")
    return p


def test_repo_installer_exists_and_is_executable():
    assert INSTALLER.is_file(), "scripts/turbofit-install is the installer the packs ship"
    assert INSTALLER.stat().st_mode & 0o111, "installer must be executable as shipped"


def test_installer_never_assumes_a_vendor():
    """§1.8: no NVIDIA-exclusive path in shared code. The scan must have every branch."""
    body = INSTALLER.read_text()
    for probe in ("nvidia-smi", "mem_info_vram_total", "Darwin", "/proc/meminfo"):
        assert probe in body, f"scan missing {probe}"
    assert "-ngl" in body and "VRAM_GIB\" -eq 0" in body, "a box with no GPU must get -ngl 0"


def test_installer_enforces_the_64k_floor():
    """§1.6: 64K is the floor on every device, never 32K."""
    body = INSTALLER.read_text()
    assert "CTX_FLOOR=65536" in body
    assert "32768" not in body, "the floor must not regress to 32K"


def test_installer_proves_with_a_real_completion():
    """§9: /v1/models answering is not done; one completion must return tokens."""
    body = INSTALLER.read_text()
    assert "/v1/models" in body and "/v1/completions" in body
    assert "PROVEN" in body


@pytest.mark.parametrize("name", PACKS)
def test_pack_ships_the_installer_bytes_identical(name):
    p = present(name)
    shipped = p / "install.sh"
    assert shipped.is_file(), f"{name} claims an installer and ships none"
    assert shipped.stat().st_mode & 0o111
    assert sha256(shipped) == sha256(INSTALLER), f"{name}/install.sh drifted from scripts/turbofit-install"


@pytest.mark.parametrize("name", PACKS)
def test_manifest_gives_the_installer_real_upstream_data(name):
    p = present(name)
    m = json.loads((p / "manifest.json").read_text())
    inst = m.get("install")
    assert inst, f"{name}: manifest has no install section, so the installer cannot fetch anything"
    assert inst["script"] == "install.sh"
    for key in ("hf_repo", "default_quant", "quant_gib", "hf_include"):
        assert inst.get(key), f"{name}: install.{key} missing"
    assert "/" in inst["hf_repo"] and inst["hf_repo"].count("/") == 1, "hf_repo must be org/name"
    assert isinstance(inst["quant_gib"], int) and inst["quant_gib"] > 0


@pytest.mark.parametrize("name", PACKS)
def test_manifest_hash_covers_the_installer(name):
    p = present(name)
    m = json.loads((p / "manifest.json").read_text())
    assert m["hashes"]["install.sh"] == sha256(p / "install.sh")
    assert m["sizes_bytes"]["install.sh"] == (p / "install.sh").stat().st_size
    assert "install.sh" in (p / "HASHES.sha256").read_text()


@pytest.mark.parametrize("name", PACKS)
def test_card_shows_the_command_it_promises(name):
    p = present(name)
    card = (p / "README.md").read_text()
    assert "./install.sh" in card, f"{name}: card talks about an installer without showing the command"
    assert "is not proof" in card or "proving" in card, f"{name}: card should state that a completion is the proof"


@pytest.mark.parametrize("name", PACKS)
def test_repo_card_copy_matches_the_published_pack(name):
    p = present(name)
    mirror = REPO / "hf-cards" / name / "README.md"
    assert mirror.is_file(), f"hf-cards/{name}/README.md missing"
    assert sha256(mirror) == sha256(p / "README.md"), "the versioned card must match what was uploaded"

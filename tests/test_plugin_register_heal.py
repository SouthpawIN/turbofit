"""Pin the two independent registration heals (issue #48).

Merge 54eb896 dropped ``ensure_provider_registered`` from ``plugin_tools`` while
``__init__.py`` kept importing it in the same ``try`` block as
``activate_slash_commands()``. One missing name then silently disabled BOTH
heals on every ``register()``, so fresh homes lost ``providers.turbofit`` and
``/turbofit``. Main has since split the blocks; these tests keep them
independent and keep the provider row landing on fresh homes.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]


class _Ctx:
    def __init__(self) -> None:
        self.commands: list[tuple] = []

    def register_command(self, *args, **kwargs) -> None:
        self.commands.append(args)

    def register_skill(self, *args, **kwargs) -> None:
        pass

    def register_tool(self, *args, **kwargs) -> None:
        pass


def _load_plugin_module():
    spec = importlib.util.spec_from_file_location(
        "turbofit_plugin",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _plugin_tools() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("plugin_tools", ROOT / "plugin_tools.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tools_still_define_the_registration_heal() -> None:
    """Merge 54eb896 deleted the symbol; the import must never dangle again."""
    assert hasattr(_plugin_tools(), "ensure_provider_registered")


def test_register_writes_the_provider_into_every_scratch_home(
    tmp_path, monkeypatch
) -> None:
    """A Hermes home with one profile and no Turbofit provider anywhere."""
    from plugin_tools import hermes_homes

    home = tmp_path / "hermes"
    profile = home / "profiles" / "turbosouth"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("model: turbosouth-only\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))

    _load_plugin_module().register(_Ctx())

    assert len(hermes_homes(home)) >= 2
    for candidate in (home, profile):
        config = yaml.safe_load((candidate / "config.yaml").read_text(encoding="utf-8"))
        assert "turbofit" in config["providers"], candidate


def test_register_keeps_publishing_slash_commands_when_the_heal_name_is_missing(
    tmp_path, monkeypatch
) -> None:
    """The 54eb896 regression: one dangling heal name must silence nothing.

    The old code joined both imports in one ``try`` under ``register()``; a
    missing ``ensure_provider_registered`` raised before either call ran, so
    ``/turbofit`` disappeared from every home. The stub replaces the plugin's
    own relative-import target with the missing-symbol shape.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))

    real = _plugin_tools()
    stub = types.ModuleType("turbofit_plugin.plugin_tools")
    activation_calls = []

    def _recorder(*args, **kwargs):
        activation_calls.append(True)
        return real.activate_slash_commands(*args, **kwargs)

    stub.__dict__.update({
        key: value
        for key, value in real.__dict__.items()
        if key != "ensure_provider_registered"
    })
    stub.activate_slash_commands = _recorder
    monkeypatch.setitem(sys.modules, "turbofit_plugin.plugin_tools", stub)

    ctx = _Ctx()
    _load_plugin_module().register(ctx)

    assert any(args[0] == "turbofit" for args in ctx.commands)
    # The fan-out heal is independent: a missing provider-heal name must not
    # stop the slash-command publication into every Hermes home.
    assert activation_calls, "activate_slash_commands() was skipped"

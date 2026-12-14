"""Checks scml_agents/compatibility.json against the package and the installed SCML (cheap: no worlds run)."""

import subprocess
import sys

import pytest

from scml_agents import compatibility_table, compatible_agents, get_agents
from tests.compat_table import own_definitions, rule_groups


def _all_names() -> set[str]:
    return set(get_agents("all", track="any", as_class=False))


def test_table_covers_exactly_the_registered_agents():
    table = set(compatibility_table()["agents"])
    names = _all_names()
    assert not names - table, f"agents missing from the table: {sorted(names - table)}"
    assert not table - names, f"unknown agents in the table: {sorted(table - names)}"


def test_table_worlds_are_the_rule_groups_of_the_installed_scml():
    """A world class that starts defining something of its own starts a new rule group: regenerate."""
    groups = {
        f"{fam}:{root}": years
        for fam, fam_groups in rule_groups().items()
        for root, years in fam_groups.items()
    }
    recorded = {k: w["years"] for k, w in compatibility_table()["worlds"].items()}
    assert recorded == groups, (
        "SCML's world classes changed: run `python -m tests.compat_table run` and `build`"
    )


def test_group_members_define_nothing_of_their_own():
    import importlib

    from tests.compat_table import FAMILIES

    for fam, fam_groups in rule_groups().items():
        mod_name, pattern = FAMILIES[fam]
        mod = importlib.import_module(mod_name)
        for root, years in fam_groups.items():
            for y in years:
                if y != root:
                    assert not own_definitions(getattr(mod, pattern.format(y))), (
                        fam,
                        y,
                    )


@pytest.mark.parametrize("year", [2019, 2020, 2021, 2023, 2024, 2026, 2027])
@pytest.mark.parametrize("game", [None, "oneshot", "std"])
def test_get_agents_compatible_with(year, game):
    if year < 2020 and game == "oneshot":
        pytest.skip("no oneshot world in 2019")
    ok = set(compatible_agents(year, game))
    got = get_agents(
        "all", track="any", compatible_with=year, compatible_game=game, as_class=False
    )
    assert set(got) == ok & _all_names()
    assert len(got) == len(set(got))


def test_compatible_years_in_a_group_agree():
    """2024-2026 play by the same rules: one test answers for all of them."""
    for game in (None, "oneshot", "std"):
        assert compatible_agents(2024, game) == compatible_agents(2026, game)


def test_unknown_game_is_rejected():
    with pytest.raises(ValueError):
        compatible_agents(2027, "sabotage")


def _agent_modules_imported(kwargs: str) -> set[str]:
    code = (
        "import sys; from scml_agents import get_agents; "
        f"get_agents('all', as_class=False{kwargs}); "
        "print(' '.join(m for m in sys.modules if m.startswith('scml_agents.scml20')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    return set(out.stdout.split())


def test_compatible_with_imports_no_more_agents_than_get_agents():
    """The filter reads the table only (get_agents(2020) itself imports the 2020 registry)."""
    assert _agent_modules_imported(", compatible_with=2027") == _agent_modules_imported(
        ""
    )

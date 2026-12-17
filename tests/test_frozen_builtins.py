"""Submissions that subclass an SCML built-in agent must not change when SCML changes that agent."""

import pytest

from scml_agents import get_agents
from scml_agents._scml084 import distribute

BUILTINS = ("scml.oneshot.agents", "scml.std.agents")
FROZEN = "scml_agents._scml084"
TRACKS = [(y, t) for y in range(2021, 2027) for t in ("oneshot", "std")]


def _bases_from(cls, modules):
    return [c for c in cls.__mro__ if c.__module__.startswith(modules)]


@pytest.mark.parametrize("year,track", TRACKS)
def test_no_agent_inherits_a_live_builtin(year, track):
    """Use the frozen copies in `scml_agents._scml084` instead (see its docstring)."""
    live = {
        a.__name__: [f"{c.__module__}.{c.__name__}" for c in bases]
        for a in get_agents(year, track=track, as_class=True)
        if (bases := _bases_from(a, BUILTINS))
    }
    assert not live


def test_agents_using_the_frozen_builtins():
    frozen = {
        a.__name__
        for year, track in TRACKS
        for a in get_agents(year, track=track, as_class=True)
        if _bases_from(a, (FROZEN,))
    }
    assert frozen == {
        "PDPSyncAgent",
        "CPDistAgent",
        "EFRDistOneShotAgent",
        "BayesianAgent",
        "ArionAgent",
    }


def test_frozen_distribute_does_not_cap_bins():
    """SCML 0.8.4 could give a bin more than `mx`; later versions cap it."""
    assert any(max(distribute(9, 2, mx=5)) > 5 for _ in range(200))

"""Compatibility harness checks (slow; enable with SCMLAGENTS_RUN_COMPAT=true).

`test_harness_flags_canaries` checks that the harness reports broken agents at all;
`test_all_agents_compatible` runs every OneShot/Std agent under the 2024 and 2027 rules (see
tests/compat_harness.py, which also runs stand-alone and writes a report) and fails on any
problem of an agent that is not listed in FAILING_AGENTS.
"""

import pytest

from .compat_harness import collect_agents, run_specs, self_test
from .switches import SCMLAGENTS_RUN_COMPAT

pytestmark = pytest.mark.skipif(
    not SCMLAGENTS_RUN_COMPAT, reason="Slow: set SCMLAGENTS_RUN_COMPAT=true to run"
)


def test_harness_flags_canaries():
    assert self_test(("2024",)) == []


def _problem(r):
    if r["status"] != "ok":
        return f"{r.get('rules')}: {r['status']}: {r.get('error', '')[:200]}"
    if r.get("rules_mismatch"):
        return f"{r.get('rules')}: rules not in effect {r['rules_mismatch']}"
    return None


@pytest.mark.parametrize("track", ["oneshot", "std"])
def test_all_agents_compatible(track):
    items = [i for i in collect_agents([track], None) if i["applicable"]]
    results = run_specs(items, ("2024", "2027"), (1,), 10, False, 4, 900)
    problems = sorted(
        {
            f"{r['agent']}: {p}"
            for r in results
            if not r.get("known_failing") and (p := _problem(r))
        }
    )
    assert not problems, "\n".join(problems)

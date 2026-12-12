"""Compatibility harness checks (slow; enable with SCMLAGENTS_RUN_COMPAT=true).

`test_harness_flags_canaries` checks that the harness reports broken agents at all;
`test_all_agents_compatible` runs every OneShot/Std agent under the 2024 and the 2027 rules (see
tests/compat_harness.py, which also runs stand-alone and writes a report) and fails on any hard
failure (import error, crash, exception, timeout) or 2027 setting not in effect, for agents not
listed in FAILING_AGENTS. Invalid offers are reported by the harness, not failed on here. The 2027
leg is skipped when the SCML in use cannot run the 2027 rules.
"""

import pytest

from .compat_harness import (
    collect_agents,
    rules_2027_available,
    run_specs,
    self_test,
)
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


@pytest.mark.parametrize("rules", ["2024", "2027"])
@pytest.mark.parametrize("track", ["oneshot", "std"])
def test_all_agents_compatible(track, rules):
    if rules == "2027":
        ok, why = rules_2027_available(track)
        if not ok:
            pytest.skip(f"this SCML cannot run the 2027 {track} rules: {why}")
    items = [i for i in collect_agents([track], None) if i["applicable"]]
    results = run_specs(items, (rules,), (1,), 10, False, 4, 900)
    problems = sorted(
        {
            f"{r['agent']}: {p}"
            for r in results
            if not r.get("known_failing") and (p := _problem(r))
        }
    )
    assert not problems, "\n".join(problems)

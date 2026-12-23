"""Builds scml_agents/compatibility.json: which agents (of every year and track) run in which SCML worlds.

Only the worlds each competition year used are tested (`COMPETITION_YEARS`).

Worlds come in rule groups: a world class that defines nothing of its own (e.g. SCML2025OneShotWorld,
a bare subclass of SCML2024OneShotWorld) plays by its parent's rules, so one run of the group's root
covers every year of the group. The groups are derived from the installed SCML (``rule_groups``).

Usage (from the repository root; each group is one harness run with its own output folder):

    python -m tests.compat_table run [--seeds 1 2] [--steps 10] [--workers 4] [--only oneshot:2024]
    python -m tests.compat_table build    # results -> scml_agents/compatibility.json
    python -m tests.compat_table build --update  # only the cells run now (--only/--agent/--adapted-only)

An agent is *compatible* with a world group when it was tested there with at least two seeds and every
run finished with no exception (invalid offers are allowed and counted). Runs in which the agent
concluded no contract at all are kept apart (``no_contracts``): such an agent runs, but may not work.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "compat_results" / "table"
TABLE = ROOT / "scml_agents" / "compatibility.json"
YEARS = range(2019, 2028)

#: the years each world family was used in the SCML competition: OneShot from 2021, Std (rebuilt on
#: OneShot's base) from 2024, the SCML2020World family for the 2020-2023 standard/collusion tracks.
#: SCML also keeps SCML2024World ... SCML2027World in scml.scml2020 (aliases of SCML2021World) and
#: SCML2020OneShotWorld, which no competition used: they are not tested.
COMPETITION_YEARS = {
    "oneshot": range(2021, 2028),
    "std": range(2024, 2028),
    "scml2020": range(2020, 2024),
    "scml2019": range(2019, 2020),
}

#: world class name pattern and the harness track per world family
FAMILIES = {
    "oneshot": ("scml.oneshot", "SCML{}OneShotWorld"),
    "std": ("scml.std", "SCML{}StdWorld"),
    "scml2020": ("scml.scml2020", "SCML{}World"),
    "scml2019": ("scml.scml2019.world", "SCML{}World"),
}
_BOOKKEEPING = {
    "__module__",
    "__doc__",
    "__qualname__",
    "__firstlineno__",
    "__static_attributes__",
    "__dict__",
    "__weakref__",
    "__annotations__",
    "__abstractmethods__",
    "__parameters__",
    "_abc_impl",
}


def own_definitions(cls) -> list[str]:
    """What a world class defines itself (beyond Python's bookkeeping)."""
    return sorted(k for k in vars(cls) if k not in _BOOKKEEPING)


def rule_groups() -> dict[str, dict[int, list[int]]]:
    """{family: {root year: [years playing by the root's rules]}} for the installed SCML."""
    groups: dict[str, dict[int, list[int]]] = {}
    for fam, (mod_name, pattern) in FAMILIES.items():
        mod = importlib.import_module(mod_name)
        by_cls = {
            getattr(mod, pattern.format(y)): y
            for y in COMPETITION_YEARS[fam]
            if hasattr(mod, pattern.format(y))
        }
        fam_groups: dict[int, list[int]] = {}
        for cls, year in by_cls.items():
            root = cls
            while not own_definitions(root) and root.__bases__[0] in by_cls:
                root = root.__bases__[0]
            fam_groups.setdefault(by_cls[root], []).append(year)
        groups[fam] = {k: sorted(v) for k, v in sorted(fam_groups.items())}
    return groups


def run(args) -> None:
    for fam, groups in rule_groups().items():
        for root in groups:
            key = f"{fam}:{root}"
            if args.only and key not in args.only:
                continue
            out = OUT / f"{fam}-{root}"
            cmd = [
                sys.executable,
                "-m",
                "tests.compat_harness",
                "--all-agents",
                "--final",
                "--track",
                fam,
                "--rules",
                str(root),
                "--seeds",
                *map(str, args.seeds),
                "--steps",
                str(args.steps),
                "--workers",
                str(args.workers),
                "--timeout",
                str(args.timeout),
                "--out",
                str(out),
            ]
            if args.agent:
                cmd += ["--agent", args.agent]
            if args.adapted_only:
                cmd += ["--adapted-only"]
            print(f"== {key} ->", out, flush=True)
            subprocess.run(cmd, cwd=ROOT, check=False)


def _cell(recs: list[dict]) -> dict:
    # small worlds (e.g. the 2027 OneShot ones) may have no place for the agent with some seeds
    recs = [r for r in recs if r["status"] != "not_tested"] or recs
    statuses = [r["status"] for r in recs]
    seeds = len([r for r in recs if r.get("seed") is not None])
    contracts = [r.get("contracts") for r in recs]
    cell: dict = dict(
        seeds=seeds,
        contracts=sum(c or 0 for c in contracts),
        invalid_offers=sum(r.get("invalid_offers") or 0 for r in recs),
        exceptions=sum(
            (r.get("agent_exceptions") or 0) + (r.get("negotiator_exceptions") or 0)
            for r in recs
        ),
    )
    if all(s == "ok" for s in statuses) and seeds >= 2:
        cell["status"] = "ok" if cell["contracts"] else "no_contracts"
    elif all(s == "ok" for s in statuses):
        cell["status"] = "not_tested"
        cell["error"] = f"only {seeds} seed(s)"
    else:
        bad = next(r for r in recs if r["status"] != "ok")
        cell["status"] = bad["status"]
        cell["error"] = (bad.get("error") or "")[:300]
    if any(r.get("adapted") for r in recs):
        cell["adapted"] = True
    return cell


def build(args) -> None:
    import negmas
    import scml

    groups = rule_groups()
    agents: dict[str, dict] = {}
    if args.update and TABLE.exists():
        # keep the recorded cells of groups not rerun now
        agents = json.loads(TABLE.read_text())["agents"]
        known = {f"{fam}:{root}" for fam, fg in groups.items() for root in fg}
        for cells in agents.values():
            for key in [k for k in cells if k not in known]:
                del cells[key]
    for fam, fam_groups in groups.items():
        for root in fam_groups:
            path = OUT / f"{fam}-{root}" / "results.jsonl"
            if not path.exists():
                print("missing", path, file=sys.stderr)
                continue
            recs: dict[str, list[dict]] = {}
            for line in path.read_text().splitlines():
                r = json.loads(line)
                recs.setdefault(r["agent"], []).append(r)
            for agent, rs in recs.items():
                agents.setdefault(agent, {})[f"{fam}:{root}"] = _cell(rs)
    table = dict(
        generated=datetime.date.today().isoformat(),
        scml=scml.__version__,
        negmas=negmas.__version__,
        python=sys.version.split()[0],
        definition=(
            "status ok: tested with >= 2 seeds, every run finished without an exception and the "
            "agent concluded at least one contract (invalid offers are allowed and counted)"
        ),
        worlds={
            f"{fam}:{root}": dict(
                world=FAMILIES[fam][1].format(root),
                years=years,
            )
            for fam, fam_groups in groups.items()
            for root, years in fam_groups.items()
        },
        agents=dict(sorted(agents.items())),
    )
    notes = (
        json.loads(TABLE.read_text()).get("notes", [])
        if args.update and TABLE.exists()
        else []
    )
    if args.note:
        notes.append(args.note)
    if notes:
        table["notes"] = notes
    TABLE.write_text(json.dumps(table, indent=1) + "\n")
    print("wrote", TABLE, len(agents), "agents")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["run", "build", "groups"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument(
        "--only", nargs="*", default=None, help="e.g. oneshot:2024 std:2027"
    )
    ap.add_argument("--agent", default=None)
    ap.add_argument(
        "--note",
        default=None,
        help="build: a note kept in the table (e.g. which SCML commit some cells were run with)",
    )
    ap.add_argument(
        "--adapted-only",
        action="store_true",
        help="run: only SCML 2020-2023 standard agents in the OneShot/Std worlds (through SCML's adapter)",
    )
    ap.add_argument(
        "--update",
        action="store_true",
        help="build: replace only the (group, agent) cells with results, keep the rest of the current table",
    )
    args = ap.parse_args(argv)
    if args.action == "groups":
        print(json.dumps(rule_groups(), indent=1))
    elif args.action == "run":
        run(args)
    else:
        build(args)


if __name__ == "__main__":
    main()

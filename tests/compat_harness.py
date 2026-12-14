"""Compatibility harness: runs every OneShot and Std agent under several SCML rule sets.

Each agent runs in short worlds next to SCML's built-in agents, once per rule set and seed,
in its own subprocess (so a segfault, hang or import failure is attributed to that agent). The
report lists per agent: import errors, crashes (world.run raised), exceptions the world recorded
for the agent (agent and negotiator exceptions), invalid offers (when the SCML in use records
them in ``world.invalid_offers``), timeouts, and whether the rule settings actually took effect.

Usage (from the repository root)::

    python -m tests.compat_harness --track oneshot --rules 2024 2027
    python -m tests.compat_harness --track std --rules 2024 2027 --final
    python -m tests.compat_harness --self-test

To test an unreleased SCML, put its ``src`` first on ``PYTHONPATH`` (and set
``PYTHONDONTWRITEBYTECODE=1`` so nothing is written into that checkout)::

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../scml-eval-oneshot-rules/src \\
        python -m tests.compat_harness --track oneshot

Rule sets:

- ``2024``: ``SCML2024OneShotWorld`` / ``SCML2024StdWorld`` with no extra settings.
- ``2025``, ``2026`` (optional): the ``SCML2025*``/``SCML2026*`` world classes, no extra settings
  (the 2024 classes, labelled as such, when the SCML in use has none).
- ``2027``: ``SCML2027OneShotWorld`` / ``SCML2027StdWorld`` (falling back to the 2024 classes
  when the SCML in use has no 2027 class) plus the provisional 2027 settings in
  ``RULES_2027`` below. With ``--final`` none of those settings is passed: the 2027 world
  classes must carry them, and the report checks that they do.

Settings the SCML in use does not accept are dropped and listed in the report; a world attribute
that does not match the expected 2027 value is reported as a rules mismatch, so a "clean" 2027
run cannot silently be a 2024 run.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from negmas.helpers import get_class

# ---------------------------------------------------------------------------
# rule sets: the only place where the provisional 2027 settings live
# ---------------------------------------------------------------------------

#: provisional SCML 2027 settings (OneShot rule set v0.3, Std draft). Passed to
#: ``generate()`` when it accepts them, otherwise to the world constructor.
#: (``isolate_agent_exceptions`` is True in the real rules; the harness always turns it off, see
#: ``HARNESS_WORLD_KWARGS``.)
RULES_2027: dict[str, dict[str, Any]] = {
    "oneshot": dict(
        single_price=True,
        private_scoring_ufun=True,
        # reduced-variability profiles
        production_costs=(2, 3),
        shortfall_penalty=(0.4, 0.8),
        shortfall_penalty_dev=(0.0, 0.05),
        disposal_cost=(0.05, 0.15),
        disposal_cost_dev=(0.0, 0.01),
        profit_means=[0.15, 0.40],
    ),
    "std": dict(
        conserve_inventory=True,
        price_range_anchor="catalog",
        price_range_fraction=0.25,
        cap_exogenous_quantities=True,
        idle_line_cost_fraction=0.2,
        private_scoring_ufun=True,
    ),
}

#: passed to every world (also with --final) so that agent errors stay visible: exceptions in
#: agent callbacks are recorded in ``world.agent_exceptions`` and the world goes on; an exception
#: inside a negotiation (propose/respond/counter_all) stops the world and is reported as a crash,
#: because negmas would otherwise swallow it without recording it anywhere.
HARNESS_WORLD_KWARGS = dict(
    construct_graphs=False,
    no_logs=True,
    ignore_agent_exceptions=True,
    ignore_negotiation_exceptions=False,
    ignore_contract_execution_exceptions=True,
    ignore_simulation_exceptions=False,
    isolate_agent_exceptions=False,
)

#: settings checked after a 2027 run, as world attributes or entries of ``world.info``
#: (name -> expected value). In --final mode these are the values the 2027 world classes are
#: expected to carry themselves.
EXPECTED_2027: dict[str, dict[str, Any]] = {
    "oneshot": dict(single_price=True, private_scoring_ufun=True),
    "std": dict(
        conserve_inventory=True,
        price_range_anchor="catalog",
        price_range_fraction=0.25,
        cap_exogenous_quantities=True,
        idle_line_cost_fraction=0.2,
        private_scoring_ufun=True,
    ),
}

#: SCML's built-in agents that share every world with the agent under test
BUILTINS = {
    "oneshot": (
        "scml.oneshot.agents.GreedyOneShotAgent",
        "scml.oneshot.agents.RandDistOneShotAgent",
        "scml.oneshot.agents.SyncRandomOneShotAgent",
    ),
    "std": (
        "scml.std.agents.RandomStdAgent",
        "scml.std.agents.GreedyStdAgent",
        "scml.std.agents.SyncRandomStdAgent",
    ),
    "scml2020": (
        "scml.scml2020.agents.DecentralizingAgent",
        "scml.scml2020.agents.MarketAwareDecentralizingAgent",
        "scml.scml2020.agents.BuyCheapSellExpensiveAgent",
    ),
    "scml2019": ("scml.scml2019.factory_managers.builtins.GreedyFactoryManager",),
}

#: the world tracks: "oneshot" and "std" (SCML 2024+) run OneShotAgent-family agents,
#: "scml2020" (the SCML2020World family: SCML 2020-2023 standard/collusion) runs SCML2020Agents,
#: "scml2019" runs SCML 2019 factory managers
TRACKS = ("oneshot", "std", "scml2020", "scml2019")

#: competition years whose agents are checked on each track (the "std" entries of 2021-2023 are
#: SCML2020World agents; they are found by base class and reported as not applicable)
YEARS = {
    "scml2020": (2020, 2021, 2022, 2023),
    "scml2019": (2019,),
    "oneshot": (2021, 2022, 2023, 2024, 2025, 2026),
    "std": (2021, 2022, 2023, 2024, 2025, 2026),
}

CANARY_MODULE = "tests.compat_canaries"


# ---------------------------------------------------------------------------
# helpers (also used inside the worker subprocess)
# ---------------------------------------------------------------------------


def _quiet():
    warnings.filterwarnings("ignore")
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def _world_classes(track: str, rules: str):
    """The world class for a rule year; the 2024 class (labelled as such) when this SCML has none."""
    if track == "scml2019":
        from scml.scml2019.world import SCML2019World

        if str(rules) != "2019":
            return (
                SCML2019World,
                f"SCML2019World (no SCML{rules}World of the 2019 kind)",
            )
        return SCML2019World, "SCML2019World"
    if track == "scml2020":
        mod = importlib.import_module("scml.scml2020")
        base, new = "SCML2020World", f"SCML{rules}World"
        if hasattr(mod, new):
            return getattr(mod, new), new
        return getattr(mod, base), f"{base} (no {new} in this SCML)"
    mod = importlib.import_module("scml.oneshot" if track == "oneshot" else "scml.std")
    kind = "OneShot" if track == "oneshot" else "Std"
    base, new = f"SCML2024{kind}World", f"SCML{rules}{kind}World"
    if hasattr(mod, new):
        return getattr(mod, new), new
    return getattr(mod, base), f"{base} (no {new} in this SCML)"


def _accepted(fn) -> set[str]:
    """Explicit keyword parameters of `fn`, following ``**kwargs`` up the MRO for constructors."""
    names: set[str] = set()
    if inspect.isclass(fn):
        for klass in fn.__mro__:
            init = klass.__dict__.get("__init__")
            if init is None:
                continue
            params = inspect.signature(init).parameters
            names |= {
                k
                for k, p in params.items()
                if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
            }
            if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
                break
        return names
    params = inspect.signature(fn).parameters
    return {
        k
        for k, p in params.items()
        if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
    }


def split_rule_kwargs(world_cls, settings: dict[str, Any]):
    """Splits `settings` into generate() kwargs, world kwargs and dropped names."""
    gen = getattr(world_cls, "generate", None)  # the 2019 world has none (chain_world)
    gen_ok, world_ok = (_accepted(gen) if gen else set()), _accepted(world_cls)
    gen, world, dropped = {}, {}, []
    for k, v in settings.items():
        if k in gen_ok:
            gen[k] = v
        elif k in world_ok:
            world[k] = v
        else:
            dropped.append(k)
    return gen, world, dropped


def _owner_ids(world, cls) -> list[str]:
    ids = []
    for aid, a in world.agents.items():
        obj = getattr(a, "_obj", None) or a
        if type(obj) is cls or type(a) is cls:
            ids.append(aid)
    return ids


def _count(d, ids) -> tuple[int, str]:
    n, first = 0, ""
    for i in ids:
        for e in d.get(i, []):
            items = e if isinstance(e, list) else [e]
            n += len(items)
            if not first and items:
                first = str(items[0][1] if isinstance(items[0], tuple) else items[0])[
                    :300
                ]
    return n, first


def _invalid_kind(step, offer) -> str:
    """Rough class of an invalid offer (the issue bounds are not kept in the record)."""
    if offer is None:
        return "none"
    try:
        q, t, p = offer[0], offer[1], offer[2]
    except Exception:
        return "malformed"
    kinds = []
    if p != int(p):
        kinds.append("non-integer price")
    if q != int(q):
        kinds.append("non-integer quantity")
    if q < 1:
        kinds.append("quantity < 1")
    if t != step:
        kinds.append("time != current step")
    return " + ".join(kinds) or "outside the issue range"


def _run_world(
    track: str, cls, rules: str, seed: int, n_steps: int, final: bool
) -> dict[str, Any]:
    world_cls, world_name = _world_classes(track, rules)
    settings = (
        dict(RULES_2027[track])
        if (rules == "2027" and not final and track in RULES_2027)
        else {}
    )
    gen_kw, world_kw, dropped = split_rule_kwargs(world_cls, settings)
    rec: dict[str, Any] = dict(world=world_name, dropped_settings=dropped)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    t0 = time.perf_counter()
    try:
        accepted = _accepted(world_cls)
        harness_kw = {k: v for k, v in HARNESS_WORLD_KWARGS.items() if k in accepted}
        if track == "scml2019":
            # as in tests/test_scml2019.py: one level, two factories, nice consumers/miners;
            # chain_world sets the logging options itself
            harness_kw = {
                k: v for k, v in harness_kw.items() if k.startswith("ignore_")
            }
            world = world_cls.chain_world(
                n_intermediate_levels=0,
                log_file_name="",
                n_steps=n_steps,
                manager_types=(get_class(BUILTINS[track][0]), cls),
                n_factories_per_level=2,
                default_signing_delay=0,
                consumer_kwargs={
                    "consumption_horizon": None,
                    "negotiator_type": "negmas.sao.NiceNegotiator",
                },
                miner_kwargs={"negotiator_type": "negmas.sao.NiceNegotiator"},
                **harness_kw,
            )
        else:
            cfg = world_cls.generate(
                agent_types=[cls, *BUILTINS[track]], n_steps=n_steps, **gen_kw
            )
            world = world_cls(**cfg, **world_kw, **harness_kw)
    except Exception as e:
        rec.update(
            status="setup_error",
            error=f"{type(e).__name__}: {e}"[:500],
            trace=traceback.format_exc(limit=-4),
        )
        return rec
    ids = _owner_ids(world, cls)
    try:
        world.run()
        rec["status"] = "ok"
    except Exception as e:
        rec.update(
            status="crash",
            error=f"{type(e).__name__}: {e}"[:500],
            trace=traceback.format_exc(limit=-6),
        )
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    rec["n_instances"] = len(ids)
    if not ids and rec["status"] == "ok":
        rec["status"] = "not_tested"
        rec["error"] = "generate() placed no instance of the agent in this world"
    rec["agent_exceptions"], first_a = _count(world.agent_exceptions, ids)
    rec["negotiator_exceptions"], first_n = _count(world.negotiator_exceptions, ids)
    rec["simulation_exceptions"] = sum(
        len(v) for v in world.simulation_exceptions.values()
    )
    if rec["status"] == "ok" and (
        rec["agent_exceptions"] or rec["negotiator_exceptions"]
    ):
        rec["status"] = "exception"
        rec["error"] = first_a or first_n
    inv = getattr(world, "invalid_offers", None)
    rec["invalid_offers"] = (
        None if inv is None else sum(len(inv.get(i, [])) for i in ids)
    )
    if inv is not None:
        kinds: dict[str, int] = {}
        for i in ids:
            for r in inv.get(i, []):
                k = _invalid_kind(r[0], r[-1])
                kinds[k] = kinds.get(k, 0) + 1
                rec.setdefault("invalid_example", repr(r[-1])[:120])
        rec["invalid_kinds"] = kinds
    try:
        idset = set(ids)
        rec["contracts"] = sum(
            1
            for c in (getattr(world, "saved_contracts", None) or [])
            if (c.get("seller") in idset or c.get("buyer") in idset)
            and (c.get("signed_at", 0) is not None and c.get("signed_at", 0) >= 0)
        )
    except Exception:
        rec["contracts"] = None
    rec["world_contracts"] = len(getattr(world, "saved_contracts", None) or [])
    try:
        scores = world.scores()
        rec["score"] = round(sum(scores[i] for i in ids) / max(1, len(ids)), 4)
    except Exception:
        rec["score"] = None
    if rules == "2027" and track in EXPECTED_2027:
        mismatch = {}
        for k, v in EXPECTED_2027[track].items():
            got = getattr(
                world, k, (getattr(world, "info", None) or {}).get(k, "<missing>")
            )
            if got != v:
                mismatch[k] = (
                    got if isinstance(got, (bool, int, float, str)) else repr(got)
                )
        if inv is None:
            mismatch["invalid_offers"] = "<not recorded>"
        rec["rules_mismatch"] = mismatch
    return rec


def rules_2027_available(track: str, final: bool = False) -> tuple[bool, str]:
    """Whether this SCML can run the 2027 rules of `track` (else the reason)."""
    if track not in RULES_2027:
        return False, f"no 2027 rules for track {track}"
    world_cls, world_name = _world_classes(track, "2027")
    if final:
        if "no SCML2027" in world_name:
            return False, world_name
        return True, ""
    _, _, dropped = split_rule_kwargs(world_cls, RULES_2027[track])
    if dropped:
        return False, f"{world_name} does not accept {', '.join(dropped)}"
    return True, ""


def worker(spec: dict[str, Any]) -> None:
    """Runs one agent under every requested rule set and seed; prints one JSON line per run."""
    _quiet()
    base = dict(agent=spec["agent"], track=spec["track"], year=spec["year"])
    try:
        mod, name = spec["agent"].rsplit(".", 1)
        cls = getattr(importlib.import_module(mod), name)
        if _is_adapted(spec["track"], cls):
            base["adapted"] = True
    except BaseException as e:
        print(
            json.dumps(
                dict(
                    base, status="import_error", error=f"{type(e).__name__}: {e}"[:500]
                )
            ),
            flush=True,
        )
        return
    for rules in spec["rules"]:
        for seed in spec["seeds"]:
            try:
                rec = _run_world(
                    spec["track"], cls, rules, seed, spec["n_steps"], spec["final"]
                )
            except BaseException as e:
                rec = dict(
                    status="harness_error",
                    error=f"{type(e).__name__}: {e}"[:500],
                    trace=traceback.format_exc(limit=-6),
                )
            print(
                json.dumps(dict(base, rules=rules, seed=seed, **rec), default=str),
                flush=True,
            )


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def world_baseline(track: str, rules: str, n_steps: int, final: bool) -> str | None:
    """None if the world runs with SCML's own built-in agents alone, else the error.

    Without this, a world that is broken by itself (as SCML2019World is with current NegMAS)
    would be blamed on every agent tested in it."""
    rec = _run_world(track, get_class(BUILTINS[track][0]), rules, 0, n_steps, final)
    if rec["status"] in ("crash", "setup_error"):
        return rec.get("error", rec["status"])
    if not rec.get("world_contracts"):
        return "no contract was concluded in the whole world"
    return None


def _is_adapted(track: str, cls) -> bool:
    """Whether the world runs `cls` through SCML's SCML2020 adapter (an SCML 2020-2023 standard agent
    in a OneShot/Std world)."""
    if track not in ("oneshot", "std"):
        return False
    from scml.oneshot import OneShotAgent

    return not issubclass(cls, OneShotAgent)


def _is_applicable(track: str, cls) -> bool:
    """Whether `cls` implements the agent API of the worlds of `track`.

    OneShot and Std worlds run any OneShotAgent-family agent (StdAgent is one; some std entries
    are OneShotSyncAgents) and, through SCML's OneShotSCML2020Adapter (applied by the world),
    SCML2020Agents; SCML2020World-family worlds run SCML2020Agents and the 2019 world runs
    FactoryManagers."""
    if track in ("oneshot", "std"):
        from scml.oneshot import OneShotAgent
        from scml.scml2020 import SCML2020Agent

        return issubclass(cls, (OneShotAgent, SCML2020Agent))
    if track == "scml2020":
        from scml.scml2020 import SCML2020Agent

        return issubclass(cls, SCML2020Agent)
    from scml.scml2019 import FactoryManager

    return issubclass(cls, FactoryManager)


ALL_VERSIONS = (2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026, "contrib")


def _all_agents() -> list[tuple[str, Any]]:
    """(name, first year) of every agent in the package, any track, without duplicates."""
    from scml_agents import get_agents

    seen: dict[str, Any] = {}
    for v in ALL_VERSIONS:
        for name in get_agents(v, track="any", as_class=False):
            seen.setdefault(name, v)
    return list(seen.items())


def collect_agents(
    tracks, years, include: str | None = None, all_agents: bool = False
) -> list[dict[str, Any]]:
    """The agents of the tracks/years (or, with `all_agents`, every agent of every year and track),
    with known-failing and not-applicable labels."""
    from scml_agents import FAILING_AGENTS, get_agents

    out = []
    for track in tracks:
        pairs = (
            _all_agents()
            if all_agents
            else [
                (name, year)
                for year in (years or YEARS[track])
                for name in get_agents(year, track=track, as_class=False)
            ]
        )
        for name, year in pairs:
            if include and include not in name:
                continue
            item = dict(
                agent=name,
                track=track,
                year=year,
                known_failing=FAILING_AGENTS.get(name),
            )
            try:
                mod, cname = name.rsplit(".", 1)
                cls = getattr(importlib.import_module(mod), cname)
                item["applicable"] = _is_applicable(track, cls)
                item["adapted"] = _is_adapted(track, cls)
            except BaseException as e:
                item["applicable"] = True  # report the import error from the worker
                item["import_error"] = f"{type(e).__name__}: {e}"[:300]
            out.append(item)
    return out


def _environment() -> dict[str, str]:
    import negmas
    import scml

    env = dict(
        python=sys.version.split()[0],
        scml=getattr(scml, "__version__", "?"),
        scml_path=str(Path(scml.__file__).parent),
        negmas=negmas.__version__,
    )
    try:
        env["scml_commit"] = subprocess.run(
            ["git", "-C", env["scml_path"], "log", "-1", "--format=%h %s"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except Exception:
        env["scml_commit"] = ""
    try:
        import scml_agents

        env["scml_agents_path"] = str(Path(scml_agents.__file__).parent)
        env["scml_agents_commit"] = subprocess.run(
            ["git", "-C", env["scml_agents_path"], "log", "-1", "--format=%h %s"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except Exception:
        pass
    return env


def run_specs(
    specs, rules, seeds, n_steps, final, workers, timeout
) -> list[dict[str, Any]]:
    """Runs each agent spec in its own subprocess (at most `workers` at a time)."""
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONWARNINGS="ignore",
    )
    root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(
        x for x in (os.environ.get("PYTHONPATH", ""), root) if x
    )

    def one(spec):
        payload = dict(
            spec, rules=list(rules), seeds=list(seeds), n_steps=n_steps, final=final
        )
        expected = [(r, s) for r in rules for s in seeds]
        tmp = tempfile.mkdtemp(prefix="scml-compat-")
        try:
            p = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tests.compat_harness",
                    "--worker",
                    json.dumps(payload),
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                cwd=tmp,
            )
            out, rc, err = p.stdout, p.returncode, p.stderr
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            rc, err = "timeout", ""
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        recs = []
        for line in out.splitlines():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        if recs and recs[0].get("status") == "import_error":
            return [dict(r, known_failing=spec.get("known_failing")) for r in recs]
        done = {(r.get("rules"), r.get("seed")) for r in recs}
        for r, s in expected:
            if (r, s) not in done:
                status = "timeout" if rc == "timeout" else "process_crash"
                tail = (
                    "" if rc == "timeout" else f"exit code {rc}: {err.strip()[-400:]}"
                )
                recs.append(
                    dict(
                        agent=spec["agent"],
                        track=spec["track"],
                        year=spec["year"],
                        rules=r,
                        seed=s,
                        status=status,
                        error=tail,
                    )
                )
        return [dict(r, known_failing=spec.get("known_failing")) for r in recs]

    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, recs in enumerate(ex.map(one, specs), 1):
            results += recs
            bad = [r for r in recs if r.get("status") != "ok"]
            print(
                f"[{i}/{len(specs)}] {specs[i - 1]['agent'].split('.')[-1]}: "
                + (
                    "ok"
                    if not bad
                    else ", ".join(
                        sorted({str(r.get("rules")) + ":" + r["status"] for r in bad})
                    )
                ),
                file=sys.stderr,
                flush=True,
            )
    return results


def summarize(results, skipped, env, rules) -> str:
    lines = ["# scml-agents compatibility report", ""]
    lines += [f"- {k}: `{v}`" for k, v in env.items()]
    lines.append("")
    dropped = sorted(
        {
            (r.get("rules"), d)
            for r in results
            for d in r.get("dropped_settings", []) or []
        }
    )
    if dropped:
        lines.append(
            "Settings not accepted by this SCML (dropped): "
            + ", ".join(f"{d} ({r})" for r, d in dropped)
        )
        lines.append("")
    mism = {}
    for r in results:
        for k, v in (r.get("rules_mismatch") or {}).items():
            mism.setdefault((r["track"], k), set()).add(str(v))
    if mism:
        lines.append(
            "**2027 rules NOT in effect** (world attribute != expected): "
            + "; ".join(f"{t}.{k}={'/'.join(sorted(v))}" for (t, k), v in mism.items())
        )
        lines.append("")
    worlds = sorted(
        {
            (r["track"], r.get("rules"), r.get("world"))
            for r in results
            if r.get("world")
        }
    )
    lines += [f"- {t} rules {ru}: `{w}`" for t, ru, w in worlds]
    lines.append("")
    agents: dict[str, dict[str, Any]] = {}
    for r in results:
        a = agents.setdefault(
            r["agent"],
            dict(
                track=r["track"], year=r["year"], known=r.get("known_failing"), runs={}
            ),
        )
        a["runs"].setdefault(r.get("rules", "-"), []).append(r)
    failures, invalid, clean = [], [], []
    for name, a in sorted(
        agents.items(), key=lambda x: (x[1]["track"], x[1]["year"], x[0])
    ):
        cells, errors, inv_cells, inv_total = [], [], [], 0
        for ru in rules:
            runs = a["runs"].get(ru) or a["runs"].get("-", [])
            st = sorted({x["status"] for x in runs})
            exc = sum(
                (x.get("agent_exceptions") or 0) + (x.get("negotiator_exceptions") or 0)
                for x in runs
            )
            cells.append(f"{'/'.join(st)} exc={exc}")
            errors += [
                f"{ru}: {x['status']}: {x.get('error', '')}"
                for x in runs
                if x.get("status") != "ok"
            ]
            inv = [x.get("invalid_offers") for x in runs if "invalid_offers" in x]
            if not inv or any(v is None for v in inv):
                inv_cells.append("n/a")
                continue
            kinds: dict[str, int] = {}
            for x in runs:
                for k, v in (x.get("invalid_kinds") or {}).items():
                    kinds[k] = kinds.get(k, 0) + v
            inv_total += sum(inv)
            ex = next(
                (x["invalid_example"] for x in runs if x.get("invalid_example")), ""
            )
            inv_cells.append(
                str(sum(inv))
                + (
                    " ("
                    + ", ".join(f"{k}: {v}" for k, v in sorted(kinds.items()))
                    + f"; e.g. {ex})"
                    if kinds
                    else ""
                )
            )
        short = name.split(".")[-1]
        if errors:
            failures.append((a, short, cells, errors))
        if inv_total:
            invalid.append((a, short, inv_cells))
        if not errors and not inv_total:
            clean.append(short)
    lines.append(
        f"{len(agents)} agents run: {len(failures)} with hard failures (import error, crash, "
        f"exception, timeout), {len(invalid)} with invalid offers, {len(clean)} clean; "
        f"{len(skipped)} not applicable."
    )
    lines.append("")
    lines.append("## Hard failures")
    lines.append("")
    if failures:
        lines.append(
            "| track | year | agent | "
            + " | ".join(f"rules {r}" for r in rules)
            + " | known failing | first error |"
        )
        lines.append("|---|---|---|" + "---|" * len(rules) + "---|---|")
        for a, short, cells, errors in failures:
            lines.append(
                f"| {a['track']} | {a['year']} | {short} | "
                + " | ".join(cells)
                + f" | {'yes' if a['known'] else ''} | {errors[0][:200].replace('|', '/')} |"
            )
    else:
        lines.append("None.")
    lines.append("")
    lines.append("## Invalid offers (discarded by the mechanism; counted per rule set)")
    lines.append("")
    if invalid:
        lines.append(
            "| track | year | agent | " + " | ".join(f"rules {r}" for r in rules) + " |"
        )
        lines.append("|---|---|---|" + "---|" * len(rules))
        for a, short, inv_cells in invalid:
            lines.append(
                f"| {a['track']} | {a['year']} | {short} | "
                + " | ".join(c.replace("|", "/") for c in inv_cells)
                + " |"
            )
    else:
        lines.append("None (or not recorded by this SCML).")
    lines.append("")
    lines.append("Clean agents: " + ", ".join(clean))
    if skipped:
        lines.append("")
        lines.append(
            "Not applicable (the agent's API does not fit this world): "
            + ", ".join(f"{s['agent'].split('.')[-1]} ({s['year']})" for s in skipped)
        )
    return "\n".join(lines) + "\n"


def self_test(
    rules=("2024",), n_steps=5, workers=3, timeout=300, final=False
) -> list[str]:
    """Runs the canary agents and returns the problems the harness failed to flag."""
    canaries = [
        (f"{CANARY_MODULE}.RaiseInStep", "oneshot", "exception"),
        (f"{CANARY_MODULE}.RaiseInPropose", "oneshot", "exception"),
        (f"{CANARY_MODULE}.OutOfRangePrice", "oneshot", "invalid"),
        (f"{CANARY_MODULE}.StdRaiseInStep", "std", "exception"),
        (f"{CANARY_MODULE}.SCML2020RaiseInStep", "scml2020", "exception"),
        (f"{CANARY_MODULE}.SCML2019RaiseInStep", "scml2019", "exception"),
        (f"{CANARY_MODULE}.DoesNotImport", "oneshot", "import_error"),
    ]
    specs = [dict(agent=a, track=t, year="canary") for a, t, _ in canaries]
    results = run_specs(specs, rules, (1,), n_steps, final, workers, timeout)
    missed = []
    for agent, _, kind in canaries:
        recs = [r for r in results if r["agent"] == agent]
        if kind == "import_error":
            ok = any(r["status"] == "import_error" for r in recs)
        elif kind == "exception":
            ok = all(r["status"] in ("exception", "crash") for r in recs) and bool(recs)
        else:
            vals = [r.get("invalid_offers") for r in recs]
            # SCMLs without invalid-offer recording report None: the canary must then not look clean
            ok = bool(recs) and all((v is None) or v > 0 for v in vals)
        for r in recs:
            print(
                f"  {agent.split('.')[-1]} rules={r.get('rules')}: status={r['status']} "
                f"exceptions={(r.get('agent_exceptions') or 0) + (r.get('negotiator_exceptions') or 0)} "
                f"invalid_offers={r.get('invalid_offers', 'n/a')}",
                file=sys.stderr,
            )
        if not ok:
            missed.append(f"{agent} ({kind}): {recs}")
    return missed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--track", nargs="+", default=["oneshot", "std"], choices=list(TRACKS)
    )
    ap.add_argument(
        "--rules",
        nargs="+",
        default=["2024", "2027"],
        choices=[str(y) for y in range(2019, 2028)],
        help="rule sets: SCML<year>OneShotWorld/StdWorld (2027 adds RULES_2027 unless --final)",
    )
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--timeout", type=int, default=900, help="seconds per agent (all its runs)"
    )
    ap.add_argument(
        "--final",
        action="store_true",
        help="pass no 2027 settings: the 2027 world classes must carry them",
    )
    ap.add_argument(
        "--agent", default=None, help="only agents whose class path contains this text"
    )
    ap.add_argument(
        "--out",
        default="compat_results",
        help="directory for results.jsonl and report.md",
    )
    ap.add_argument(
        "--all-agents",
        action="store_true",
        help="try every agent of every year and track whose API fits the world (not only the track's own)",
    )
    ap.add_argument(
        "--adapted-only",
        action="store_true",
        help="only agents the world runs through SCML's SCML2020 adapter",
    )
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        worker(json.loads(args.worker))
        return 0
    _quiet()
    if args.self_test:
        missed = self_test(
            tuple(args.rules), workers=min(args.workers, 5), final=args.final
        )
        print("self-test:", "OK" if not missed else "FAILED\n" + "\n".join(missed))
        return 1 if missed else 0
    items = collect_agents(args.track, args.years, args.agent, args.all_agents)
    if args.adapted_only:
        items = [i for i in items if i.get("adapted")]
    specs = [i for i in items if i["applicable"]]
    skipped = [i for i in items if not i["applicable"]]
    env = _environment()
    print(json.dumps(env), file=sys.stderr)
    broken = {}
    for track in sorted({i["track"] for i in specs}):
        for rules in args.rules:
            if "(no " in _world_classes(track, rules)[1]:
                # never stand in another year's world for this one
                broken[(track, rules)] = f"SCML has no {rules} world for {track}"
                continue
            _quiet()
            err = world_baseline(track, rules, args.steps, args.final)
            if err:
                broken[(track, rules)] = err
                print(
                    f"world for {track}/{rules} is broken by itself: {err}",
                    file=sys.stderr,
                )
    untested = [
        dict(
            agent=i["agent"],
            track=i["track"],
            year=i["year"],
            rules=rules,
            seed=None,
            status="not_tested",
            error="the world is unusable with SCML's built-in agents alone: "
            + broken[(i["track"], rules)],
            known_failing=i.get("known_failing"),
        )
        for i in specs
        for rules in args.rules
        if (i["track"], rules) in broken
    ]
    results = list(untested)
    for rules in args.rules:
        runnable = [i for i in specs if (i["track"], rules) not in broken]
        if runnable:
            results += run_specs(
                runnable,
                [rules],
                args.seeds,
                args.steps,
                args.final,
                args.workers,
                args.timeout,
            )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")
    report = summarize(results, skipped, env, args.rules)
    (out / "report.md").write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())

Changelog
=========

0.7.0 (2026.12.23)
-------------------

* Requiring NegMAS 0.19.1 and SCML 0.10.0, whose RL codec names (``FlexibleActionDecoder`` etc.)
  the 2025 agents now use
* Supporting PuLP 4 (and 3.3.2 on Python 3.11) in MontyHall (2020) and
  NVMFactoryManager (2019), with the same plans as before, and fixing the
  latter's status check, which failed with every recent PuLP
* Fixing MMM (2020), whose accept-everything negotiator did not take NegMAS's
  ``source`` argument; Agent30 (2020), which read the NMI of negotiations that
  had already ended; RTAgent (2024 oneshot), which unpacked a None offer when
  it needed nothing more; PeakPact (2024 oneshot), which divided by zero when it
  accepted all offers; BIUDODY (2020), whose controller refused every
  negotiation it was asked to join and gave its utility function no outcome
  space; and UnicornAgent (2020), whose checkpoints recent
  PyTorch versions refuse to load by default
* Pinning the codec spaces that the shipped models of PPOAgent (2025 oneshot)
  were trained with, and freezing the SCML built-in agents that submissions
  inherit from, so that SCML releases do not change how these agents behave
* Speeding up GoldfishParetoEmpiricalGodfatherAgent (2021 oneshot) 2.4 to 6
  times without changing any of its decisions (same offers, contracts and
  scores for fixed seeds), and removing it from ``FAILING_AGENTS``: its 2021
  tests now take under a minute
* Letting GreedyFactoryManager2 and UnicornAgent (2020) run with current
  NegMAS without changing their decisions: an unused ``issue_names``/``nmi``
  argument, a utility-function class kept apart from ``self.ufun`` and
  offers returned as tuples. MhiranoAgent (2020) gets the same kind of fixes
  (``source``/``dest`` arguments, attribute access in a log message) but
  still trips one of its own assertions in some worlds
* The compatibility table also records SCML 2020-2023 standard agents in
  the 2024+ OneShot/Std worlds, which run them through SCML's
  ``OneShotSCML2020Adapter`` (cells marked ``adapted``; SCML 0.9.0 crashed
  most of them, SCML 0.10.0 fixes the adapter): 36 run
  under the 2027 Std rules and 35 under the 2027 OneShot rules. The whole table
  was run with SCML 0.10.0 and NegMAS 0.19.1; ``compatible_with=2027`` lists
  145 agents
* Merchant and Agent30 (2020) run again: they read NegMAS 0.8's presorted
  ``AspirationNegotiator`` state, which ``scml_agents/_negmas08.py`` now
  recomputes exactly as NegMAS 0.8.9 did. MercuAgent (2020) runs again: its
  shared utility function gets the outcome space of the negotiation it
  serves. Mediocre (2021) runs again (pandas dtype change, contracts
  concluded after their delivery step, a missing zero-weight guard) and
  leaves ``FAILING_AGENTS``. Larger fixes are listed in
  ``FUTURE_AGENT_FIXES.md``
* ``get_agents(..., compatible_with=year)`` keeps, of the agents the other
  arguments select, only those that run in a world of that year's competition (for 2027:
  SCML2027OneShotWorld or SCML2027StdWorld) with the installed SCML and NegMAS: e.g.
  ``get_agents("all", compatible_with=2027)`` lists every agent usable in
  SCML 2027. ``compatible_agents``/``compatibility_table`` expose the data. It
  comes from ``scml_agents/compatibility.json``, which ``tests/compat_table.py``
  builds by running every agent in each SCML world rule group (one run covers
  years with identical rules, e.g. 2024-2026) and which records the versions
  used

0.6.0 (2026.12.14)
-------------------

* Requiring NegMAS 0.18.0 and SCML 0.9.0 (the SCML 2027 release)
* Letting Shochan (2023 oneshot) run when the price issue has a single value
  (the single-price rule planned for SCML 2027)
* Fixing QlAgent (2021 oneshot) and AdaptiveQlAgent (2022 oneshot), which read
  a None NMI in their end-of-negotiation callbacks under current NegMAS; the
  latter also failed to reload its own saved Q tables under numpy 2 and crashed
  when all its actions tied. Both are no longer listed in ``FAILING_AGENTS``
  (they never needed scikit-learn)
* Fixing GoldfishParetoEmpiricalGodfatherAgent (2021 oneshot), which lost the
  NMIs of ended negotiations under current NegMAS; it stays in
  ``FAILING_AGENTS`` because a 10-step 2021 test world did not finish
  within 16 minutes
* Fixing a ZeroDivisionError in Agent97 (2021 oneshot) when it responds at the
  first round of a negotiation with no remaining needs
* Fixing LatticeOneShotAgent (2026 oneshot), which unpacked a None current
  offer (a started negotiation without a standing offer, common under the
  SCML 2027 rules)
* Fixing StagHunterV7 (2021 oneshot), which proposed lists; NegMAS 0.18
  hashes offers, so a list stopped the whole world
* Removing OkAgent (2026 standard) from ``FAILING_AGENTS``: it runs under the
  current NegMAS and SCML
* Adding a compatibility harness (``python -m tests.compat_harness``) that runs
  every OneShot and Std agent next to SCML's built-in agents under the 2024 and
  2027 rules and reports import errors, crashes, exceptions and invalid offers
  per agent (``SCMLAGENTS_RUN_COMPAT=true`` runs it from pytest)

0.5.2 (2026.09.02)
-------------------

* Requiring NegMAS 0.16.0 and SCML 0.8.4 (the latest releases on PyPI)
* Following NegMAS's global seed: when ``NEGMAS_RAND_SEED`` is set, torch is
  seeded with it too (no effect when the variable is unset)
* Fixing an intermittent ZeroDivisionError in YamashitaAgent (2026 oneshot)
  when the agent had no remaining needs while offers were still on the table

0.5.1 (2026.07.19)
-------------------

* Adding SCML 2026 Agents, qualification lists, and finalists (4 oneshot, 6 standard)
* Implementing lazy imports to fix slow import times (~95s -> ~3s)
* Removing an unused 8.8MB CSV file
* CI: uninstalling triton to fix a segfault (exit 139) in tests
* Various test corrections and README updates

0.5.0 (2026.03.15)
-------------------

* Migrating from setup.py to pyproject.toml
* Switching from black/isort to ruff for formatting and linting
* Replacing deprecated get_ami() with get_nmi() and adding None checks for its return value
* Fixing pandas MultiIndex indexing and a PyTorch macOS segfault
* Adding a GitHub Actions workflow to publish to PyPI on tags

0.4.14 (2026.03.14)
-------------------

* Fixing numpy imports for compatibility with newer numpy versions

0.4.13 (2025.08.27)
-------------------

* Pinning numpy version to avoid issues with numpy 1.26.

0.4.12 (2025.08.26)
-------------------

* Adding SCML 2025 Agents

0.4.11 (2025.03.16)
-------------------

* Requiring SCML 0.7.6 and NegMAS 0.11.2. Making ArtisanKangaroo compatible with NegMAS 0.11.2
* Adding a missing report
* Ignore out of range contract comment
* Avoiding out-of-range agreements in S5s This is not a change in the strategy. It avoids failing due to a bug in SCML-Std implementation which allowed negotiation issues to exceed simulation time near the end of the simulation. This bug was fixed in the version of SCML used for the competition but this fix is necessary to make S5s work with earlier versions without throwing an exception.
* minor README update
* Fixing the default agent for 2024 std tests

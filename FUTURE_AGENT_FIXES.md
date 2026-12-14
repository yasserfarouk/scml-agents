# Agent fixes left for later

Agents that do not run with current NegMAS/SCML and need more than a small change. Their status is
recorded in `scml_agents/compatibility.json` (rebuild with `python -m tests.compat_table`).

- **YIYAgent (2021 std, team_78)**: its `models/sold_quantity_*_predictor_init.pkl` random forests
  were pickled with scikit-learn 0.22; scikit-learn >= 1.3 rejects their tree node arrays (no
  `missing_go_to_left` field). Possible fix: a loader that adds the field (it only matters for NaN
  inputs) and the renamed estimator attributes, checked against predictions computed with
  scikit-learn 0.22 (only installable in an x86-64 Linux container).
- **MontyHall (2020)**: its uncertainty models (`nvm_lib2/data2`) cover only 3-5 intermediate
  products and 50-100 steps; other worlds have no model. `nvm_lib/data_generator.py` shows how the
  author built them from executed contracts of logged SCML worlds, so missing sizes could be
  generated the same way. On macOS arm64 pulp's bundled CBC is x86-only (works on x86-64 Linux).
- **MhiranoAgent (2020)**: fails its own assertion (a pending sale in the past) in some worlds.

## SCML 2020-2023 standard agents in the 2024+ OneShot/Std worlds

SCML's OneShot and Std worlds run `SCML2020Agent`s through its own `OneShotSCML2020Adapter`
(recorded as `"adapted": true` in `compatibility.json`). With SCML 0.9.0 most of them fail on one
SCML bug: when a partner rejects a negotiation the agent requested (all do in these worlds, which
open the negotiations themselves), negmas returns a record without a mechanism and
`SCMLBaseWorld._request_negotiation` asserts `result.mechanism is not None`. The fix (in SCML):
`if not result or result.mechanism is None: return False`. With it, 32 of the 43 run under the 2027
Std rules and 31 under the 2027 OneShot rules (2 seeds, 10 steps). Still failing then: MontyHall,
UnicornAgent, BIUDODY, AgentProjectGC, MercuAgent, CharliesAgent(Collusion), Agent68, MyPaibiuAgent,
YIYAgent, SkyAgent, Lobster.

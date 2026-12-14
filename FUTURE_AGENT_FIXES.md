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
(cells marked `"adapted": true` in `compatibility.json`). SCML 0.9.0's adapter crashed most of
them; SCML master (d808518, not yet released) fixes it, and the table's adapted cells were run
with it: 36 of the agents then run under the 2027 Std rules and 35 under the 2027 OneShot rules.
Still failing there (agent-side, not investigated): MontyHall, UnicornAgent, MercuAgent,
AgentProjectGC, BIUDODY, CharliesAgent(Collusion), YIYAgent, SkyAgent, Lobster.

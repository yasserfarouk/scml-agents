# Agent fixes left for later

Agents that do not run with current NegMAS/SCML and need more than a small change. Their status is
recorded in `scml_agents/compatibility.json` (rebuild with `python -m tests.compat_table`).

- **YIYAgent (2021 std, team_78)**: its `models/sold_quantity_*_predictor_init.pkl` random forests
  were pickled with scikit-learn 0.22; scikit-learn >= 1.3 rejects their tree node arrays (no
  `missing_go_to_left` field). Possible fix: a loader that adds the field (it only matters for NaN
  inputs) and the renamed estimator attributes, checked against predictions computed with
  scikit-learn 0.22 (only installable in an x86-64 Linux container).
- **MercuAgent (2020, team_18)**: drives one shared `AspirationNegotiator` by swapping `_nmi` into
  it. Its utility function has no outcome space, so NegMAS >= 0.9 cannot find its utility range
  (fails the same way on NegMAS 0.10.23). It worked on NegMAS 0.8, whose negotiator presorted the
  negotiation's own outcomes lazily on first use. Possible fix: a NegMAS 0.8-style inner negotiator
  (like `scml_agents/_negmas08.py`, plus 0.8's propose/respond) with the same lazy timing.
- **MontyHall (2020)**: its uncertainty models (`nvm_lib2/data2`) cover only 3-5 intermediate
  products and 50-100 steps; other worlds have no model. `nvm_lib/data_generator.py` shows how the
  author built them from executed contracts of logged SCML worlds, so missing sizes could be
  generated the same way. On macOS arm64 pulp's bundled CBC is x86-only (works on x86-64 Linux).
- **MhiranoAgent (2020)**: fails its own assertion (a pending sale in the past) in some worlds.

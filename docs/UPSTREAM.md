# Vendored upstream code

`planner_bench/predictors/vendored_base.py` contains the `BasePredictor` class
copied from NVIDIA Dynamo, Apache-2.0.

- Source: `components/src/dynamo/planner/core/load/predictors.py`
- Repo: https://github.com/ai-dynamo/dynamo
- Pinned commit: 86f84b9486905c2bfaa4b756c9fa39f04ecf5ebd

Changes from upstream: Dynamo-internal imports (`PlannerConfig`,
`configure_dynamo_logging`) removed, because planner-bench does not depend on the
Dynamo package. The method bodies are unmodified.

`tests/test_predictors_contract.py::test_vendored_base_matches_upstream` fetches
the pinned file and asserts our copy still matches. It is marked `network` and
skipped by default.

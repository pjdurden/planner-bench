import pytest
from planner_bench.predictors import BasePredictor, get_predictor
from planner_bench.predictors.simple import ConstantPredictor, OraclePredictor

CONTRACT_PREDICTORS = ["constant"]


@pytest.mark.parametrize("name", CONTRACT_PREDICTORS)
def test_registry_returns_a_class_for_each_name(name):
    assert issubclass(get_predictor(name), BasePredictor)


def test_unknown_predictor_name_raises():
    with pytest.raises(KeyError):
        get_predictor("does-not-exist")


def test_nan_is_coerced_to_zero():
    p = ConstantPredictor()
    p.add_data_point(5.0)
    p.add_data_point(float("nan"))
    assert p.get_last_value() == 0.0


def test_leading_zeros_are_skipped_until_first_nonzero():
    p = ConstantPredictor()
    p.add_data_point(0.0)
    p.add_data_point(0.0)
    assert p.data_buffer == []
    p.add_data_point(3.0)
    p.add_data_point(0.0)
    assert p.data_buffer == [3.0, 0.0]


def test_reset_idle_skip_restores_the_skipping_behaviour():
    p = ConstantPredictor()
    p.add_data_point(3.0)
    p.reset_idle_skip()
    p.add_data_point(0.0)
    assert p.data_buffer == [3.0]


def test_get_last_value_on_empty_buffer_is_zero():
    assert ConstantPredictor().get_last_value() == 0.0


def test_constant_predicts_the_last_value():
    p = ConstantPredictor()
    for v in (1.0, 2.0, 7.0):
        p.add_data_point(v)
    assert p.predict_next() == 7.0


def test_oracle_predicts_the_interval_it_is_being_asked_about():
    """Mirrors the runner: consume interval k-1's actual, then forecast interval k."""
    actuals = [10.0, 20.0, 30.0]
    p = OraclePredictor()
    p.set_future(actuals)
    p.add_data_point(actuals[0])      # consumed interval 0
    assert p.predict_next() == 20.0   # now forecasting interval 1
    p.add_data_point(actuals[1])
    assert p.predict_next() == 30.0


def test_oracle_falls_back_to_last_value_past_the_end_of_the_future():
    p = OraclePredictor()
    p.set_future([10.0, 20.0])
    p.add_data_point(10.0)
    p.add_data_point(20.0)            # consumed 2, there is no _future[2]
    assert p.predict_next() == 20.0


def test_oracle_set_future_clears_stale_state_from_a_prior_run():
    """A reused instance must behave identically to a freshly constructed one."""
    reused = OraclePredictor()
    reused.set_future([1.0, 2.0, 3.0])
    reused.add_data_point(1.0)
    reused.add_data_point(2.0)

    fresh = OraclePredictor()

    reused.set_future([10.0, 20.0, 30.0])
    fresh.set_future([10.0, 20.0, 30.0])

    assert reused.data_buffer == fresh.data_buffer
    assert reused.get_last_value() == fresh.get_last_value()

    for v in (10.0, 20.0, 30.0):
        reused.add_data_point(v)
        fresh.add_data_point(v)
        assert reused.predict_next() == fresh.predict_next()
        assert reused.data_buffer == fresh.data_buffer


import base64
import json
import subprocess
from pathlib import Path


@pytest.mark.network
def test_vendored_base_matches_upstream():
    """Our copy of BasePredictor must still match the pinned upstream file.

    Skipped by default. Run with: pytest -m network
    """
    sha = None
    for line in Path("docs/UPSTREAM.md").read_text().splitlines():
        if line.startswith("- Pinned commit:"):
            sha = line.split(":", 1)[1].strip()
    assert sha and sha != "<SHA from the command above>", "pin a real commit in docs/UPSTREAM.md"

    out = subprocess.run(
        ["gh", "api", f"repos/ai-dynamo/dynamo/contents/components/src/dynamo/planner/"
         f"core/load/predictors.py?ref={sha}"],
        capture_output=True, text=True, check=True,
    )
    upstream = base64.b64decode(json.loads(out.stdout)["content"]).decode()

    ours = Path("planner_bench/predictors/vendored_base.py").read_text()
    body = upstream.split("class BasePredictor(ABC):", 1)[1].split("\nclass ", 1)[0]
    assert body.strip() in ours, "vendored BasePredictor has drifted from upstream"

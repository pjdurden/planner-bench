import math
import pytest
from planner_bench.engine import EngineProfile

PROFILE = EngineProfile(
    prefill_tokens_per_s=20000.0,
    decode_iter_s_at_batch1=0.010,
    batch_slowdown_alpha=0.02,
    max_batch_size=256,
)


def test_prefill_rps_is_zero_when_service_time_exceeds_sla():
    # 40000 tokens at 20000 tok/s takes 2.0s, which already blows a 0.5s TTFT target.
    assert PROFILE.prefill_rps(isl=40000, ttft_sla_s=0.5) == 0.0


def test_prefill_rps_matches_closed_form():
    isl, ttft = 2000.0, 0.5
    s = isl / 20000.0                 # 0.1s service time
    w = ttft - s                      # 0.4s of allowed queueing
    rho = w / (s + w)                 # 0.8
    assert PROFILE.prefill_rps(isl, ttft) == pytest.approx(rho / s)


def test_prefill_rps_rises_as_the_ttft_target_loosens():
    tight = PROFILE.prefill_rps(isl=2000, ttft_sla_s=0.5)
    loose = PROFILE.prefill_rps(isl=2000, ttft_sla_s=1.0)
    assert loose > tight


def test_max_batch_within_itl_is_the_largest_batch_meeting_the_target():
    # t_iter(b) = 0.010 * (1 + 0.02*(b-1)); ITL 50ms allows 1+0.02(b-1) <= 5 -> b <= 201
    assert PROFILE.max_batch_within_itl(itl_sla_s=0.050) == 201


def test_max_batch_is_clamped_by_engine_concurrency():
    small = EngineProfile(20000.0, 0.010, 0.0, max_batch_size=8)
    assert small.max_batch_within_itl(itl_sla_s=0.050) == 8


def test_max_batch_is_zero_when_even_batch_one_misses_itl():
    slow = EngineProfile(20000.0, 0.100, 0.02, max_batch_size=256)
    assert slow.max_batch_within_itl(itl_sla_s=0.050) == 0


def test_decode_rps_follows_littles_law():
    osl, itl = 200.0, 0.050
    b = PROFILE.max_batch_within_itl(itl)
    expected = b / (osl * PROFILE.iter_time_s(b))
    assert PROFILE.decode_rps(osl, itl) == pytest.approx(expected)


def test_decode_rps_falls_as_outputs_get_longer():
    assert PROFILE.decode_rps(400, 0.050) < PROFILE.decode_rps(200, 0.050)


def test_prefill_rps_is_zero_when_isl_is_zero():
    assert PROFILE.prefill_rps(isl=0, ttft_sla_s=1.0) == 0.0


def test_prefill_rps_is_zero_when_isl_is_negative():
    assert PROFILE.prefill_rps(isl=-100, ttft_sla_s=1.0) == 0.0


def test_decode_rps_is_zero_when_osl_is_zero():
    assert PROFILE.decode_rps(osl=0, itl_sla_s=0.050) == 0.0


def test_decode_rps_is_zero_when_osl_is_negative():
    assert PROFILE.decode_rps(osl=-50, itl_sla_s=0.050) == 0.0


def test_decode_rps_is_zero_when_no_batch_meets_the_itl_target():
    slow = EngineProfile(20000.0, 0.100, 0.02, max_batch_size=256)
    assert slow.decode_rps(osl=200, itl_sla_s=0.050) == 0.0


def test_engine_profile_rejects_non_positive_prefill_tokens_per_s():
    with pytest.raises(ValueError):
        EngineProfile(0.0, 0.010, 0.02, max_batch_size=256)


def test_engine_profile_rejects_non_positive_decode_iter_s_at_batch1():
    with pytest.raises(ValueError):
        EngineProfile(20000.0, 0.0, 0.02, max_batch_size=256)


def test_engine_profile_rejects_negative_batch_slowdown_alpha():
    with pytest.raises(ValueError):
        EngineProfile(20000.0, 0.010, -0.01, max_batch_size=256)


def test_engine_profile_rejects_batch_slowdown_alpha_of_one_or_more():
    # The simulator's closed-form decode solve, b* = A*(1-alpha)/(1-B), requires
    # alpha < 1. At alpha >= 1 the numerator can go negative while B = A*alpha
    # stays below 1, so the fixed point comes out negative and would silently
    # clamp to a batch of 1 instead of correctly saturating at max_batch_size.
    with pytest.raises(ValueError):
        EngineProfile(20000.0, 0.010, 1.0, max_batch_size=256)
    with pytest.raises(ValueError):
        EngineProfile(20000.0, 0.010, 1.5, max_batch_size=256)


def test_engine_profile_accepts_batch_slowdown_alpha_just_below_one():
    profile = EngineProfile(20000.0, 0.010, 0.999, max_batch_size=256)
    assert profile.batch_slowdown_alpha == 0.999


def test_engine_profile_rejects_non_positive_max_batch_size():
    with pytest.raises(ValueError):
        EngineProfile(20000.0, 0.010, 0.02, max_batch_size=0)


def test_engine_profile_accepts_zero_batch_slowdown_alpha():
    profile = EngineProfile(20000.0, 0.010, 0.0, max_batch_size=256)
    assert profile.batch_slowdown_alpha == 0.0

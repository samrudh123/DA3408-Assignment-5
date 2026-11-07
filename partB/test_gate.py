"""Tests for eta_mlflow.decide()."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eta_mlflow import decide  # noqa: E402

PROD = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 3.0}
GOOD = {"mae": 8.0, "mae_rush": 10.0, "mae_rain": 9.0, "p95_ms": 4.0}


def cand(**kw):
    return {**GOOD, **kw}


def failed(result):
    return sorted(k for k, ok in result["criteria"].items() if not ok)


def test_clear_improvement_is_promoted():
    r = decide(PROD, GOOD)
    assert r["promote"] is True
    assert set(r["criteria"]) == {"mae_gain", "latency_p95", "rush_slice", "rain_slice"}
    assert all(r["criteria"].values())


def test_identical_model_is_not_promoted():
    r = decide(PROD, dict(PROD))
    assert r["promote"] is False and failed(r) == ["mae_gain"]


# ---- overall MAE gain: 3 % of 10.0 = 0.3 -> cand.mae must be <= 9.70
@pytest.mark.parametrize("mae,expected", [(9.70, True),      # exactly on the boundary
                                          (9.69, True),      # just inside
                                          (9.71, False)])    # just outside (gain 2.9 %)
def test_mae_gain_boundary(mae, expected):
    r = decide(PROD, cand(mae=mae, mae_rush=PROD["mae_rush"], mae_rain=PROD["mae_rain"]))
    assert r["criteria"]["mae_gain"] is expected
    assert r["promote"] is expected


def test_custom_min_rel_gain():
    assert decide(PROD, GOOD, min_rel_gain=0.20)["promote"] is True     # gain is exactly 20 %
    r = decide(PROD, GOOD, min_rel_gain=0.60)
    assert r["promote"] is False and failed(r) == ["mae_gain"]


# ---- latency: cand.p95_ms <= max_p95_ms (prod's latency is irrelevant)
@pytest.mark.parametrize("p95,expected", [(10.0, True), (9.99, True), (10.01, False)])
def test_latency_boundary(p95, expected):
    r = decide(PROD, cand(p95_ms=p95))
    assert r["criteria"]["latency_p95"] is expected and r["promote"] is expected


def test_latency_custom_threshold():
    r = decide(PROD, cand(p95_ms=4.0), max_p95_ms=3.5)
    assert r["promote"] is False and failed(r) == ["latency_p95"]


# ---- slices: cand slice MAE <= prod slice MAE * (1 + 0.05)
@pytest.mark.parametrize("rush,expected", [(12.6, True),    # +5.0 % exactly
                                           (12.59, True),   # +4.9 %
                                           (12.61, False)]) # +5.1 %
def test_rush_slice_boundary(rush, expected):
    r = decide(PROD, cand(mae_rush=rush))
    assert r["criteria"]["rush_slice"] is expected and r["promote"] is expected


@pytest.mark.parametrize("rain,expected", [(11.55, True), (11.54, True), (11.56, False)])
def test_rain_slice_boundary(rain, expected):
    r = decide(PROD, cand(mae_rain=rain))
    assert r["criteria"]["rain_slice"] is expected and r["promote"] is expected


def test_better_overall_but_one_slice_regresses_is_blocked():
    # 30 % better on average, yet 20 % worse in the rain: the slice rule must veto
    r = decide(PROD, cand(mae=7.0, mae_rain=13.2))
    assert r["criteria"]["mae_gain"] is True
    assert r["promote"] is False and failed(r) == ["rain_slice"]


def test_max_slice_regression_zero_allows_equal_but_not_worse():
    assert decide(PROD, cand(mae_rush=12.0), max_slice_regression=0.0)["criteria"]["rush_slice"] is True
    assert decide(PROD, cand(mae_rush=12.01), max_slice_regression=0.0)["criteria"]["rush_slice"] is False


def test_multiple_failures_reported_and_inputs_untouched():
    p, c = copy.deepcopy(PROD), cand(mae=9.9, p95_ms=50.0, mae_rush=20.0, mae_rain=20.0)
    c_before = copy.deepcopy(c)
    r = decide(p, c)
    assert r["promote"] is False
    assert failed(r) == ["latency_p95", "mae_gain", "rain_slice", "rush_slice"]
    assert p == PROD and c == c_before
    assert decide(p, c) == r

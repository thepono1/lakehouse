import math

from lakehouse import gate


def test_fails_closed_on_missing_metrics():
    ok, gates = gate.evaluate({"n_trades": 100})
    assert not ok and not any(g.passed for g in gates if g.name != "n_trades")


def test_strong_edge_passes():
    rets = [0.02, 0.03, -0.005, 0.025] * 20  # n=80, big t
    m = gate.metrics_from_returns(rets, n_trials=1)
    ok, _ = gate.evaluate(m)
    assert ok and m["alpha_t"] > 1.96 and m["dsr"] > 0.95


def test_noise_fails_and_deflation_lowers_dsr():
    rets = [0.01, -0.01, 0.012, -0.009] * 10
    one = gate.metrics_from_returns(rets, n_trials=1)
    many = gate.metrics_from_returns(rets, n_trials=50, sr_var=0.05)
    assert many["dsr"] < one["dsr"]
    assert not gate.evaluate(many)[0]


def test_too_few_trades_fails_even_with_great_sharpe():
    m = gate.metrics_from_returns([0.05, 0.04, 0.06, 0.05], n_trials=1)
    assert not gate.evaluate(m)[0] and m["n_trades"] == 4


def test_constant_returns_have_no_metrics():
    m = gate.metrics_from_returns([0.01] * 40)
    assert m["alpha_t"] is None and not gate.evaluate(m)[0]


def test_dsr_nan_is_failure():
    assert not gate.evaluate({"alpha_t": 5, "dsr": float("nan"), "net_sharpe": 1, "n_trades": 99})[0]
    assert math.isclose(gate._norm_ppf(0.975), 1.959964, abs_tol=1e-4)

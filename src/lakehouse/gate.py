"""Strategy gate, mirrored from quant_v4 kaleo/analysis/portfolio_gate.py (same thresholds, same
fail-closed rule). Pure Python so MLflow runs can call it anywhere.

Honest limits: alpha_t here is the t-stat of mean net per-trade return against zero. The quant_v4
gate regresses on market and momentum factors; this lakehouse has no factor data, so it is a
proxy and is labelled as such in every run. net_sharpe is per-trade (not annualised)."""
import math
from dataclasses import dataclass

ALPHA_T_MIN = 1.96
DSR_MIN = 0.95
N_TRADES_MIN = 30
EULER_GAMMA = 0.5772156649015329


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    # bisection on the cdf is plenty for one call per run
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def moments(returns: list[float]) -> dict:
    n = len(returns)
    if n < 2:
        return {"n": n, "mean": None, "std": None, "skew": 0.0, "kurt": 3.0}
    mean = sum(returns) / n
    var = sum((r - mean) ** 2 for r in returns) / (n - 1)
    std = math.sqrt(var)
    if std == 0:
        return {"n": n, "mean": mean, "std": 0.0, "skew": 0.0, "kurt": 3.0}
    m = lambda k: sum((r - mean) ** k for r in returns) / n  # noqa: E731
    return {"n": n, "mean": mean, "std": std, "skew": m(3) / m(2) ** 1.5, "kurt": m(4) / m(2) ** 2}


def deflated_sharpe(sr: float, n: int, skew: float, kurt: float, n_trials: int, sr_var: float) -> float:
    """Bailey and Lopez de Prado DSR: probability the true Sharpe beats the best of n_trials noise Sharpes.
    sr is per-period, sr_var the variance of Sharpe estimates across the trials tried."""
    if n < 3 or n_trials < 1:
        return float("nan")
    if n_trials == 1 or sr_var <= 0:
        sr0 = 0.0
    else:
        sr0 = math.sqrt(sr_var) * (
            (1 - EULER_GAMMA) * _norm_ppf(1 - 1 / n_trials)
            + EULER_GAMMA * _norm_ppf(1 - 1 / (n_trials * math.e))
        )
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr * sr
    if denom <= 0:
        return float("nan")
    return _norm_cdf((sr - sr0) * math.sqrt(n - 1) / math.sqrt(denom))


def metrics_from_returns(net_returns: list[float], n_trials: int = 1, sr_var: float = 0.0) -> dict:
    m = moments(net_returns)
    if m["mean"] is None or not m["std"]:
        return {"n_trades": m["n"], "alpha_t": None, "net_sharpe": None, "dsr": None, "mean_net_return": m["mean"]}
    sr = m["mean"] / m["std"]
    return {
        "n_trades": m["n"],
        "mean_net_return": m["mean"],
        "net_sharpe": sr,
        "alpha_t": sr * math.sqrt(m["n"]),  # t-stat of the mean vs 0
        "dsr": deflated_sharpe(sr, m["n"], m["skew"], m["kurt"], n_trials, sr_var),
    }


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    detail: str


def evaluate(metrics: dict) -> tuple[bool, list[GateResult]]:
    """All four gates must pass. A missing or NaN metric fails closed."""
    def num(k):
        v = metrics.get(k)
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)

    a, d, s, n = (num(k) for k in ("alpha_t", "dsr", "net_sharpe", "n_trades"))
    gates = [
        GateResult("alpha_t", a is not None and a >= ALPHA_T_MIN, f"{a} vs >= {ALPHA_T_MIN}"),
        GateResult("dsr", d is not None and d >= DSR_MIN, f"{d} vs >= {DSR_MIN}"),
        GateResult("net_sharpe", s is not None and s > 0, f"{s} vs > 0"),
        GateResult("n_trades", n is not None and n >= N_TRADES_MIN, f"{n} vs >= {N_TRADES_MIN}"),
    ]
    return all(g.passed for g in gates), gates

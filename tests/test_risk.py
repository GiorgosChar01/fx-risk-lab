from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fxrisk import risk


def _series(values, start="2020-01-01") -> pd.Series:
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_ewma_sigma_has_no_lookahead() -> None:
    rng = np.random.default_rng(1)
    base = _series(rng.normal(0.0, 0.01, 120))
    sigma = risk.ewma_sigma_path(base, lam=0.94, init=50)
    assert sigma.iloc[:50].isna().all()
    assert (sigma.iloc[50:] > 0).all()
    assert sigma.iloc[50] == pytest.approx(np.std(base.iloc[:50], ddof=1))

    changed = base.copy()
    changed.iloc[80:] = changed.iloc[80:] * 5.0
    sigma_changed = risk.ewma_sigma_path(changed, lam=0.94, init=50)
    # Forecasts through day 80 use returns only through day 79; day 81 is the
    # first forecast that can reflect the changed return at day 80.
    pd.testing.assert_series_equal(sigma.iloc[:81], sigma_changed.iloc[:81])
    assert not np.allclose(sigma.iloc[82:], sigma_changed.iloc[82:])

    # Manual recursion for day 51.
    var50 = np.var(base.iloc[:50], ddof=1)
    var51 = 0.94 * var50 + 0.06 * base.iloc[50] ** 2
    assert sigma.iloc[51] == pytest.approx(np.sqrt(var51))


def test_historical_var_matches_manual_window() -> None:
    rng = np.random.default_rng(42)
    returns = _series(rng.standard_t(5, 400) * 0.01)
    forecasts = risk.var_historical(returns, window=100, alphas=(0.95, 0.99))
    assert forecasts["var_95"].iloc[:100].isna().all()
    assert forecasts["var_95"].iloc[100:].notna().all()
    t = 150
    past = returns.iloc[t - 100 : t].to_numpy()
    q = np.quantile(past, 0.01)
    assert forecasts["var_99"].iloc[t] == pytest.approx(-q)
    assert forecasts["es_99"].iloc[t] == pytest.approx(-past[past <= q].mean())
    # Forecast at t must not depend on the return on day t.
    changed = returns.copy()
    changed.iloc[t] = 0.50
    changed_fc = risk.var_historical(changed, window=100, alphas=(0.95, 0.99))
    assert changed_fc["var_99"].iloc[t] == pytest.approx(forecasts["var_99"].iloc[t])


def test_normal_var_formula() -> None:
    returns = _series(np.random.default_rng(0).normal(0.001, 0.01, 200))
    fc = risk.var_normal(returns, window=100, alphas=(0.95, 0.99))
    mu = returns.iloc[:100].mean()
    sigma = returns.iloc[:100].std(ddof=1)
    z = stats.norm.ppf(0.01)
    assert fc["var_99"].iloc[100] == pytest.approx(-(mu + z * sigma))
    assert fc["es_99"].iloc[100] == pytest.approx(-mu + sigma * stats.norm.pdf(z) / 0.01)
    assert fc["es_99"].iloc[100] > fc["var_99"].iloc[100]


def test_ewma_normal_and_fhs_outputs() -> None:
    rng = np.random.default_rng(3)
    returns = _series(rng.normal(0.0, 0.008, 500))
    fc_n = risk.var_ewma_normal(returns, init=100, alphas=(0.95, 0.99))
    assert fc_n["var_99"].iloc[:100].isna().all()
    assert (fc_n["var_99"].iloc[100:] > fc_n["var_95"].iloc[100:]).all()
    fc_fhs = risk.var_ewma_fhs(returns, init=100, window=100, alphas=(0.95, 0.99))
    assert fc_fhs["var_99"].iloc[:200].isna().all()
    valid = fc_fhs.iloc[200:]
    assert (valid["var_99"] > valid["var_95"]).all()
    assert (valid["es_99"] > valid["var_99"]).all()
    # FHS at t should be invariant to the day-t return (uses data through t-1).
    changed = returns.copy()
    changed.iloc[300] = 0.25
    fc_changed = risk.var_ewma_fhs(changed, init=100, window=100, alphas=(0.95, 0.99))
    assert fc_changed["var_99"].iloc[300] == pytest.approx(fc_fhs["var_99"].iloc[300])


def test_kupiec_exact_and_misspecified() -> None:
    # 10 exceptions in 1000 days is exactly the 99% target.
    hits = np.zeros(1000, dtype=bool)
    hits[::100] = True
    lr, p = risk.kupiec_pof(hits, 0.01)
    assert lr == pytest.approx(0.0, abs=1e-10)
    assert p == pytest.approx(1.0)
    # 50 exceptions in 1000 days at 95% is exact; at 99% it is a strong rejection.
    hits2 = np.zeros(1000, dtype=bool)
    hits2[::20] = True
    _, p_exact = risk.kupiec_pof(hits2, 0.05)
    assert p_exact == pytest.approx(1.0)
    lr_bad, p_bad = risk.kupiec_pof(hits2, 0.01)
    assert lr_bad > 80
    assert p_bad < 1e-10
    # No exceptions: finite LR and p-value.
    lr0, p0 = risk.kupiec_pof(np.zeros(250, dtype=bool), 0.01)
    assert np.isfinite(lr0) and 0 <= p0 <= 1


def test_christoffersen_independence() -> None:
    rng = np.random.default_rng(0)
    hits = rng.random(5000) < 0.05
    _, p_ind = risk.christoffersen_independence(hits)
    assert p_ind > 0.01
    clustered = np.zeros(1000, dtype=bool)
    clustered[100:110] = True
    clustered[500:510] = True
    lr, p_clustered = risk.christoffersen_independence(clustered)
    assert lr > 20
    assert p_clustered < 1e-4
    lr_cc, p_cc = risk.christoffersen_cc(clustered, 0.01)
    assert lr_cc > lr
    assert 0 <= p_cc <= 1
    # Degenerate all-zero sequence should not crash.
    lr_zero, p_zero = risk.christoffersen_independence(np.zeros(100, dtype=bool))
    assert lr_zero == 0.0
    assert p_zero == pytest.approx(1.0)


def test_max_rolling_exceptions_and_basel_zone() -> None:
    hits = np.zeros(600, dtype=bool)
    hits[10:20] = True
    hits[300:303] = True
    assert risk.max_rolling_exceptions(hits, 250) == 10
    assert risk.basel_zone(4) == "Green"
    assert risk.basel_zone(5) == "Yellow"
    assert risk.basel_zone(9) == "Yellow"
    assert risk.basel_zone(10) == "Red"


def test_quantile_loss_and_backtest_summary() -> None:
    rng = np.random.default_rng(11)
    returns = _series(rng.normal(0, 0.01, 1200))
    # Constant VaR is not a valid 99% quantile here but exercises the scoring path.
    fc = pd.DataFrame({"var_95": 0.012, "es_95": 0.015, "var_99": 0.020, "es_99": 0.024}, index=returns.index)
    fc.iloc[:100] = np.nan
    summary = risk.backtest_summary(returns, fc, "Dummy")
    assert list(summary["confidence"]) == [0.95, 0.99]
    row99 = summary.set_index("confidence").loc[0.99]
    hits = returns.iloc[100:] < -0.020
    assert row99["n_days"] == 1100
    assert row99["exceptions"] == int(hits.sum())
    assert row99["expected"] == pytest.approx(11.0)
    ql = risk.quantile_loss(returns, fc["var_99"], 0.99)
    assert row99["quantile_loss"] == pytest.approx(ql)
    # A perfect empirical quantile forecast should have a sensible positive tick loss.
    assert row99["quantile_loss"] > 0
    assert row99["worst_250d_exceptions"] <= 20
    assert row99["basel_zone"] in {"Green", "Yellow", "Red"}


def test_fit_garch_t_recovers_volatility_persistence() -> None:
    rng = np.random.default_rng(2024)
    n = 900
    omega, alpha, beta, nu = 0.02, 0.08, 0.90, 6.0
    eps = np.zeros(n)
    var = np.zeros(n)
    var[0] = omega / (1 - alpha - beta)
    t_draws = rng.standard_t(nu, size=n) * np.sqrt((nu - 2) / nu)
    for t in range(1, n):
        var[t] = omega + alpha * eps[t - 1] ** 2 + beta * var[t - 1]
        eps[t] = np.sqrt(var[t]) * t_draws[t]
    returns = _series(eps / 100.0)
    params = risk.fit_garch_t(returns)
    assert params.converged
    assert 0.0 <= params.alpha < 0.5
    assert 0.0 < params.beta < 0.999
    assert params.alpha + params.beta < 1.0
    assert params.alpha + params.beta > 0.7
    assert 2.1 <= params.nu <= 100
    assert params.omega > 0


def test_garch_rolling_forecasts_are_causal_and_ordered() -> None:
    rng = np.random.default_rng(5)
    returns = _series(rng.normal(0, 0.007, 420) * np.exp(0.5 * np.sin(np.arange(420) / 30)))
    fc = risk.var_garch_t(returns, init=200, refit_every=100, alphas=(0.95, 0.99))
    assert fc.iloc[:200].isna().all().all()
    valid = fc.iloc[200:]
    assert valid.notna().all().all()
    assert (valid["var_99"] > valid["var_95"]).all()
    assert (valid["es_99"] > valid["var_99"]).all()
    assert (valid["var_95"] > 0).all()

    # A large negative shock on day 250 must raise VaR on day 251, not on day 250.
    shocked = returns.copy()
    shocked.iloc[250] = -0.08
    fc2 = risk.var_garch_t(shocked, init=200, refit_every=100, alphas=(0.95, 0.99))
    assert fc2["var_99"].iloc[250] == pytest.approx(fc["var_99"].iloc[250])
    assert fc2["var_99"].iloc[251] > fc["var_99"].iloc[251]


def test_student_t_es_matches_numerical_tail() -> None:
    rng = np.random.default_rng(123)
    nu = 5.0
    draws = rng.standard_t(nu, size=1_500_000) * np.sqrt((nu - 2) / nu)
    for alpha in (0.95, 0.99):
        q = np.quantile(draws, 1 - alpha)
        simulated_es = -draws[draws <= q].mean()
        assert risk._unit_t_es(alpha, nu) == pytest.approx(simulated_es, rel=0.02)


def test_compute_var_forecasts_dispatch() -> None:
    returns = _series(np.random.default_rng(0).normal(0, 0.01, 300))
    with pytest.raises(ValueError, match="Unknown risk model"):
        risk.compute_var_forecasts(returns, "NotAModel")
    fc = risk.compute_var_forecasts(returns, "EWMA-Normal", ewma_init=100)
    assert {"var_95", "var_99", "es_95", "es_99"}.issubset(fc.columns)

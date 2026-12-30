from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fxrisk import analytics as an


def test_drawdown_and_annualised_return() -> None:
    returns = pd.Series([0.10, -0.20, 0.05, 0.10])
    dd = an.drawdown_series(returns)
    # Wealth: 1.10 -> 0.88 -> 0.924 -> 1.0164; peak 1.10; trough drawdown -20%.
    assert dd.min() == pytest.approx(-0.20)
    assert dd.iloc[-1] == pytest.approx(1.0164 / 1.10 - 1.0)
    expected_ann = (1.0164 ** (252 / 4)) - 1.0
    assert an.annualized_return(returns) == pytest.approx(expected_ann)


def test_historical_var_es_known_distribution() -> None:
    # Uniform losses -10%..-1%: 1st percentile is interpolation, ES is mean of tail.
    returns = pd.Series(np.linspace(-0.10, -0.01, 1001))
    var95, es95 = an.historical_var_es(returns, 0.95)
    var99, es99 = an.historical_var_es(returns, 0.99)
    assert var95 == pytest.approx(0.0955, abs=1e-4)
    assert var99 == pytest.approx(0.0991, abs=1e-4)
    assert es99 > var99 > 0
    assert es95 > var95


def test_summary_statistics_shapes(returns: pd.DataFrame) -> None:
    table = an.summary_statistics(returns)
    assert list(table.index) == ["EUR", "JPY", "GBP", "CHF", "AUD", "NZD", "CAD", "NOK", "SEK"]
    assert {"ann_return", "ann_vol", "sharpe", "max_drawdown", "var_99", "es_99"}.issubset(table.columns)
    assert (table["ann_vol"] > 0).all()
    assert (table["max_drawdown"] <= 0).all()
    assert (table["es_99"] >= table["var_99"]).all()


def test_correlation_symmetric_and_unit_diagonal(returns: pd.DataFrame) -> None:
    corr = an.correlation_matrix(returns)
    np.testing.assert_allclose(corr.to_numpy(), corr.to_numpy().T, atol=1e-12)
    np.testing.assert_allclose(np.diag(corr.to_numpy()), 1.0, atol=1e-12)
    assert corr.loc["JPY", "CAD"] == pytest.approx(returns["JPYUSD"].corr(returns["CADUSD"]))


def test_rolling_correlation_bounds(returns: pd.DataFrame) -> None:
    rolling = an.rolling_average_correlation(returns, window=63)
    valid = rolling.dropna()
    assert len(valid) == len(returns) - 62
    assert valid.between(-1.0, 1.0).all()
    assert rolling.iloc[:62].isna().all()
    manual = an._mean_off_diagonal_corr(returns.iloc[:63].to_numpy())
    assert rolling.iloc[62] == pytest.approx(manual)


def test_stress_correlation_summary(returns: pd.DataFrame) -> None:
    out = an.stress_vs_calm_correlation(returns, worst_fraction=0.10)
    assert out["avg_corr_stress"] < out["avg_corr_other"]
    assert out["basket_return_stress_mean"] < 0
    assert out["share_negative_stress"] > out["share_negative_other"]
    assert 0.85 < out["share_negative_stress"] <= 1.0


def test_pca_structure(returns: pd.DataFrame) -> None:
    pca = an.pca_analysis(returns)
    explained, loadings = pca["explained"], pca["loadings"]
    assert explained["explained_variance"].sum() == pytest.approx(1.0)
    assert explained["explained_variance"].is_monotonic_decreasing
    assert explained["cumulative_variance"].iloc[-1] == pytest.approx(1.0)
    # Eigenvalues of a correlation matrix sum to the number of assets.
    assert explained["eigenvalue"].sum() == pytest.approx(9.0)
    np.testing.assert_allclose(loadings.T @ loadings, np.eye(9), atol=1e-10)
    # PC1 is oriented as a positive dollar factor.
    assert (loadings["PC1"] > 0).all()
    assert 0.5 < explained.loc[0, "explained_variance"] < 0.7


def test_acf_and_ljung_box() -> None:
    assert an.acf(np.array([1.0, 2.0, 3.0]), nlags=1)[0] == pytest.approx(1.0)
    rng = np.random.default_rng(7)
    white = rng.normal(size=3000)
    _, p_white = an.ljung_box(white**2, lags=10)
    assert p_white > 0.05
    # Persistent volatility process produces strong serial correlation in squares.
    vol = np.exp(0.6 * np.sin(np.arange(3000) / 30.0))
    hetero = vol * rng.normal(size=3000)
    q, p_hetero = an.ljung_box(hetero**2, lags=10)
    assert q > 50
    assert p_hetero < 1e-6


def test_volatility_clustering_table(returns: pd.DataFrame) -> None:
    table = an.volatility_clustering_table(returns)
    assert "G10_EW" in table.index
    # Eight of nine currencies reject (CHF is the exception) plus the basket row.
    assert (table.drop(index=["CHF", "G10_EW"])["ljung_box_p_10"] < 0.01).sum() == 8
    assert table.loc["CHF", "ljung_box_p_10"] > 0.05
    assert table.loc["G10_EW", "sq_return_acf_1"] > 0.05


def test_risk_contributions_identity(returns: pd.DataFrame) -> None:
    cov = returns.cov() * 252
    w = pd.Series(1.0 / 9.0, index=returns.columns)
    rc = an.risk_contributions(w, cov)
    port_vol = np.sqrt(w.to_numpy() @ cov.to_numpy() @ w.to_numpy())
    assert rc["risk_contribution"].sum() == pytest.approx(port_vol)
    assert rc["risk_share"].sum() == pytest.approx(1.0)
    assert rc["risk_contribution"].iloc[0] == pytest.approx(w.iloc[0] * (cov @ w).iloc[0] / port_vol)


def test_erc_equalises_risk_shares(returns: pd.DataFrame) -> None:
    cov = returns.tail(504).cov() * 252
    w = an.erc_weights(cov)
    assert w.sum() == pytest.approx(1.0)
    assert (w > 0).all()
    rc = an.risk_contributions(w, cov)
    np.testing.assert_allclose(rc["risk_share"].to_numpy(), np.full(9, 1.0 / 9.0), atol=1e-6)
    # Equal-weight shares are not all equal for this covariance matrix.
    rc_eq = an.risk_contributions(pd.Series(1.0 / 9.0, index=cov.index), cov)
    assert rc_eq["risk_share"].max() - rc_eq["risk_share"].min() > 0.05


def test_erc_diagonal_covariance_is_inverse_vol() -> None:
    vols = np.array([0.05, 0.10, 0.20])
    cov = np.diag(vols**2)
    w = an.erc_weights(cov)
    expected = (1.0 / vols) / np.sum(1.0 / vols)
    np.testing.assert_allclose(w.to_numpy(), expected, rtol=1e-6)
    rc = an.risk_contributions(w, cov)
    np.testing.assert_allclose(rc["risk_share"].to_numpy(), [1 / 3, 1 / 3, 1 / 3], atol=1e-9)

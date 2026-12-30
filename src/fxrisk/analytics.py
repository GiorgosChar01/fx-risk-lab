"""Descriptive analytics, dependence, volatility clustering and PCA."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .data import TRADING_DAYS, currency_labels


def wealth_index(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Growth of 1 unit invested at the start of the sample."""
    return (1.0 + returns).cumprod()


def drawdown_series(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Drawdown from the running peak (negative numbers, 0 at a new high)."""
    wealth = wealth_index(returns)
    peak = wealth.cummax()
    return wealth / peak - 1.0


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown_series(returns).min())


def annualized_return(returns: pd.Series, periods: int = TRADING_DAYS) -> float:
    n = returns.count()
    if n == 0:
        return np.nan
    growth = float((1.0 + returns).prod())
    if growth <= 0:
        return -1.0
    return growth ** (periods / n) - 1.0


def annualized_volatility(returns: pd.DataFrame | pd.Series, periods: int = TRADING_DAYS) -> pd.DataFrame | pd.Series | float:
    return returns.std(ddof=1) * np.sqrt(periods)


def sharpe_ratio(returns: pd.Series, periods: int = TRADING_DAYS) -> float:
    std = returns.std(ddof=1)
    if std == 0 or np.isnan(std):
        return np.nan
    return float(returns.mean() / std * np.sqrt(periods))


def sortino_ratio(returns: pd.Series, periods: int = TRADING_DAYS) -> float:
    downside = np.minimum(returns.to_numpy(dtype=float), 0.0)
    downside_dev = np.sqrt(np.mean(downside**2))
    if downside_dev == 0:
        return np.nan
    return float(returns.mean() * periods / (downside_dev * np.sqrt(periods)))


def historical_var_es(returns: pd.Series, alpha: float = 0.99) -> tuple[float, float]:
    """Historical VaR and ES (positive loss numbers) at lower-tail probability 1-alpha."""
    tail = 1.0 - alpha
    q = float(np.quantile(returns.to_numpy(dtype=float), tail, method="linear"))
    tail_losses = returns[returns <= q]
    es = float(-tail_losses.mean()) if len(tail_losses) else -q
    return -q, es


def summary_statistics(returns: pd.DataFrame, periods: int = TRADING_DAYS) -> pd.DataFrame:
    """Per-currency performance and tail-risk summary."""
    rows = {}
    for col in returns.columns:
        r = returns[col].dropna()
        var99, es99 = historical_var_es(r, alpha=0.99)
        var95, _ = historical_var_es(r, alpha=0.95)
        rows[col] = {
            "ann_return": annualized_return(r, periods),
            "ann_vol": float(r.std(ddof=1) * np.sqrt(periods)),
            "sharpe": sharpe_ratio(r, periods),
            "sortino": sortino_ratio(r, periods),
            "skew": float(stats.skew(r, bias=False)),
            "excess_kurtosis": float(stats.kurtosis(r, fisher=True, bias=False)),
            "max_drawdown": max_drawdown(r),
            "worst_day": float(r.min()),
            "best_day": float(r.max()),
            "var_95": var95,
            "var_99": var99,
            "es_99": es99,
            "hit_rate": float((r > 0).mean()),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = currency_labels(table.index)
    table.index.name = "currency"
    return table


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    corr = returns.corr()
    corr.index = currency_labels(corr.index)
    corr.columns = currency_labels(corr.columns)
    return corr


def _mean_off_diagonal_corr(window: np.ndarray) -> float:
    """Mean pairwise correlation for a (observations x assets) window."""
    corr = np.corrcoef(window, rowvar=False)
    n = corr.shape[0]
    if n < 2:
        return np.nan
    mask = ~np.eye(n, dtype=bool)
    return float(np.nanmean(corr[mask]))


def rolling_average_correlation(returns: pd.DataFrame, window: int = 63) -> pd.Series:
    """Rolling mean pairwise correlation across the currency panel."""
    values = returns.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    for end in range(window, len(values) + 1):
        out[end - 1] = _mean_off_diagonal_corr(values[end - window : end])
    return pd.Series(out, index=returns.index, name="avg_pairwise_corr")


def rolling_volatility(returns: pd.DataFrame | pd.Series, window: int = 63, periods: int = TRADING_DAYS):
    return returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(periods)


def stress_vs_calm_correlation(returns: pd.DataFrame, worst_fraction: float = 0.10) -> dict[str, float]:
    """Compare average pairwise correlation on the worst basket days vs other days.

    Stress days are the worst ``worst_fraction`` of equal-weight basket returns.
    Correlation is estimated from all nine currencies on the pooled days.
    """
    basket = returns.mean(axis=1)
    cutoff = basket.quantile(worst_fraction)
    stress_mask = basket <= cutoff
    corr_calm = _mean_off_diagonal_corr(returns.loc[~stress_mask].to_numpy(dtype=float))
    corr_stress = _mean_off_diagonal_corr(returns.loc[stress_mask].to_numpy(dtype=float))
    stress_returns = returns.loc[stress_mask]
    return {
        "worst_decile_cutoff": float(cutoff),
        "avg_corr_stress": corr_stress,
        "avg_corr_other": corr_calm,
        "difference": corr_stress - corr_calm,
        "basket_return_stress_mean": float(basket.loc[stress_mask].mean()),
        "basket_return_other_mean": float(basket.loc[~stress_mask].mean()),
        "share_negative_stress": float((stress_returns < 0).to_numpy().mean()),
        "share_negative_other": float((returns.loc[~stress_mask] < 0).to_numpy().mean()),
        "avg_move_stress": float(stress_returns.to_numpy().mean()),
    }


def pca_analysis(returns: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series]:
    """Principal components of the correlation matrix (standardised returns)."""
    corr = returns.corr().to_numpy(dtype=float)
    eigvals, eigvecs = np.linalg.eigh(corr)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0.0, None)
    eigvecs = eigvecs[:, order]

    # Orient components so that the average loading is positive (easier to read).
    for k in range(eigvecs.shape[1]):
        if eigvecs[:, k].mean() < 0:
            eigvecs[:, k] *= -1.0

    labels = currency_labels(returns.columns)
    explained = pd.DataFrame(
        {
            "component": np.arange(1, len(eigvals) + 1),
            "eigenvalue": eigvals,
            "explained_variance": eigvals / eigvals.sum(),
            "cumulative_variance": np.cumsum(eigvals) / eigvals.sum(),
        }
    )
    loadings = pd.DataFrame(eigvecs, index=labels, columns=[f"PC{i + 1}" for i in range(len(eigvals))])
    loadings.index.name = "currency"
    loadings.attrs["eigenvalues"] = eigvals
    return {"explained": explained, "loadings": loadings}


def acf(x: np.ndarray | pd.Series, nlags: int = 20) -> np.ndarray:
    """Sample autocorrelation function including lag 0 (which equals 1)."""
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return np.full(nlags + 1, np.nan)
    arr = arr - arr.mean()
    denom = float(np.dot(arr, arr))
    if denom == 0:
        return np.array([1.0] + [0.0] * nlags)
    out = np.empty(nlags + 1)
    out[0] = 1.0
    for k in range(1, nlags + 1):
        out[k] = float(np.dot(arr[k:], arr[:-k]) / denom)
    return out


def ljung_box(x: np.ndarray | pd.Series, lags: int = 10) -> tuple[float, float]:
    """Ljung-Box Q statistic and p-value for serial correlation."""
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n <= lags:
        return np.nan, np.nan
    acf_vals = acf(arr, nlags=lags)[1:]
    q = n * (n + 2) * np.sum(acf_vals**2 / (n - np.arange(1, lags + 1)))
    return float(q), float(stats.chi2.sf(q, df=lags))


def volatility_clustering_table(returns: pd.DataFrame, lags: int = 10) -> pd.DataFrame:
    """ACF diagnostics for returns, squared returns and absolute returns."""
    data = returns.copy()
    data["G10_EW"] = data.mean(axis=1)
    data.columns = [*currency_labels(returns.columns), "G10_EW"]
    rows = {}
    for col in data.columns:
        r = data[col]
        r_acf1 = acf(r, 1)[1]
        sq_acf = acf(r**2, 20)
        q_stat, p_val = ljung_box(r**2, lags=lags)
        rows[col] = {
            "return_acf_1": r_acf1,
            "sq_return_acf_1": sq_acf[1],
            "sq_return_acf_5": sq_acf[5],
            "sq_return_acf_20": sq_acf[20],
            "ljung_box_q_10": q_stat,
            "ljung_box_p_10": p_val,
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "series"
    return table


def risk_contributions(weights: pd.Series | np.ndarray, cov: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Euler risk contributions for a long-only portfolio.

    Contribution to portfolio volatility = w_i * (Cov w)_i / sqrt(w'Cov w).
    Percentage contributions sum to 100%.
    """
    w = np.asarray(weights, dtype=float)
    sigma = np.asarray(cov, dtype=float)
    port_var = float(w @ sigma @ w)
    if port_var <= 0:
        raise ValueError("Portfolio variance must be positive.")
    port_vol = np.sqrt(port_var)
    marginal = sigma @ w / port_vol
    contrib = w * marginal
    labels = list(cov.index) if isinstance(cov, pd.DataFrame) else [f"A{i + 1}" for i in range(len(w))]
    table = pd.DataFrame(
        {
            "weight": w,
            "marginal_vol": marginal,
            "risk_contribution": contrib,
            "risk_share": contrib / port_vol,
        },
        index=labels,
    )
    table.index.name = "asset"
    return table


def erc_weights(cov: pd.DataFrame | np.ndarray, tol: float = 1e-10, max_iter: int = 10_000) -> pd.Series:
    """Equal-risk-contribution (naive risk parity) long-only weights.

    Fixed-point iteration on the Euler condition w_i (Sigma w)_i = c:
    w_i <- (w' Sigma w / n) / (Sigma w)_i, with damping and renormalisation.
    For a diagonal covariance matrix this converges to w_i proportional to 1/sigma_i.
    """
    sigma = np.asarray(cov, dtype=float)
    n = sigma.shape[0]
    w = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        marginal = sigma @ w
        port_var = float(w @ marginal)
        if np.any(marginal <= 0):
            raise ValueError("Covariance matrix must be positive definite for ERC weights.")
        w_target = (port_var / n) / marginal
        w_target = np.clip(w_target, 0.0, None)
        w_target = w_target / w_target.sum()
        if np.max(np.abs(w_target - w)) < tol:
            w = w_target
            break
        w = 0.5 * w + 0.5 * w_target
        w = w / w.sum()
    labels = list(cov.index) if isinstance(cov, pd.DataFrame) else [f"A{i + 1}" for i in range(n)]
    return pd.Series(w, index=labels, name="erc_weight")

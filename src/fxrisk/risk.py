"""Volatility models, one-day VaR/ES forecasts and regulatory-style backtests.

All forecasts for day t are conditional on information available at the close
of day t-1. VaR and ES are reported as positive loss magnitudes, so an
exception occurs when ``return_t < -VaR_t``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from scipy.stats import norm

DEFAULT_ALPHAS: tuple[float, ...] = (0.95, 0.99)
MODEL_NAMES: tuple[str, ...] = (
    "Historical",
    "Normal",
    "EWMA-Normal",
    "EWMA-FHS",
    "GARCH-t",
)


def _alpha_tag(alpha: float) -> str:
    return str(int(round(alpha * 100)))


# ---------------------------------------------------------------------------
# Volatility building blocks
# ---------------------------------------------------------------------------


def ewma_sigma_path(returns: pd.Series, lam: float = 0.94, init: int = 250) -> pd.Series:
    """EWMA volatility forecast for each day t using returns through t-1.

    RiskMetrics convention: zero conditional mean, sigma2_t = lam*sigma2_{t-1}
    + (1-lam)*r_{t-1}^2. The first forecast is at position ``init`` and is
    seeded with the sample variance of the first ``init`` returns.
    """
    r = returns.to_numpy(dtype=float)
    n = len(r)
    sigma = np.full(n, np.nan)
    if n <= init:
        return pd.Series(sigma, index=returns.index, name="ewma_sigma")
    var = float(np.var(r[:init], ddof=1))
    for t in range(init, n):
        sigma[t] = np.sqrt(var)
        var = lam * var + (1.0 - lam) * r[t] ** 2
    return pd.Series(sigma, index=returns.index, name="ewma_sigma")


def next_ewma_volatility(returns: pd.Series, lam: float = 0.94, init: int = 250) -> float:
    """One-day-ahead annualised EWMA volatility as of the final observation."""
    r = returns.to_numpy(dtype=float)
    if len(r) <= init:
        return float("nan")
    var = float(np.var(r[:init], ddof=1))
    for value in r[init:]:
        var = lam * var + (1.0 - lam) * value**2
    return float(np.sqrt(var * 252.0))


# ---------------------------------------------------------------------------
# VaR/ES forecast models
# ---------------------------------------------------------------------------


def _empty_forecast(index: pd.Index, alphas: tuple[float, ...]) -> pd.DataFrame:
    cols: dict[str, np.ndarray] = {}
    for alpha in alphas:
        tag = _alpha_tag(alpha)
        cols[f"var_{tag}"] = np.full(len(index), np.nan)
        cols[f"es_{tag}"] = np.full(len(index), np.nan)
    return pd.DataFrame(cols, index=index)


def var_historical(returns: pd.Series, window: int = 500, alphas: tuple[float, ...] = DEFAULT_ALPHAS) -> pd.DataFrame:
    """Rolling historical simulation using the trailing ``window`` returns."""
    r = returns.to_numpy(dtype=float)
    out = _empty_forecast(returns.index, alphas)
    n = len(r)
    if n <= window:
        return out
    # Row j = r[j:j+window]. Row j forecasts day j+window, so the final row
    # (which would forecast a non-existent day n) is discarded.
    windows = np.lib.stride_tricks.sliding_window_view(r, window)[: n - window]
    for alpha in alphas:
        tail_prob = 1.0 - alpha
        tag = _alpha_tag(alpha)
        q = np.quantile(windows, tail_prob, axis=1, method="linear")
        # Forecast for day t = window + j uses window row j (ending at t-1).
        out.loc[out.index[window:], f"var_{tag}"] = -q
        mask = windows <= q[:, None]
        tail_mean = np.where(mask, windows, 0.0).sum(axis=1) / mask.sum(axis=1)
        out.loc[out.index[window:], f"es_{tag}"] = -tail_mean
    return out


def var_normal(returns: pd.Series, window: int = 500, alphas: tuple[float, ...] = DEFAULT_ALPHAS) -> pd.DataFrame:
    """Rolling Gaussian VaR/ES with mean and variance estimated on past returns."""
    out = _empty_forecast(returns.index, alphas)
    mu = returns.rolling(window, min_periods=window).mean().shift(1)
    sigma = returns.rolling(window, min_periods=window).std(ddof=1).shift(1)
    for alpha in alphas:
        tail_prob = 1.0 - alpha
        tag = _alpha_tag(alpha)
        z = norm.ppf(tail_prob)
        out[f"var_{tag}"] = -(mu + z * sigma)
        out[f"es_{tag}"] = -mu + sigma * norm.pdf(z) / tail_prob
    return out


def var_ewma_normal(
    returns: pd.Series,
    lam: float = 0.94,
    init: int = 250,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
) -> pd.DataFrame:
    """RiskMetrics-style EWMA Gaussian VaR/ES (zero conditional mean)."""
    out = _empty_forecast(returns.index, alphas)
    sigma = ewma_sigma_path(returns, lam=lam, init=init).to_numpy()
    for alpha in alphas:
        tail_prob = 1.0 - alpha
        tag = _alpha_tag(alpha)
        z = norm.ppf(tail_prob)
        out[f"var_{tag}"] = -z * sigma
        out[f"es_{tag}"] = sigma * norm.pdf(z) / tail_prob
    return out


def var_ewma_fhs(
    returns: pd.Series,
    lam: float = 0.94,
    init: int = 250,
    window: int = 500,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
) -> pd.DataFrame:
    """EWMA Filtered Historical Simulation (Barone-Adesi et al. style).

    Standardised residuals z_s = r_s / sigma_s are collected over a trailing
    window; the current EWMA volatility scales the empirical tail quantile.
    """
    r = returns.to_numpy(dtype=float)
    n = len(r)
    out = _empty_forecast(returns.index, alphas)
    sigma = ewma_sigma_path(returns, lam=lam, init=init).to_numpy()
    z = np.full(n, np.nan)
    valid = np.isfinite(sigma) & (sigma > 0)
    z[valid] = r[valid] / sigma[valid]

    start = init + window
    if n <= start:
        return out
    for t in range(start, n):
        hist = z[t - window : t]
        hist = hist[np.isfinite(hist)]
        if len(hist) == 0:
            continue
        sig = sigma[t]
        for alpha in alphas:
            tail_prob = 1.0 - alpha
            tag = _alpha_tag(alpha)
            q = float(np.quantile(hist, tail_prob, method="linear"))
            tail = hist[hist <= q]
            out.iat[t, out.columns.get_loc(f"var_{tag}")] = -sig * q
            out.iat[t, out.columns.get_loc(f"es_{tag}")] = -sig * float(tail.mean())
    return out


# ---------------------------------------------------------------------------
# GARCH(1,1) with standardised Student-t innovations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GarchParams:
    """GARCH(1,1)-t parameters. Returns are in percent inside the optimiser."""

    mu: float  # percent per day
    omega: float  # percent^2 per day
    alpha: float
    beta: float
    nu: float
    init_var: float  # percent^2
    converged: bool = True


def _garch_variance_path(eps: np.ndarray, omega: float, alpha: float, beta: float, init_var: float) -> np.ndarray:
    """Conditional variances for each observation; path[0] = init_var."""
    n = len(eps)
    path = np.empty(n)
    if n == 0:
        return path
    path[0] = init_var
    for t in range(1, n):
        path[t] = omega + alpha * eps[t - 1] ** 2 + beta * path[t - 1]
    return path


def _standardized_t_logpdf(z: np.ndarray, nu: float) -> np.ndarray:
    """Log density of a unit-variance Student-t (nu > 2)."""
    scale = np.sqrt(nu / (nu - 2.0))
    return stats.t.logpdf(z * scale, df=nu) + 0.5 * np.log(nu / (nu - 2.0))


def fit_garch_t(returns: pd.Series, initial: GarchParams | None = None) -> GarchParams:
    """Fit a constant-mean GARCH(1,1) with unit-variance Student-t errors.

    Estimation is on returns in percent for numerical stability. Variance
    targeting imposes omega = init_var * (1 - alpha - beta), leaving three
    parameters (alpha, beta, nu) to optimise.
    """
    x = np.asarray(returns.to_numpy(dtype=float), dtype=float) * 100.0
    x = x[np.isfinite(x)]
    if len(x) < 60:
        raise ValueError("At least 60 observations are required to fit GARCH-t.")
    mu = float(x.mean())
    eps = x - mu
    init_var = float(np.var(eps, ddof=1))
    if not np.isfinite(init_var) or init_var <= 0:
        init_var = 1.0

    def objective(theta: np.ndarray) -> float:
        alpha, beta, nu = theta
        persist = alpha + beta
        if alpha < 0 or beta < 0 or persist >= 0.9999 or nu <= 2.01:
            return 1e12
        omega = init_var * (1.0 - persist)
        var = _garch_variance_path(eps, omega, alpha, beta, init_var)
        if np.any(var <= 0) or not np.all(np.isfinite(var)):
            return 1e12
        z = eps / np.sqrt(var)
        loglik = _standardized_t_logpdf(z, nu) - 0.5 * np.log(var)
        value = -float(np.sum(loglik))
        return value if np.isfinite(value) else 1e12

    bounds = [(1e-5, 0.5), (1e-5, 0.999), (2.1, 100.0)]
    if initial is not None:
        starts = [np.array([initial.alpha, initial.beta, initial.nu])]
    else:
        starts = [np.array([0.06, 0.88, 8.0]), np.array([0.12, 0.80, 5.0])]

    best = None
    for start in starts:
        start = np.clip(start, [b[0] for b in bounds], [b[1] for b in bounds])
        res = optimize.minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 250, "ftol": 1e-9},
        )
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    alpha, beta, nu = (float(v) for v in best.x)
    converged = bool(best.success) or np.isfinite(best.fun)
    omega = init_var * (1.0 - alpha - beta)
    return GarchParams(mu=mu, omega=omega, alpha=alpha, beta=beta, nu=nu, init_var=init_var, converged=converged)


def _unit_t_es(alpha: float, nu: float) -> float:
    """Expected shortfall of a unit-variance Student-t at lower-tail probability 1-alpha."""
    tail_prob = 1.0 - alpha
    t_q = float(stats.t.ppf(tail_prob, df=nu))
    pdf = float(stats.t.pdf(t_q, df=nu))
    es_standard_t = (nu + t_q**2) / (nu - 1.0) * pdf / tail_prob
    return es_standard_t * np.sqrt((nu - 2.0) / nu)


def _student_t_var_es_decimal(mu_pct: float, sigma_pct: float, nu: float, alpha: float) -> tuple[float, float]:
    """Convert percent-location GARCH forecasts to decimal VaR and ES losses."""
    mu = mu_pct / 100.0
    sigma = sigma_pct / 100.0
    q = float(stats.t.ppf(1.0 - alpha, df=nu)) * np.sqrt((nu - 2.0) / nu)
    var = -(mu + sigma * q)
    es = -mu + sigma * _unit_t_es(alpha, nu)
    return float(var), float(es)


def var_garch_t(
    returns: pd.Series,
    init: int = 500,
    refit_every: int = 252,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
) -> pd.DataFrame:
    """One-day GARCH(1,1)-t VaR/ES with expanding-window periodic refits.

    Parameters are re-estimated at ``init`` and every ``refit_every`` trading
    days thereafter using only returns available before the forecast day.
    """
    r = np.asarray(returns.to_numpy(dtype=float), dtype=float)
    n = len(r)
    out = _empty_forecast(returns.index, alphas)
    params: GarchParams | None = None
    var_forecast_pct: float | None = None  # variance forecast for the current day
    eps_prev: float | None = None

    for t in range(init, n):
        if params is None or (t - init) % refit_every == 0:
            history = returns.iloc[:t]
            params = fit_garch_t(history, initial=params)
            x = np.asarray(history.to_numpy(dtype=float), dtype=float) * 100.0
            eps = x - params.mu
            path = _garch_variance_path(eps, params.omega, params.alpha, params.beta, params.init_var)
            eps_prev = float(eps[-1])
            var_forecast_pct = params.omega + params.alpha * eps_prev**2 + params.beta * float(path[-1])
        else:
            assert params is not None and eps_prev is not None and var_forecast_pct is not None
            var_forecast_pct = params.omega + params.alpha * eps_prev**2 + params.beta * var_forecast_pct

        assert params is not None and var_forecast_pct is not None
        sigma_pct = float(np.sqrt(max(var_forecast_pct, 1e-12)))
        for alpha in alphas:
            var, es = _student_t_var_es_decimal(params.mu, sigma_pct, params.nu, alpha)
            tag = _alpha_tag(alpha)
            out.iat[t, out.columns.get_loc(f"var_{tag}")] = var
            out.iat[t, out.columns.get_loc(f"es_{tag}")] = es

        # Update for the next day using the return observed today.
        eps_today = r[t] * 100.0 - params.mu
        eps_prev = float(eps_today)

    return out


def compute_var_forecasts(
    returns: pd.Series,
    model: str,
    *,
    window: int = 500,
    lam: float = 0.94,
    ewma_init: int = 250,
    fhs_window: int = 500,
    garch_init: int = 500,
    garch_refit_every: int = 252,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
) -> pd.DataFrame:
    """Dispatch to a named VaR/ES model."""
    if model == "Historical":
        return var_historical(returns, window=window, alphas=alphas)
    if model == "Normal":
        return var_normal(returns, window=window, alphas=alphas)
    if model == "EWMA-Normal":
        return var_ewma_normal(returns, lam=lam, init=ewma_init, alphas=alphas)
    if model == "EWMA-FHS":
        return var_ewma_fhs(returns, lam=lam, init=ewma_init, window=fhs_window, alphas=alphas)
    if model == "GARCH-t":
        return var_garch_t(returns, init=garch_init, refit_every=garch_refit_every, alphas=alphas)
    raise ValueError(f"Unknown risk model: {model!r}. Choose from {MODEL_NAMES}.")


# ---------------------------------------------------------------------------
# Backtests and scoring
# ---------------------------------------------------------------------------


def kupiec_pof(hits: pd.Series | np.ndarray, tail_prob: float) -> tuple[float, float]:
    """Kupiec (1995) unconditional coverage likelihood-ratio test."""
    arr = np.asarray(hits, dtype=bool)
    n = len(arr)
    x = int(arr.sum())
    if n == 0:
        return np.nan, np.nan
    p = float(tail_prob)
    pi = x / n
    ll_alt = special.xlogy(x, pi) + special.xlogy(n - x, 1.0 - pi)
    ll_null = special.xlogy(x, p) + special.xlogy(n - x, 1.0 - p)
    lr = max(0.0, 2.0 * (ll_alt - ll_null))
    return float(lr), float(stats.chi2.sf(lr, df=1))


def _transition_counts(hits: np.ndarray) -> tuple[int, int, int, int]:
    prev, curr = hits[:-1], hits[1:]
    n00 = int(np.sum(~prev & ~curr))
    n01 = int(np.sum(~prev & curr))
    n10 = int(np.sum(prev & ~curr))
    n11 = int(np.sum(prev & curr))
    return n00, n01, n10, n11


def christoffersen_independence(hits: pd.Series | np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) Markov independence LR test."""
    arr = np.asarray(hits, dtype=bool)
    if len(arr) < 2:
        return np.nan, np.nan
    n00, n01, n10, n11 = _transition_counts(arr)
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    total = n00 + n01 + n10 + n11
    pi = (n01 + n11) / total if total else 0.0
    ll_null = special.xlogy(n01 + n11, pi) + special.xlogy(n00 + n10, 1.0 - pi)
    ll_alt = (
        special.xlogy(n01, pi01)
        + special.xlogy(n00, 1.0 - pi01)
        + special.xlogy(n11, pi11)
        + special.xlogy(n10, 1.0 - pi11)
    )
    lr = max(0.0, 2.0 * (ll_alt - ll_null))
    return float(lr), float(stats.chi2.sf(lr, df=1))


def christoffersen_cc(hits: pd.Series | np.ndarray, tail_prob: float) -> tuple[float, float]:
    """Christoffersen conditional coverage LR test (chi-square, 2 df)."""
    lr_uc, _ = kupiec_pof(hits, tail_prob)
    lr_ind, _ = christoffersen_independence(hits)
    lr_cc = max(0.0, float(lr_uc + lr_ind))
    return float(lr_cc), float(stats.chi2.sf(lr_cc, df=2))


def basel_zone(exceptions: int) -> str:
    """Basel traffic-light zone for 99% VaR exceptions in a 250-day window."""
    if exceptions <= 4:
        return "Green"
    if exceptions <= 9:
        return "Yellow"
    return "Red"


def max_rolling_exceptions(hits: pd.Series | np.ndarray, window: int = 250) -> int:
    arr = pd.Series(np.asarray(hits, dtype=float))
    if len(arr) == 0:
        return 0
    if len(arr) < window:
        return int(arr.sum())
    return int(arr.rolling(window).sum().max())


def quantile_loss(returns: pd.Series, var: pd.Series, alpha: float) -> float:
    """Mean asymmetric tick (pinball) loss for the predicted lower-tail quantile."""
    valid = returns.notna() & var.notna()
    y = returns[valid].to_numpy(dtype=float)
    q = -var[valid].to_numpy(dtype=float)
    hit = y < q
    loss = (alpha - hit.astype(float)) * (y - q)
    return float(np.mean(loss))


def backtest_summary(
    returns: pd.Series,
    forecasts: pd.DataFrame,
    model: str,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
) -> pd.DataFrame:
    """Summarise exceedances, coverage tests and loss scores for one model."""
    rows = []
    for alpha in alphas:
        tag = _alpha_tag(alpha)
        var_col, es_col = f"var_{tag}", f"es_{tag}"
        valid = returns.notna() & forecasts[var_col].notna()
        r = returns[valid]
        var = forecasts.loc[valid, var_col]
        es = forecasts.loc[valid, es_col]
        hits = r < -var
        p = 1.0 - alpha
        x = int(hits.sum())
        n = len(hits)
        lr_uc, p_uc = kupiec_pof(hits, p)
        lr_ind, p_ind = christoffersen_independence(hits)
        lr_cc, p_cc = christoffersen_cc(hits, p)
        worst_window = max_rolling_exceptions(hits, 250)
        es_ratio = float((-r[hits]).mean() / es[hits].mean()) if x > 0 and es[hits].mean() > 0 else np.nan
        rows.append(
            {
                "model": model,
                "confidence": alpha,
                "n_days": n,
                "exceptions": x,
                "expected": n * p,
                "exception_rate": x / n,
                "kupiec_lr": lr_uc,
                "kupiec_p": p_uc,
                "independence_lr": lr_ind,
                "independence_p": p_ind,
                "cc_lr": lr_cc,
                "cc_p": p_cc,
                "quantile_loss": quantile_loss(r, var, alpha),
                "avg_var": float(var.mean()),
                "avg_es": float(es.mean()),
                "es_ratio": es_ratio,
                "worst_250d_exceptions": worst_window,
                "basel_zone": basel_zone(worst_window) if alpha == 0.99 else "",
                "hit_rate": x / n,
            }
        )
    return pd.DataFrame(rows)

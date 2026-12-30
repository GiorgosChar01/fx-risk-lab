"""End-to-end analysis pipeline, artefact export and Markdown report builder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import __version__
from . import analytics as an
from . import plots
from .data import (
    TRADING_DAYS,
    build_usd_panel,
    currency_labels,
    data_quality_summary,
    fx_returns,
    load_ecb_quotes,
)
from .risk import (
    MODEL_NAMES,
    backtest_summary,
    compute_var_forecasts,
    next_ewma_volatility,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass
class AnalysisResult:
    output_dir: Path
    summary: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    basket_forecasts: dict[str, pd.DataFrame]


def _resolve_path(value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def _load_config(config_path: str | Path | None) -> tuple[dict[str, Any], Path]:
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return config, path.resolve().parent


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot JSON-serialise object of type {type(value)!r}")


def _stress_episode_table(returns: pd.DataFrame, periods: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    basket = returns.mean(axis=1)
    for name, (start, end) in periods.items():
        sub = returns.loc[start:end]
        b = basket.loc[start:end]
        corr = sub.corr().to_numpy()
        avg_corr = corr[~np.eye(corr.shape[0], dtype=bool)].mean()
        rows.append(
            {
                "episode": name,
                "start": sub.index.min().strftime("%Y-%m-%d"),
                "end": sub.index.max().strftime("%Y-%m-%d"),
                "days": len(sub),
                "basket_ann_return": an.annualized_return(b),
                "basket_ann_vol": float(b.std(ddof=1) * np.sqrt(TRADING_DAYS)),
                "basket_max_drawdown": an.max_drawdown(b),
                "avg_pairwise_corr": float(avg_corr),
                "share_negative": float((sub < 0).to_numpy().mean()),
            }
        )
    return pd.DataFrame(rows)


def _run_var_suite(
    returns: pd.Series,
    risk_cfg: dict[str, Any],
    models: tuple[str, ...] = MODEL_NAMES,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.Timestamp]:
    alphas = tuple(sorted(float(a) for a in risk_cfg.get("confidence_levels", [0.95, 0.99])))
    kwargs = dict(
        window=int(risk_cfg.get("var_window", 500)),
        lam=float(risk_cfg.get("ewma_lambda", 0.94)),
        ewma_init=int(risk_cfg.get("ewma_init", 250)),
        fhs_window=int(risk_cfg.get("fhs_window", 500)),
        garch_init=int(risk_cfg.get("garch_init", 500)),
        garch_refit_every=int(risk_cfg.get("garch_refit_every", 252)),
        alphas=alphas,
    )
    forecasts = {model: compute_var_forecasts(returns, model, **kwargs) for model in models}
    common_start = max(frame.dropna(how="all").index.min() for frame in forecasts.values())
    trimmed_returns = returns.loc[common_start:]
    trimmed_forecasts = {model: frame.loc[common_start:] for model, frame in forecasts.items()}
    summaries = [
        backtest_summary(trimmed_returns, trimmed_forecasts[model], model, alphas=alphas)
        for model in models
    ]
    table = pd.concat(summaries, ignore_index=True)
    return trimmed_forecasts, table, common_start


def _order_panel_summary(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.copy()
    panel["model"] = pd.Categorical(panel["model"], categories=list(MODEL_NAMES), ordered=True)
    panel = panel.sort_values(["confidence", "model"]).reset_index(drop=True)
    panel["model"] = panel["model"].astype(str)
    return panel


def run_analysis(
    config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    skip_panel: bool = False,
) -> AnalysisResult:
    """Run the full FX Risk Lab pipeline and export figures, tables and report."""
    config, config_dir = _load_config(config_path)
    data_cfg = config.get("data", {})
    analytics_cfg = config.get("analytics", {})
    risk_cfg = config.get("risk", {})

    quotes_path = _resolve_path(data_cfg.get("quotes_path", "data/ecb_g10_quotes.csv"), config_dir)
    out_dir = Path(output_dir) if output_dir is not None else PROJECT_ROOT / "reports"
    out_dir = out_dir.resolve()
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    quotes_all = load_ecb_quotes(quotes_path)
    panel_all = build_usd_panel(quotes_all)
    returns_all = fx_returns(panel_all)

    start = data_cfg.get("start")
    end = data_cfg.get("end")
    panel = panel_all.loc[pd.Timestamp(start) if start else panel_all.index[0] : pd.Timestamp(end) if end else panel_all.index[-1]]
    quotes = quotes_all.loc[panel.index[0] : panel.index[-1]]
    returns = fx_returns(panel)

    quality = data_quality_summary(quotes, panel, returns)
    quality.to_csv(table_dir / "data_quality.csv", index=False)

    # The risk snapshot uses the last 504 daily returns available in the sample.
    # -------------------------------------------------------- performance/risk
    currency_stats = an.summary_statistics(returns)
    basket = returns.mean(axis=1).rename("G10_EW")
    stats_with_basket = an.summary_statistics(returns.assign(G10_EW=basket))
    stats_with_basket.to_csv(table_dir / "currency_statistics.csv", index=True)

    corr = an.correlation_matrix(returns)
    corr_raw = corr.copy()
    corr_raw.index = [f"{c}USD" for c in corr_raw.index]
    corr_raw.to_csv(table_dir / "correlation_matrix.csv", index_label="currency")
    stress_stats = an.stress_vs_calm_correlation(returns)

    rolling_window = int(analytics_cfg.get("rolling_window", 63))
    rolling_corr = an.rolling_average_correlation(returns, window=rolling_window)
    corr_quantiles = rolling_corr.dropna().quantile([0.05, 0.25, 0.50, 0.75, 0.95]).to_dict()
    rolling_corr_summary = {
        "window": rolling_window,
        "min": float(rolling_corr.min()),
        "min_date": rolling_corr.idxmin().strftime("%Y-%m-%d"),
        "max": float(rolling_corr.max()),
        "max_date": rolling_corr.idxmax().strftime("%Y-%m-%d"),
        "quantiles": {str(k): float(v) for k, v in corr_quantiles.items()},
    }

    pca = an.pca_analysis(returns)
    explained = pca["explained"]
    loadings = pca["loadings"]
    explained.to_csv(table_dir / "pca_explained_variance.csv", index=False)
    loadings.to_csv(table_dir / "pca_loadings.csv", index=True)

    vol_cluster = an.volatility_clustering_table(returns)
    vol_cluster.to_csv(table_dir / "volatility_clustering.csv", index=True)

    stress_periods: dict[str, list[str]] = analytics_cfg.get("stress_periods", {}) or {}
    stress_table = _stress_episode_table(returns, stress_periods)
    stress_table.to_csv(table_dir / "stress_episodes.csv", index=False)

    # ---------------------------------------------------------- risk snapshot
    lookback = int(risk_cfg.get("risk_budget_lookback", 504))
    recent = returns.tail(lookback)
    cov = recent.cov() * TRADING_DAYS
    labels = currency_labels(returns.columns)
    weights_equal = pd.Series(1.0 / len(labels), index=returns.columns)
    rc_equal = an.risk_contributions(weights_equal, cov)
    erc_w = an.erc_weights(cov)
    rc_erc = an.risk_contributions(erc_w, cov)
    ewma_vols = {
        ccy: next_ewma_volatility(
            returns[f"{ccy}USD"],
            lam=float(risk_cfg.get("ewma_lambda", 0.94)),
            init=int(risk_cfg.get("ewma_init", 250)),
        )
        for ccy in labels
    }
    risk_budget = pd.DataFrame(
        {
            "trailing_2y_vol": np.sqrt(np.diag(cov)),
            "current_ewma_vol_next": pd.Series(ewma_vols),
            "ew_weight": weights_equal.values,
            "ew_risk_share": rc_equal["risk_share"].values,
            "erc_weight": erc_w.values,
            "erc_risk_share": rc_erc["risk_share"].values,
        },
        index=labels,
    )
    risk_budget.index.name = "currency"
    risk_budget = risk_budget.loc[:, ~risk_budget.columns.duplicated()]
    risk_budget.to_csv(table_dir / "risk_contributions.csv", index=True)

    # ------------------------------------------------------------ VaR suite
    alphas = tuple(sorted(float(a) for a in risk_cfg.get("confidence_levels", [0.95, 0.99])))
    basket_forecasts, basket_var_summary, common_start = _run_var_suite(basket, risk_cfg)
    basket_var_summary.to_csv(table_dir / "var_backtest_basket.csv", index=False)

    panel_summary = pd.DataFrame()
    panel_by_currency = pd.DataFrame()
    if not skip_panel:
        panel_rows = []
        for ccy in labels:
            series = returns[f"{ccy}USD"]
            kwargs = dict(
                window=int(risk_cfg.get("var_window", 500)),
                lam=float(risk_cfg.get("ewma_lambda", 0.94)),
                ewma_init=int(risk_cfg.get("ewma_init", 250)),
                fhs_window=int(risk_cfg.get("fhs_window", 500)),
                garch_init=int(risk_cfg.get("garch_init", 500)),
                garch_refit_every=int(risk_cfg.get("garch_refit_every", 252)),
                alphas=alphas,
            )
            for model in MODEL_NAMES:
                fc = compute_var_forecasts(series, model, **kwargs).loc[common_start:]
                summary = backtest_summary(series.loc[common_start:], fc, model, alphas=alphas)
                summary.insert(0, "currency", ccy)
                panel_rows.append(summary)
        panel_by_currency = pd.concat(panel_rows, ignore_index=True)
        panel_by_currency.to_csv(table_dir / "var_backtest_panel_by_currency.csv", index=False)
        grouped = (
            panel_by_currency.groupby(["model", "confidence"], as_index=False)
            .agg(
                n_currencies=("currency", "nunique"),
                mean_exception_rate=("exception_rate", "mean"),
                min_exception_rate=("exception_rate", "min"),
                max_exception_rate=("exception_rate", "max"),
                kupiec_rejections=("kupiec_p", lambda s: int((s < 0.05).sum())),
                independence_rejections=("independence_p", lambda s: int((s < 0.05).sum())),
                cc_rejections=("cc_p", lambda s: int((s < 0.05).sum())),
                mean_quantile_loss=("quantile_loss", "mean"),
                mean_es_ratio=("es_ratio", "mean"),
                max_worst_window=("worst_250d_exceptions", "max"),
            )
        )
        panel_summary = _order_panel_summary(grouped)
        panel_summary.to_csv(table_dir / "var_backtest_panel_summary.csv", index=False)

    # ---------------------------------------------------------------- figures
    plots.plot_currency_small_multiples(returns, currency_stats, fig_dir / "currency_small_multiples.png")
    plots.plot_correlation_heatmap(corr, fig_dir / "correlation_heatmap.png", stress=stress_stats)
    plots.plot_rolling_risk(
        returns,
        rolling_window,
        {k: (v[0], v[1]) for k, v in stress_periods.items()},
        fig_dir / "rolling_risk.png",
    )
    plots.plot_pca(explained, loadings, fig_dir / "pca.png")
    eval_basket_returns = basket.loc[common_start:]
    eval_forecasts_dict = {m: f.loc[common_start:] for m, f in basket_forecasts.items() if f is not None}
    plots.plot_var_backtest(
        eval_basket_returns,
        eval_forecasts_dict,
        basket_var_summary,
        fig_dir / "var_backtest.png",
        plot_start=str(risk_cfg.get("plot_start", "2015-01-01")),
        alpha=0.99 if 0.99 in alphas else alphas[-1],
    )
    plots.plot_risk_contributions(risk_budget, fig_dir / "risk_contributions.png")

    # ---------------------------------------------------------------- summary
    abs_returns = returns.stack()
    worst = abs_returns.abs().idxmax()
    largest_move = {
        "currency": str(worst[1]),
        "date": worst[0].strftime("%Y-%m-%d"),
        "return": float(returns.loc[worst[0], worst[1]]),
    }
    stress_by_ccy = {
        ccy: {
            "ann_return": float(currency_stats.loc[ccy, "ann_return"]),
            "ann_vol": float(currency_stats.loc[ccy, "ann_vol"]),
            "max_drawdown": float(currency_stats.loc[ccy, "max_drawdown"]),
            "es_99": float(currency_stats.loc[ccy, "es_99"]),
        }
        for ccy in labels
    }
    summary: dict[str, Any] = {
        "project": "fx-risk-lab",
        "version": __version__,
        "data": {
            "source": "European Central Bank euro foreign exchange reference rates",
            "quotes_file": str(data_cfg.get("quotes_path", "data/ecb_g10_quotes.csv")),
            "start": returns.index[0].strftime("%Y-%m-%d"),
            "end": returns.index[-1].strftime("%Y-%m-%d"),
            "n_price_observations": int(len(panel)),
            "n_return_observations": int(len(returns)),
            "n_currencies": int(returns.shape[1]),
            "currencies": labels,
            "quality_checks": dict(zip(quality["check"], quality["value"])),
            "largest_absolute_daily_move": largest_move,
        },
        "basket": {
            "definition": "Equal-weight average of daily USD spot returns of the nine non-USD G10 currencies",
            "ann_return": float(stats_with_basket.loc["G10_EW", "ann_return"]),
            "ann_vol": float(stats_with_basket.loc["G10_EW", "ann_vol"]),
            "sharpe": float(stats_with_basket.loc["G10_EW", "sharpe"]),
            "max_drawdown": float(stats_with_basket.loc["G10_EW", "max_drawdown"]),
            "var_99_historical": float(stats_with_basket.loc["G10_EW", "var_99"]),
            "es_99_historical": float(stats_with_basket.loc["G10_EW", "es_99"]),
        },
        "currencies": stress_by_ccy,
        "dependence": {
            "full_sample_average_pairwise_corr": float(
                corr.to_numpy()[~np.eye(corr.shape[0], dtype=bool)].mean()
            ),
            "min_pair": {
                "pair": [corr.stack().idxmin()[0], corr.stack().idxmin()[1]],
                "value": float(corr.stack().min()),
            },
            "max_offdiag_pair": {
                "pair": list(
                    corr.where(~np.eye(corr.shape[0], dtype=bool)).stack().idxmax()
                ),
                "value": float(corr.where(~np.eye(corr.shape[0], dtype=bool)).stack().max()),
            },
            "stress_vs_calm": stress_stats,
            "rolling_avg_corr": rolling_corr_summary,
            "pca": {
                "explained_variance": [float(v) for v in explained["explained_variance"]],
                "cumulative_variance": [float(v) for v in explained["cumulative_variance"]],
                "pc1_loadings": {k: float(v) for k, v in loadings["PC1"].items()},
                "pc2_loadings": {k: float(v) for k, v in loadings["PC2"].items()},
            },
        },
        "volatility_clustering": vol_cluster.to_dict(orient="index"),
        "risk_budget": {
            "lookback_days": int(len(recent)),
            "ew_risk_share": {k: float(v) for k, v in risk_budget["ew_risk_share"].items()},
            "erc_weights": {k: float(v) for k, v in risk_budget["erc_weight"].items()},
            "current_ewma_vol_next": {k: float(v) for k, v in risk_budget["current_ewma_vol_next"].items()},
        },
        "var_backtest": {
            "evaluation_start": common_start.strftime("%Y-%m-%d"),
            "evaluation_end": returns.index[-1].strftime("%Y-%m-%d"),
            "n_days": int(basket_var_summary["n_days"].iloc[0]),
            "models": basket_var_summary.to_dict(orient="records"),
            "panel_summary": panel_summary.to_dict(orient="records") if not panel_summary.empty else [],
        },
        "settings": {
            "analytics": analytics_cfg,
            "risk": risk_cfg,
        },
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=_json_default)

    report_text = _build_report(
        summary=summary,
        currency_stats=currency_stats,
        stats_with_basket=stats_with_basket,
        corr=corr,
        stress_table=stress_table,
        vol_cluster=vol_cluster,
        risk_budget=risk_budget,
        basket_var_summary=basket_var_summary,
        panel_summary=panel_summary,
        pca_explained=explained,
        pca_loadings=loadings,
        stress_stats=stress_stats,
    )
    (out_dir / "fx_risk_report.md").write_text(report_text, encoding="utf-8")

    return AnalysisResult(
        output_dir=out_dir,
        summary=summary,
        tables={
            "quality": quality,
            "currency_statistics": stats_with_basket,
            "correlation": corr,
            "stress_episodes": stress_table,
            "pca_explained": explained,
            "pca_loadings": loadings,
            "volatility_clustering": vol_cluster,
            "risk_budget": risk_budget,
            "var_backtest_basket": basket_var_summary,
            "var_backtest_panel_summary": panel_summary,
            "var_backtest_panel_by_currency": panel_by_currency,
        },
        basket_forecasts=basket_forecasts,
    )


# ---------------------------------------------------------------------------
# Markdown helpers
# ---------------------------------------------------------------------------


def _md_table(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(rows)


def _fmt_p(p: float) -> str:
    if pd.isna(p):
        return "n/a"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def _p_text(p: float) -> str:
    """Render a p-value for prose, e.g. 'p = 0.013' or 'p < 0.001'."""
    if pd.isna(p):
        return "p = n/a"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def _currency_table(stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, r in stats.iterrows():
        rows.append(
            {
                "Currency": "G10 EW" if name == "G10_EW" else name,
                "Ann. return": f"{r['ann_return']:+.1%}",
                "Ann. vol": f"{r['ann_vol']:.1%}",
                "Sharpe": f"{r['sharpe']:.2f}",
                "Skew": f"{r['skew']:.2f}",
                "Excess kurtosis": f"{r['excess_kurtosis']:.1f}",
                "Max drawdown": f"{r['max_drawdown']:.1%}",
                "Worst day": f"{r['worst_day']:.1%}",
                "99% VaR": f"{r['var_99']:.2%}",
                "99% ES": f"{r['es_99']:.2%}",
            }
        )
    return pd.DataFrame(rows)


def _var_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in summary.iterrows():
        rows.append(
            {
                "Model": r["model"],
                "Conf.": f"{r['confidence']:.0%}",
                "Exceptions": f"{int(r['exceptions'])}",
                "Expected": f"{r['expected']:.1f}",
                "Rate": f"{r['exception_rate']:.2%}",
                "Kupiec p": _fmt_p(r["kupiec_p"]),
                "Indep. p": _fmt_p(r["independence_p"]),
                "CC p": _fmt_p(r["cc_p"]),
                "Tick loss (bps)": f"{r['quantile_loss'] * 1e4:.1f}",
                "ES ratio": f"{r['es_ratio']:.2f}" if pd.notna(r["es_ratio"]) else "n/a",
                "Worst 250d": f"{int(r['worst_250d_exceptions'])}",
                "Basel": r["basel_zone"] if r["basel_zone"] else "—",
            }
        )
    return pd.DataFrame(rows)


def _panel_table(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in panel.iterrows():
        rows.append(
            {
                "Model": r["model"],
                "Conf.": f"{r['confidence']:.0%}",
                "Mean exception rate": f"{r['mean_exception_rate']:.2%}",
                "Range across G10": f"{r['min_exception_rate']:.2%}–{r['max_exception_rate']:.2%}",
                "Kupiec rejections": f"{int(r['kupiec_rejections'])}/9",
                "Indep. rejections": f"{int(r['independence_rejections'])}/9",
                "CC rejections": f"{int(r['cc_rejections'])}/9",
                "Mean tick loss (bps)": f"{r['mean_quantile_loss'] * 1e4:.1f}",
                "Mean ES ratio": f"{r['mean_es_ratio']:.2f}",
            }
        )
    return pd.DataFrame(rows)


def _stress_table(stress_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in stress_table.iterrows():
        rows.append(
            {
                "Episode": r["episode"],
                "Window": f"{r['start']} to {r['end']}",
                "Days": int(r["days"]),
                "Basket ann. return": f"{r['basket_ann_return']:+.1%}",
                "Basket ann. vol": f"{r['basket_ann_vol']:.1%}",
                "Max drawdown": f"{r['basket_max_drawdown']:.1%}",
                "Avg. correlation": f"{r['avg_pairwise_corr']:.2f}",
                "Share of currency-days negative": f"{r['share_negative']:.0%}",
            }
        )
    return pd.DataFrame(rows)


def _risk_budget_table(risk_budget: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ccy, r in risk_budget.iterrows():
        rows.append(
            {
                "Currency": ccy,
                "2y vol": f"{r['trailing_2y_vol']:.1%}",
                "Next-day EWMA vol": f"{r['current_ewma_vol_next']:.1%}",
                "EW weight": f"{r['ew_weight']:.1%}",
                "EW risk share": f"{r['ew_risk_share']:.1%}",
                "ERC weight = risk share": f"{r['erc_weight']:.1%}",
            }
        )
    return pd.DataFrame(rows)


def _vol_cluster_table(vc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, r in vc.iterrows():
        rows.append(
            {
                "Series": str(name).replace("_", " "),
                "ACF(r, 1)": f"{r['return_acf_1']:+.2f}",
                "ACF(r², 1)": f"{r['sq_return_acf_1']:.2f}",
                "ACF(r², 5)": f"{r['sq_return_acf_5']:.2f}",
                "Ljung–Box Q(10)": f"{r['ljung_box_q_10']:.0f}",
                "p-value": _fmt_p(r["ljung_box_p_10"]),
            }
        )
    return pd.DataFrame(rows)


def _build_report(**ctx: Any) -> str:
    s = ctx["summary"]
    stats = ctx["stats_with_basket"]
    quality = s["data"]["quality_checks"]
    dep = s["dependence"]
    stress = dep["stress_vs_calm"]
    pca_exp = ctx["pca_explained"]
    risk = ctx["risk_budget"]
    var = ctx["basket_var_summary"].set_index(["model", "confidence"])
    panel = ctx["panel_summary"]
    n = s["var_backtest"]["n_days"]
    start = s["var_backtest"]["evaluation_start"]
    end = s["var_backtest"]["evaluation_end"]
    pc1 = pca_exp.loc[0, "explained_variance"]
    pc2 = pca_exp.loc[1, "explained_variance"]
    pc3cum = pca_exp.loc[2, "cumulative_variance"]
    garch99 = var.loc[("GARCH-t", 0.99)]
    garch95 = var.loc[("GARCH-t", 0.95)]
    hist99 = var.loc[("Historical", 0.99)]
    normal99 = var.loc[("Normal", 0.99)]
    ewma99 = var.loc[("EWMA-Normal", 0.99)]
    fhs99 = var.loc[("EWMA-FHS", 0.99)]
    fhs95 = var.loc[("EWMA-FHS", 0.95)]
    n_neg_stress = stress["share_negative_stress"]
    n_neg_other = stress["share_negative_other"]
    # Extract leading text blocks from the generated tables for key figures.
    highest_risk = risk["ew_risk_share"].idxmax()
    lowest_risk = risk["ew_risk_share"].idxmin()
    top_erc = risk["erc_weight"].idxmax()
    low_erc = risk["erc_weight"].idxmin()
    chf = s["currencies"].get("CHF", {})
    largest = s["data"]["largest_absolute_daily_move"]
    vol_cluster = ctx["vol_cluster"]
    vc_non_chf_sig = int((vol_cluster.drop(index="CHF", errors="ignore")["ljung_box_p_10"] < 0.01).sum())
    vc_n = len(vol_cluster)
    stress_ep = ctx["stress_table"]

    lines: list[str] = []
    add = lines.append

    add("# G10 Currency Risk Analytics: Stylised Facts, Dependence and Tail-Risk Model Backtests")
    add("")
    add(
        f"**Data:** ECB euro foreign exchange reference rates, {s['data']['start']} to {s['data']['end']} "
        f"({s['data']['n_return_observations']:,} daily returns; nine non-USD G10 currencies vs USD).  "
    )
    add("**Author:** Giorgos Charalampous  ")
    add("**Reproducibility:** `python -m fxrisk run` regenerates every table, figure and this report from the committed data snapshot.")
    add("")
    add("## Executive summary")
    add("")
    add(
        f"This study analyses 27 years of daily G10 currency data and backtests five one-day value-at-risk (VaR) "
        f"models on an equal-weight G10 basket. The central result is that **currency risk is strongly time-varying and "
        f"fat-tailed, so static risk models fail while volatility-adaptive models come much closer to passing out-of-sample coverage tests**. "
        f"On the basket, GARCH(1,1)-t is the only model that passes the Kupiec unconditional-coverage, Christoffersen independence "
        f"and conditional-coverage tests at the 99% level over the common evaluation window ({start} to {end}, "
        f"{n:,} days): it predicts {int(garch99['exceptions'])} exceptions versus {garch99['expected']:.1f} expected "
        f"({garch99['exception_rate']:.2%}), with a Kupiec p-value of {garch99['kupiec_p']:.2f} and a conditional-coverage "
        f"p-value of {garch99['cc_p']:.2f}. Historical simulation and parametric normal VaR both fail badly at 99% "
        f"({hist99['exception_rate']:.2%} and {normal99['exception_rate']:.2%} exceptions), because they respond too slowly "
        f"to volatility regimes."
    )
    add("")
    add("**Main findings**")
    add("")
    add(
        f"- **Currencies versus USD:** over the full sample, annualised volatility ranges from "
        f"{stats.drop(index='G10_EW')['ann_vol'].min():.1%} ({stats.drop(index='G10_EW')['ann_vol'].idxmin()}) to "
        f"{stats.drop(index='G10_EW')['ann_vol'].max():.1%} ({stats.drop(index='G10_EW')['ann_vol'].idxmax()}); "
        f"excess kurtosis is above 2.8 for every currency. The largest single move is {largest['currency']} "
        f"{largest['return']:+.1%} on {largest['date']} (SNB abandonment of the EUR/CHF floor), a genuine event that must not be winsorised away."
    )
    add(
        f"- **One dollar factor:** the first principal component of the correlation matrix explains {pc1:.1%} of "
        f"variation, and PC1–PC3 explain {pc3cum:.1%}. JPY is the clearest diversifier: its average correlation with "
        f"the other eight currencies is only {ctx['corr'].loc['JPY'].drop('JPY').mean():.2f}, versus {dep['full_sample_average_pairwise_corr']:.2f} for the panel as a whole."
    )
    add(
        f"- **Stress is broad, not necessarily more correlated:** on the worst 10% of equal-weight basket days, "
        f"{n_neg_stress:.0%} of currency-days are negative and the average currency loses {abs(stress['avg_move_stress']):.2%}, "
        f"yet measured pairwise correlation is lower ({stress['avg_corr_stress']:.2f} vs {stress['avg_corr_other']:.2f} on other days). "
        f"Relative moves (notably JPY) widen, so pairwise correlation is an unreliable crisis thermometer; tail losses are the better warning."
    )
    add(
        f"- **Volatility clustering:** Ljung–Box tests on squared returns reject no serial correlation for "
        f"{vc_non_chf_sig} of {vc_n} series at the 1% level (CHF is the exception, p = {_fmt_p(vol_cluster.loc['CHF', 'ljung_box_p_10'])}), "
        f"motivating EWMA and GARCH volatility dynamics."
    )
    add(
        f"- **Equal weight is not equal risk:** using trailing two-year covariance, the equal-weight portfolio's "
        f"risk share ranges from {risk.loc[lowest_risk, 'ew_risk_share']:.1%} ({lowest_risk}) to "
        f"{risk.loc[highest_risk, 'ew_risk_share']:.1%} ({highest_risk}). Equal-risk-contribution (ERC) weights range "
        f"from {risk.loc[low_erc, 'erc_weight']:.1%} ({low_erc}) to {risk.loc[top_erc, 'erc_weight']:.1%} ({top_erc}) "
        f"and give every currency an 11.1% risk budget."
    )
    add(
        f"- **Model choice is not one-dimensional:** GARCH-t wins on 99% coverage, while EWMA-Normal has the lowest "
        f"99% tick loss ({ewma99['quantile_loss'] * 1e4:.1f} bps vs {garch99['quantile_loss'] * 1e4:.1f} bps) because it is sharper; "
        f"it pays for that sharpness with {int(ewma99['exceptions'])} exceptions, well above the {ewma99['expected']:.1f} expected. "
        f"Coverage, independence and sharpness should be assessed together."
    )
    add("")
    add("## 1. Data and research design")
    add("")
    add(
        "The raw input is the ECB daily euro foreign exchange reference rate history, a public, audited and "
        "holiday-consistent fixing. It is published as units of currency per euro. For a USD-based investor, "
        "the price of foreign currency *c* in USD is derived as `(USD per EUR) / (c per EUR)`; EUR/USD is read "
        "directly as USD per EUR. Daily simple returns are therefore the USD spot return from holding each "
        "foreign currency. There are nine assets (EUR, JPY, GBP, CHF, AUD, NZD, CAD, NOK, SEK); USD is the "
        "base and funding currency. The equal-weight G10 basket (G10 EW) is the average of the nine returns."
    )
    add("")
    add(
        "The scope is **spot FX risk in USD terms**. Interest-rate carry, forward points, bid–ask spreads "
        "and hedging costs are not modelled because this project is a risk-measurement study, not a trading "
        "backtest. That distinction matters when reading the performance statistics: a currency with a positive "
        "spot return versus USD is not the same as a positive excess return on a forward position."
    )
    add("")
    q_rows = pd.DataFrame(
        [
            ("Price observations (business days)", f"{s['data']['n_price_observations']:,}"),
            ("Return observations", f"{s['data']['n_return_observations']:,}"),
            ("First / last return", f"{s['data']['start']} / {s['data']['end']}"),
            ("Currencies vs USD", quality["Currencies (vs USD)"]),
            ("Missing raw quotes", quality["Missing raw quotes"]),
            ("Missing daily returns", quality["Missing daily returns"]),
            ("Duplicate dates", quality["Duplicate dates"]),
            ("Non-positive quotes", quality["Non-positive quotes"]),
            ("Zero daily returns", quality["Zero daily returns"]),
            ("Longest constant-price run", f"{quality['Longest constant-price run (days)']} day(s)"),
            ("Largest absolute daily move", f"{quality['Largest absolute daily move']} ({largest['currency']}, {largest['date']})"),
        ],
        columns=["Data-quality check", "Result"],
    )
    add(_md_table(q_rows))
    add("")
    add(
        "The G10 extract contains no missing observations, no duplicate dates and no non-positive quotes. "
        f"The longest run of unchanged reference rates is {quality['Longest constant-price run (days)']} day(s), "
        "so no multi-day stale-price adjustment is required. "
        "The 2015 CHF spike is retained: it is one of the most important tail observations in modern FX."
    )
    add("")
    add("## 2. Currency-level performance and risk")
    add("")
    add(_md_table(_currency_table(ctx["currency_stats"])))
    add("")
    add(
        "*Full-sample annualised simple return and volatility (252 trading days), skewness, excess kurtosis, maximum "
        "drawdown of a long spot position, worst daily return, and historical 99% VaR/ES expressed as positive losses. "
        "Past spot moves are not indicative of future returns.*"
    )
    add("")
    add("![Growth of 1 USD in each G10 currency](figures/currency_small_multiples.png)")
    add("")
    add(
        "The small multiples show why a single full-sample volatility number is inadequate. Volatility is visibly "
        "regime-dependent: the 2008 crisis, the 2011–12 euro crisis, the 2015 franc shock and the 2020 COVID "
        "shock all produce abrupt changes in both level and dispersion. The equal-weight basket has an annualised "
        f"volatility of {stats.loc['G10_EW', 'ann_vol']:.1%}, a maximum drawdown of {stats.loc['G10_EW', 'max_drawdown']:.1%} "
        f"and historical 99% ES of {stats.loc['G10_EW', 'es_99']:.2%} per day."
    )
    add("")
    add("## 3. Dependence structure and the dollar factor")
    add("")
    add("![Correlation matrix](figures/correlation_heatmap.png)")
    add("")
    add(
        f"The correlation matrix has a clear geographic and commodity structure: EUR–SEK ({ctx['corr'].loc['EUR', 'SEK']:.2f}), "
        f"EUR–NOK ({ctx['corr'].loc['EUR', 'NOK']:.2f}), AUD–NZD ({ctx['corr'].loc['AUD', 'NZD']:.2f}) and "
        f"EUR–CHF ({ctx['corr'].loc['EUR', 'CHF']:.2f}) are the tightest pairs, while JPY has the weakest average "
        f"correlation ({ctx['corr'].loc['JPY'].drop('JPY').mean():.2f}). The first principal component is a broad "
        f"dollar factor: all nine currencies load positively on it and it explains {pc1:.1%} of total variance. "
        f"PC2 ({pc2:.1%}) separates JPY and CHF (positive loadings) from AUD, NZD and CAD (negative loadings), "
        f"consistent with a risk-off / commodity bloc split."
    )
    add("")
    add("![Principal components](figures/pca.png)")
    add("")
    add(
        "**A stress-period caution.** A common caricature is that correlations rise in every crisis. For a "
        "long-only G10 basket measured against USD, that is not what the data show. Across the worst 10% of "
        f"basket days, {n_neg_stress:.0%} of currency-days are negative (versus {n_neg_other:.0%} on other days) "
        f"and the average currency moves {stress['avg_move_stress']:.2%}, so losses are broad-based. Yet the pooled "
        f"pairwise correlation across those days is only {stress['avg_corr_stress']:.2f}, below the "
        f"{stress['avg_corr_other']:.2f} on other days: the dispersion of losses across currencies is large, and "
        "JPY falls far less than the commodity currencies (and rises on roughly 30% of those worst days). Calendar stress episodes make "
        "the same point: average correlation was not uniformly higher in 2008–09, while volatility was much higher. "
        "Risk managers should therefore monitor volatility and tail breadth, not just a single correlation average."
    )
    add("")
    add("### Stress-episode anatomy")
    add("")
    add(_md_table(_stress_table(stress_ep)))
    add("")
    add(
        "![Rolling volatility and correlation](figures/rolling_risk.png)"
    )
    add("")
    add(
        f"Rolling {dep['rolling_avg_corr']['window']}-day correlation spends most of its time between "
        f"{dep['rolling_avg_corr']['quantiles']['0.25']:.2f} and {dep['rolling_avg_corr']['quantiles']['0.75']:.2f} "
        f"(5th–95th percentile range {dep['rolling_avg_corr']['quantiles']['0.05']:.2f}–{dep['rolling_avg_corr']['quantiles']['0.95']:.2f}), "
        "far from a stable constant. The upper panel shows the volatility clustering that the VaR models below try to capture."
    )
    add("")
    add("## 4. Volatility clustering")
    add("")
    add(_md_table(_vol_cluster_table(vol_cluster)))
    add("")
    add(
        f"Daily returns themselves are close to serially uncorrelated (first-order ACF between "
        f"{vol_cluster['return_acf_1'].min():+.2f} and {vol_cluster['return_acf_1'].max():+.2f}), but squared returns "
        f"are strongly persistent: the first-order ACF of squared returns is {vol_cluster['sq_return_acf_1'].min():.2f}–"
        f"{vol_cluster['sq_return_acf_1'].max():.2f} across currencies, and the Ljung–Box Q(10) statistic rejects "
        f"independence at the 1% level for {vc_non_chf_sig} of {vc_n} series. This is the empirical case for "
        "conditional-heteroskedasticity models rather than constant-variance risk measures."
    )
    add("")
    add("## 5. Tail-risk model backtests")
    add("")
    add(
        "The forecasting exercise compares five one-day VaR/ES models on the equal-weight G10 basket. Every "
        "forecast for day *t* uses data available through day *t−1*. Models are estimated on rolling or expanding "
        "windows with no look-ahead; GARCH-t parameters are re-estimated every 252 trading days on an expanding window "
        "and filtered daily between refits. All models are evaluated on the **same dates** where all five have a forecast."
    )
    add("")
    model_rows = pd.DataFrame(
        [
            ("Historical", "Empirical 1% / 5% quantile and tail mean of the trailing 500 daily returns", "500-day rolling window"),
            ("Normal", "Rolling mean and standard deviation with Gaussian quantile / ES formula", "500-day rolling window"),
            ("EWMA-Normal", "RiskMetrics EWMA variance (λ = 0.94), zero mean, Gaussian quantile / ES", "250-day seed, daily recursion"),
            ("EWMA-FHS", "Filtered historical simulation: EWMA-standardised residuals, empirical tail of trailing 500 residuals", "250-day seed; 500-day residual window"),
            ("GARCH-t", "GARCH(1,1) with constant mean and standardised Student-t innovations; analytic VaR and ES", "500-day initial window; 252-day refit"),
        ],
        columns=["Model", "Forecast construction", "Estimation / window"],
    )
    add(_md_table(model_rows))
    add("")
    add(
        f"**Basket results (common window {start} to {end}; {n:,} days).** Kupiec tests unconditional coverage "
        "(*H₀*: exception rate equals 1−confidence). Christoffersen independence tests whether exceptions cluster; "
        "the conditional-coverage (CC) test combines both. Tick loss is the mean pinball loss for the predicted "
        "lower-tail quantile (lower is better). ES ratio is average realised loss on exception days divided by "
        "average forecast ES (>1 means ES is understated). Basel zone uses the worst 250-day window at 99%; "
        "it is descriptive here, not a regulatory verdict."
    )
    add("")
    add(_md_table(_var_table(ctx["basket_var_summary"])))
    add("")
    add("![VaR backtests](figures/var_backtest.png)")
    add("")
    add("**Reading the results**")
    add("")
    add(
        f"1. **Coverage at 99%.** GARCH-t is essentially exact: {int(garch99['exceptions'])} exceptions vs "
        f"{garch99['expected']:.1f} expected ({garch99['exception_rate']:.2%}), Kupiec p = {_fmt_p(garch99['kupiec_p'])}, "
        f"independence p = {_fmt_p(garch99['independence_p'])}, CC p = {_fmt_p(garch99['cc_p'])}. EWMA-FHS is close "
        f"({fhs99['exception_rate']:.2%}, {int(fhs99['exceptions'])} exceptions) and does not reject independence "
        f"({_p_text(fhs99['independence_p'])}), but its unconditional coverage is borderline ({_p_text(fhs99['kupiec_p'])}). "
        f"Historical simulation ({hist99['exception_rate']:.2%}) and Normal ({normal99['exception_rate']:.2%}) both "
        f"reject correct coverage ({_p_text(hist99['kupiec_p'])} and {_p_text(normal99['kupiec_p'])}) and cluster "
        f"exceptions heavily (independence {_p_text(hist99['independence_p'])} and {_p_text(normal99['independence_p'])}). "
        f"EWMA-Normal is also too thin at 99% ({ewma99['exception_rate']:.2%}, Kupiec {_p_text(ewma99['kupiec_p'])}), "
        "despite much better timing than Historical or Normal."
    )
    add(
        f"2. **At 95%.** Every model is close to the 5% target (rates {ctx['basket_var_summary'].query('confidence == 0.95')['exception_rate'].min():.2%}–"
        f"{ctx['basket_var_summary'].query('confidence == 0.95')['exception_rate'].max():.2%}), so the differences are "
        "concentrated in the tail. However, Historical, Normal, EWMA-Normal and GARCH-t all reject independence at 95% "
        f"at the 5% level, while EWMA-FHS does not (p = {fhs95['independence_p']:.3f}). This is a useful reminder that a model can have "
        "the right average number of exceptions yet still mis-time them."
    )
    add(
        f"3. **Sharpness vs coverage.** EWMA-Normal has the lowest 99% tick loss "
        f"({ewma99['quantile_loss'] * 1e4:.1f} bps) because its VaR forecasts are lower and it is penalised less for "
        f"occasional under-prediction by the asymmetric tick score; GARCH-t is slightly more conservative on average "
        f"({garch99['avg_var']:.2%} vs {ewma99['avg_var']:.2%} average 99% VaR) and has tick loss "
        f"{garch99['quantile_loss'] * 1e4:.1f} bps. If the objective is reliable tail coverage and exception timing, "
        "GARCH-t is the preferred model; if the objective is a sharp quantile forecast without a hard coverage constraint, "
        "the ranking is less clear. Reporting both avoids reducing model selection to a single number."
    )
    add(
        f"4. **Exception severity.** Average realised loss on GARCH-t 99% exception days is "
        f"{garch99['es_ratio']:.2f}× the forecast ES, i.e. close to unbiased on average; EWMA-Normal's ratio is "
        f"{ewma99['es_ratio']:.2f} and Normal's is {normal99['es_ratio']:.2f}, consistent with thin-tail models "
        "understating the size of losses when they do occur."
    )
    add("")
    if not panel.empty:
        add("### Currency-panel robustness")
        add("")
        add(
            "The same five models are backtested separately on each of the nine currencies. The table reports, "
            "for each model and confidence level, the average exception rate across currencies, the range across "
            "currencies, how many of the nine currencies reject each specification at the 5% level, and average scores."
        )
        add("")
        add(_md_table(_panel_table(panel)))
        add("")
        garch99_panel = panel.query("model == 'GARCH-t' and confidence == 0.99").iloc[0]
        hist99_panel = panel.query("model == 'Historical' and confidence == 0.99").iloc[0]
        normal99_panel = panel.query("model == 'Normal' and confidence == 0.99").iloc[0]
        fhs99_panel = panel.query("model == 'EWMA-FHS' and confidence == 0.99").iloc[0]
        add(
            f"Panel evidence adds an important qualification to the basket result. At 99%, GARCH-t has the lowest "
            f"mean exception rate ({garch99_panel['mean_exception_rate']:.2%}) but still rejects Kupiec for "
            f"{int(garch99_panel['kupiec_rejections'])}/9 currencies and conditional coverage for "
            f"{int(garch99_panel['cc_rejections'])}/9. EWMA-FHS is the most stable across the currency panel, with only "
            f"{int(fhs99_panel['cc_rejections'])}/9 conditional-coverage rejections (Kupiec {int(fhs99_panel['kupiec_rejections'])}/9), "
            f"while Historical ({int(hist99_panel['cc_rejections'])}/9) and Normal ({int(normal99_panel['cc_rejections'])}/9) "
            "remain the weakest. No model is perfect for every currency; the practical recommendation is a volatility-adaptive "
            "model with explicit tail diagnostics, not a claim that one specification is universally correct."
        )
        add("")
    add("## 6. From measurement to risk budgeting")
    add("")
    add(_md_table(_risk_budget_table(risk)))
    add("")
    add("![Risk contributions](figures/risk_contributions.png)")
    add("")
    add(
        f"With trailing two-year covariance, an equal 11.1% capital weight gives {highest_risk} "
        f"{risk.loc[highest_risk, 'ew_risk_share']:.1%} of portfolio volatility and {lowest_risk} only "
        f"{risk.loc[lowest_risk, 'ew_risk_share']:.1%}. That is a {risk['ew_risk_share'].max() / risk['ew_risk_share'].min():.1f}× "
        f"spread in risk per unit of capital. Equal-risk-contribution weights equalise the Euler risk shares at 11.1% each, "
        f"cutting {highest_risk} from {risk.loc[highest_risk, 'ew_weight']:.1%} to {risk.loc[highest_risk, 'erc_weight']:.1%} "
        f"and raising {top_erc} to {risk.loc[top_erc, 'erc_weight']:.1%}. {top_erc} receives the largest ERC weight because "
        f"its trailing two-year volatility is the lowest ({risk.loc[top_erc, 'trailing_2y_vol']:.1%}), while {low_erc} "
        f"receives the smallest ({risk.loc[low_erc, 'erc_weight']:.1%}) with the highest volatility "
        f"({risk.loc[low_erc, 'trailing_2y_vol']:.1%}). This is a static risk-budgeting illustration, not an optimised "
        "alpha strategy."
    )
    add("")
    add("## 7. Limitations and next steps")
    add("")
    add(
        "- **Spot-only scope.** Carry and forward points are excluded. The next extension is to add a point-in-time "
        "short-rate panel and test whether carry explains part of the tail and whether a carry-aware risk model "
        "improves coverage."
    )
    add(
        "- **Daily reference fixings.** ECB rates are 14:15 CET fixings, not executable bid/ask quotes. VaR is "
        "a one-day close-to-close measure. Intraday risk, bid–ask execution costs and liquidity gaps are outside scope."
    )
    add(
        "- **Single model family for conditional volatility.** GARCH(1,1)-t is a deliberately simple benchmark. "
        "GJR-GARCH, realised-volatility or regime-switching models, and a formal ES backtest (e.g. Acerbi–Szekely) "
        "would add depth."
    )
    add(
        "- **Multiple testing and model selection.** Five models and two confidence levels are compared descriptively; "
        "no formal model-confidence-set correction is applied. The panel results should be read as robustness evidence, "
        "not independent confirmations."
    )
    add(
        "- **Structural breaks.** The sample includes the euro launch, the 2015 CHF de-peg and the 2020 dash for dollars. "
        "A rolling-window analysis could quantify parameter instability more explicitly."
    )
    add("")
    add("## 8. Reproducibility and repository map")
    add("")
    add("```bash")
    add("python -m venv .venv")
    add("# Windows: .venv\\Scripts\\activate    |    macOS/Linux: source .venv/bin/activate")
    add("pip install -r requirements.txt")
    add("pip install -e .                     # installs the fxrisk package and CLI")
    add("python -m fxrisk run                 # regenerates reports/, figures and tables")
    add("pytest                               # unit and regression tests")
    add("```")
    add("")
    add(
        "- `data/ecb_g10_quotes.csv` — committed ECB extract (currency units per EUR), downloaded via "
        "`python -m fxrisk refresh-data`.  \n"
        "- `src/fxrisk/data.py` — validation, USD cross-rate construction and return panel.  \n"
        "- `src/fxrisk/analytics.py` — performance, drawdowns, correlations, PCA, Ljung–Box and risk contributions.  \n"
        "- `src/fxrisk/risk.py` — EWMA, GARCH-t, Historical/Normal/FHS VaR/ES, coverage tests and scoring.  \n"
        "- `src/fxrisk/report.py` — reproducible pipeline and report generation.  \n"
        "- `reports/tables/` — all result tables as CSV; `reports/summary.json` — machine-readable headline results.  \n"
        "- `reports/figures/` — the six figures embedded above."
    )
    add("")
    add("*This report is for research and portfolio illustration only. It is not investment advice.*")
    add("")

    return "\n".join(lines)

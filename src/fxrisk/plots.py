"""Publication-quality figures for the FX Risk Lab report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .data import TRADING_DAYS, currency_labels
from .risk import MODEL_NAMES

NAVY = "#0B2545"
TEAL = "#1B7F79"
GOLD = "#C99700"
CORAL = "#D1495B"
SLATE = "#5C677D"
LIGHT = "#DCE5EE"
GRID = "#E5EAF0"
PAPER = "#FFFFFF"

CURRENCY_COLORS = {
    "EUR": "#0B2545",
    "JPY": "#D1495B",
    "GBP": "#1B7F79",
    "CHF": "#C99700",
    "AUD": "#3A6EA5",
    "NZD": "#7B4F9D",
    "CAD": "#B85C38",
    "NOK": "#2A9D8F",
    "SEK": "#E76F51",
}
MODEL_COLORS = {
    "Historical": "#5C677D",
    "Normal": "#D1495B",
    "EWMA-Normal": "#C99700",
    "EWMA-FHS": "#3A6EA5",
    "GARCH-t": "#1B7F79",
}
CURRENCY_NAMES = {
    "EUR": "Euro",
    "JPY": "Japanese yen",
    "GBP": "British pound",
    "CHF": "Swiss franc",
    "AUD": "Australian dollar",
    "NZD": "New Zealand dollar",
    "CAD": "Canadian dollar",
    "NOK": "Norwegian krone",
    "SEK": "Swedish krona",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": NAVY,
            "axes.labelsize": 9.5,
            "axes.labelcolor": SLATE,
            "axes.edgecolor": "#B8C2CC",
            "axes.linewidth": 0.8,
            "axes.facecolor": PAPER,
            "figure.facecolor": PAPER,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "savefig.facecolor": PAPER,
        }
    )


def _style_axes(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _figure_title(fig, title: str, subtitle: str | None = None, y: float = 0.985) -> None:
    """Left-aligned title and subtitle with a fixed point gap (no overlap on any figure height)."""
    fig.suptitle(title, x=0.012, y=y, ha="left", va="top", fontsize=15.5, fontweight="bold", color=NAVY)
    if subtitle:
        gap = 27.0 / (fig.get_figheight() * 72.0)
        fig.text(0.012, y - gap, subtitle, ha="left", va="top", fontsize=9.5, color=SLATE, linespacing=1.35)


def _save(fig, path: str | Path, dpi: int = 180) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Currency small multiples
# ---------------------------------------------------------------------------


def plot_currency_small_multiples(returns: pd.DataFrame, summary: pd.DataFrame, path: str | Path) -> None:
    _apply_style()
    cols = list(returns.columns)
    labels = currency_labels(cols)
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 9.2), sharex=True)
    wealth = (1.0 + returns).cumprod()
    for ax, col, label in zip(axes.flat, cols, labels):
        color = CURRENCY_COLORS[label]
        series = wealth[col]
        ax.plot(series.index, series.values, color=color, linewidth=1.45)
        ax.fill_between(series.index, 1.0, series.values, color=color, alpha=0.09, linewidth=0)
        ax.axhline(1.0, color="#9AA6B2", linewidth=0.7, linestyle="--")
        row = summary.loc[label]
        ax.set_title(f"{label}  ·  {CURRENCY_NAMES[label]}", loc="left", pad=6, fontsize=10.5)
        ax.text(
            0.015,
            0.965,
            f"Ann. return {row['ann_return']:+.1%}   |   Ann. vol {row['ann_vol']:.1%}\n"
            f"Max drawdown {row['max_drawdown']:.0%}   |   Sharpe {row['sharpe']:.2f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.8,
            color=SLATE,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="none", alpha=0.82),
        )
        ax.set_ylabel("Growth of $1")
        _style_axes(ax)
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.YearLocator(7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _figure_title(
        fig,
        "A dollar invested in each G10 currency has had a bumpy ride",
        "USD value of 1 USD invested in each foreign currency, 1999–2026. ECB daily reference rates; simple spot returns, no interest carry.",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935], h_pad=1.6, w_pad=1.4)
    _save(fig, path)


# ---------------------------------------------------------------------------
# 2. Correlation heatmap
# ---------------------------------------------------------------------------


def plot_correlation_heatmap(corr: pd.DataFrame, path: str | Path, stress: dict | None = None) -> None:
    _apply_style()
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("fx_corr", ["#F4F8FB", "#B9D5E8", "#4C8CB5", "#1B4F72", "#0B2545"])
    labels = list(corr.columns)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    matrix = corr.to_numpy()
    im = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0)
    for i in range(n):
        for j in range(n):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if value > 0.62 else NAVY,
                fontweight="bold" if i == j else "normal",
            )
    ax.set_xticks(range(n), labels=labels)
    ax.set_yticks(range(n), labels=labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.outline.set_visible(False)
    cbar.set_label("Daily return correlation", color=SLATE)
    cbar.ax.tick_params(labelsize=8, colors=SLATE)
    subtitle = (
        "Full-sample pairwise correlation of daily USD spot returns, 1999–2026. "
        "EUR, NOK and SEK form a European cluster; JPY is the outlier."
    )
    if stress:
        subtitle += (
            f"\nWorst 10% basket days: average pairwise correlation falls to {stress['avg_corr_stress']:.2f} "
            f"(other days {stress['avg_corr_other']:.2f}), even though losses are broad-based."
        )
    _figure_title(fig, "G10 currencies share a dollar factor, but not equally", subtitle)
    fig.tight_layout(rect=[0, 0, 1, 0.875])
    _save(fig, path)


# ---------------------------------------------------------------------------
# 3. Rolling volatility and correlation
# ---------------------------------------------------------------------------


def plot_rolling_risk(
    returns: pd.DataFrame,
    rolling_window: int,
    stress_periods: dict[str, tuple[str, str]],
    path: str | Path,
) -> None:
    _apply_style()
    rolling_vol = returns.rolling(rolling_window).std() * np.sqrt(TRADING_DAYS)
    basket_vol = returns.mean(axis=1).rolling(rolling_window).std() * np.sqrt(TRADING_DAYS)

    values = returns.to_numpy(dtype=float)
    corr = np.full(len(values), np.nan)
    for end in range(rolling_window, len(values) + 1):
        c = np.corrcoef(values[end - rolling_window : end], rowvar=False)
        corr[end - 1] = c[~np.eye(c.shape[0], dtype=bool)].mean()
    rolling_corr = pd.Series(corr, index=returns.index)
    full_avg_corr = returns.corr().to_numpy()[~np.eye(returns.shape[1], dtype=bool)].mean()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 7.2), sharex=True)
    series = [("G10_EW_basket", basket_vol, NAVY, 2.2, "G10 equal-weight basket")]
    for ccy in ("EUR", "JPY", "AUD"):
        series.append((ccy, rolling_vol[f"{ccy}USD"], CURRENCY_COLORS[ccy], 1.05, ccy))
    ax1.plot(basket_vol.index, basket_vol.values, color=NAVY, linewidth=2.2, label=series[0][4])
    for ccy, vol_series, color, lw, label in series[1:]:
        ax1.plot(vol_series.index, vol_series.values, color=color, linewidth=lw, alpha=0.9, label=label)

    ax2.plot(rolling_corr.index, rolling_corr.values, color=TEAL, linewidth=1.5)
    ax2.axhline(full_avg_corr, color=SLATE, linewidth=1.0, linestyle="--", label=f"Full-sample average {full_avg_corr:.2f}")
    ax2.fill_between(rolling_corr.index, full_avg_corr, rolling_corr.values, where=(rolling_corr.values >= full_avg_corr), color=TEAL, alpha=0.10, linewidth=0)
    ax2.fill_between(rolling_corr.index, full_avg_corr, rolling_corr.values, where=(rolling_corr.values < full_avg_corr), color=CORAL, alpha=0.10, linewidth=0)

    for name, (start, end) in stress_periods.items():
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        for ax in (ax1, ax2):
            ax.axvspan(start_ts, end_ts, color=CORAL, alpha=0.07, linewidth=0)

    ax1.set_ylabel("Annualised volatility")
    ax1.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax1.set_ylim(bottom=0)
    handles, legend_labels = ax1.get_legend_handles_labels()
    handles.append(Patch(facecolor=CORAL, alpha=0.22, edgecolor="none"))
    legend_labels.append("Stress episodes")
    ax1.legend(handles, legend_labels, ncol=6, loc="upper left", bbox_to_anchor=(0.0, 1.02), handlelength=1.8, columnspacing=1.3)
    ax1.set_title("Volatility clusters and spikes in crises", loc="left", pad=12)

    ax2.set_ylabel("Avg. pairwise correlation")
    ax2.set_ylim(0.15, 0.85)
    ax2.legend(loc="upper left", ncol=2, handlelength=1.8)
    ax2.set_title("Average correlation drifts, but is a noisy stress gauge", loc="left", pad=10)
    for ax in (ax1, ax2):
        _style_axes(ax)
    ax2.xaxis.set_major_locator(mdates.YearLocator(3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.set_xlim(returns.index[rolling_window], returns.index[-1])

    _figure_title(
        fig,
        "Risk is time-varying: volatility spikes, correlation wanders",
        f"{rolling_window}-day rolling annualised volatility and mean pairwise correlation. Shaded bands: GFC, euro debt crisis, COVID-19 and the 2022 inflation shock.",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.925], h_pad=2.2)
    _save(fig, path)


# ---------------------------------------------------------------------------
# 4. PCA
# ---------------------------------------------------------------------------


def plot_pca(explained: pd.DataFrame, loadings: pd.DataFrame, path: str | Path) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.3), gridspec_kw={"width_ratios": [1.0, 1.2]})
    comps = explained["component"].to_numpy()
    ev = explained["explained_variance"].to_numpy()
    cum = explained["cumulative_variance"].to_numpy()

    bars = ax1.bar(comps, ev, color=[NAVY if i == 0 else "#9DB7CE" for i in range(len(comps))], width=0.68)
    ax1.set_xticks(comps, [f"PC{i}" for i in comps])
    ax1.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax1.set_ylabel("Share of total variance")
    ax1.set_ylim(0, 1.05)
    ax1.set_title("Scree plot: one factor dominates", loc="left")
    ax1b = ax1.twinx()
    ax1b.plot(comps, cum, color=GOLD, marker="o", markersize=4.5, linewidth=1.8, label="Cumulative")
    ax1b.set_ylim(0, 1.05)
    ax1b.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax1b.set_ylabel("Cumulative variance", color=GOLD)
    ax1b.tick_params(axis="y", colors=GOLD)
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["right"].set_color(GOLD)
    ax1b.spines["left"].set_visible(False)
    ax1b.grid(False)
    for i, (v, c) in enumerate(zip(ev, cum)):
        if i in (1, 2, 5, 8):
            ax1b.annotate(f"{c:.0%}", (comps[i], cum[i]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.8, color=GOLD)
    _style_axes(ax1)

    labels = list(loadings.index)
    y = np.arange(len(labels))
    h = 0.36
    ax2.barh(y - h / 2, loadings["PC1"], height=h, color=NAVY, label=f"PC1 ({ev[0]:.1%})")
    ax2.barh(y + h / 2, loadings["PC2"], height=h, color=GOLD, label=f"PC2 ({ev[1]:.1%})")
    ax2.axvline(0, color="#9AA6B2", linewidth=0.8)
    ax2.set_yticks(y, labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("Loading (correlation-matrix eigenvector)")
    ax2.set_title("PC1 is a broad dollar factor; PC2 splits JPY and commodity FX", loc="left")
    ax2.legend(loc="lower right", ncol=1)
    ax2.set_xlim(-0.5, 0.8)
    _style_axes(ax2, grid_axis="x")

    _figure_title(
        fig,
        "One common dollar factor explains most G10 co-movement",
        f"Principal components of the 9×9 daily return correlation matrix. PC1 explains {ev[0]:.1%}; PC1–PC3 explain {cum[2]:.1%}.",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.885], w_pad=2.2)
    _save(fig, path)


# ---------------------------------------------------------------------------
# 5. VaR backtest
# ---------------------------------------------------------------------------


def plot_var_backtest(
    returns: pd.Series,
    forecasts: dict[str, pd.DataFrame],
    summary: pd.DataFrame,
    path: str | Path,
    highlight_model: str = "GARCH-t",
    alpha: float = 0.99,
    plot_start: str = "2015-01-01",
) -> None:
    _apply_style()
    tag = str(int(round(alpha * 100)))
    fig = plt.figure(figsize=(13.2, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.42, wspace=0.24)
    ax_top = fig.add_subplot(gs[0, :])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    fc = forecasts[highlight_model]
    window_returns = returns.loc[plot_start:]
    window_fc = fc.loc[plot_start:]
    var = window_fc[f"var_{tag}"]
    hits = window_returns < -var
    ax_top.plot(window_returns.index, window_returns.values, color="#9AA6B2", linewidth=0.55, alpha=0.75, label="Daily return")
    ax_top.plot(var.index, -var.values, color=TEAL, linewidth=1.15, label=f"{highlight_model} {tag}% VaR threshold")
    ax_top.scatter(
        window_returns.index[hits],
        window_returns[hits],
        color=CORAL,
        s=16,
        zorder=5,
        edgecolor="white",
        linewidth=0.4,
        label=f"Exceptions ({int(hits.sum())} in {int(hits.notna().sum())} days)",
    )
    ax_top.axhline(0, color="#6B7785", linewidth=0.6)
    ax_top.set_ylabel("Daily USD return")
    ax_top.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    start_year = pd.Timestamp(plot_start).year if plot_start else returns.index[0].year
    ax_top.set_title(f"{highlight_model} {tag}% VaR and exceptions, {start_year}–{returns.index[-1].year}", loc="left")
    ax_top.legend(loc="lower left", ncol=3, handlelength=1.8)
    ax_top.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _style_axes(ax_top)

    sub99 = summary[summary["confidence"] == 0.99].set_index("model").loc[list(MODEL_NAMES)]
    y = np.arange(len(MODEL_NAMES))
    ax_bl.barh(y, sub99["exception_rate"], height=0.62, color=[MODEL_COLORS[m] for m in MODEL_NAMES])
    ax_bl.axvline(0.01, color=CORAL, linestyle="--", linewidth=1.1, label="1% target")
    ax_bl.set_yticks(y, MODEL_NAMES)
    ax_bl.invert_yaxis()
    x_max = max(0.021, float(sub99["exception_rate"].max()) * 1.36)
    ax_bl.set_xlim(0, x_max)
    ax_bl.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax_bl.set_title("99% VaR exception rates vs 1% target", loc="left")
    for i, model in enumerate(MODEL_NAMES):
        row = sub99.loc[model]
        ax_bl.text(
            row["exception_rate"] + x_max * 0.015,
            i,
            f"{row['exception_rate']:.2%}  ({int(row['exceptions'])})",
            va="center",
            fontsize=8,
            color=NAVY,
        )
    ax_bl.legend(loc="lower right")
    _style_axes(ax_bl, grid_axis="x")

    q99 = sub99["quantile_loss"].to_numpy() * 1e4
    colors = [MODEL_COLORS[m] for m in MODEL_NAMES]
    bars = ax_br.bar(range(len(MODEL_NAMES)), q99, color=colors, width=0.66)
    ax_br.set_xticks(range(len(MODEL_NAMES)), list(MODEL_NAMES), fontsize=8.3)
    ax_br.set_ylabel("Mean quantile loss (bps, lower is better)")
    ax_br.set_title(f"{tag}% quantile (tick) loss", loc="left")
    for bar, value in zip(bars, q99):
        ax_br.text(bar.get_x() + bar.get_width() / 2, value + max(q99) * 0.02, f"{value:.0f}", ha="center", va="bottom", fontsize=8, color=NAVY)
    ax_br.set_ylim(0, max(q99) * 1.2)
    _style_axes(ax_br)

    _figure_title(
        fig,
        "Coverage and sharpness tell different risk-model stories",
        f"Equal-weight G10 basket, common evaluation window {returns.index[0]:%b %Y}–{returns.index[-1]:%b %Y}. "
        "Exceptions are days with return below the forecast VaR threshold.",
    )
    fig.subplots_adjust(top=0.88, bottom=0.075, left=0.075, right=0.985, hspace=0.48)
    _save(fig, path)


# ---------------------------------------------------------------------------
# 6. Risk contributions
# ---------------------------------------------------------------------------


def plot_risk_contributions(rc_table: pd.DataFrame, path: str | Path) -> None:
    _apply_style()
    labels = list(rc_table.index)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    colors = [CURRENCY_COLORS[c] for c in labels]

    y = np.arange(len(labels))
    eq_share = rc_table["ew_risk_share"].to_numpy()
    ax1.barh(y, eq_share, color=colors, height=0.68)
    ax1.axvline(1.0 / len(labels), color=NAVY, linestyle="--", linewidth=1.1, label="Equal weight (11.1%)")
    for i, value in enumerate(eq_share):
        ax1.text(value + 0.004, i, f"{value:.1%}", va="center", fontsize=8.2, color=NAVY)
    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.19)
    ax1.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax1.set_xlabel("Share of portfolio volatility")
    ax1.set_title("Equal weight is not equal risk", loc="left")
    ax1.legend(loc="upper right")
    _style_axes(ax1, grid_axis="x")

    erc_w = rc_table["erc_weight"].to_numpy()
    ax2.barh(y, erc_w, color=colors, height=0.68)
    ax2.axvline(1.0 / len(labels), color=NAVY, linestyle="--", linewidth=1.1, label="Equal-weight allocation (11.1%)")
    ax2.plot(erc_w, y, "o", color=NAVY, markersize=6, markerfacecolor="white", markeredgewidth=1.4, label="ERC capital weight")
    for i, value in enumerate(erc_w):
        ax2.text(value + 0.007, i, f"{value:.1%}", va="center", fontsize=8.2, color=NAVY)
    ax2.set_yticks(y, labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.23)
    ax2.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax2.set_xlabel("Portfolio weight")
    ax2.set_title("ERC gives each currency an equal 11.1% risk budget", loc="left")
    ax2.legend(loc="lower right")
    _style_axes(ax2, grid_axis="x")

    ratio = eq_share.max() / eq_share.min()
    _figure_title(
        fig,
        f"Risk budgeting: equal capital weights hide a {ratio:.1f}× risk spread",
        "Trailing two-year covariance (504 daily observations ending 2026-12-30). "
        f"Equal-weight risk shares range from {eq_share.min():.1%} ({labels[int(eq_share.argmin())]}) to {eq_share.max():.1%} ({labels[int(eq_share.argmax())]}).",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.875], w_pad=2.0)
    _save(fig, path)

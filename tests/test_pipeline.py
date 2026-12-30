from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fxrisk.report import run_analysis


def test_end_to_end_pipeline_with_synthetic_data(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n = 360
    dates = pd.bdate_range("2019-01-02", periods=n)
    cols = ["USD", "JPY", "GBP", "CHF", "AUD", "NZD", "CAD", "NOK", "SEK"]
    # Simulate positive quotes per EUR with gently varying cross rates; USD is numeraire.
    raw = pd.DataFrame(index=dates)
    raw["USD"] = 1.15 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    for col in cols[1:]:
        raw[col] = 1.0 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    raw = raw.reset_index().rename(columns={"index": "date"})
    raw["date"] = raw["date"].dt.strftime("%Y-%m-%d")
    raw.to_csv(tmp_path / "quotes.csv", index=False)

    config = {
        "data": {"quotes_path": str(tmp_path / "quotes.csv"), "start": None, "end": None},
        "analytics": {
            "rolling_window": 20,
            "stress_periods": {"Synthetic stress": ["2019-06-01", "2019-09-30"]},
        },
        "risk": {
            "var_window": 60,
            "ewma_lambda": 0.94,
            "ewma_init": 40,
            "fhs_window": 40,
            "garch_init": 60,
            "garch_refit_every": 60,
            "confidence_levels": [0.95, 0.99],
            "risk_budget_lookback": 120,
            "plot_start": "2019-06-01",
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    out_dir = tmp_path / "out"

    result = run_analysis(config_path=config_path, output_dir=out_dir, skip_panel=True)

    assert (out_dir / "fx_risk_report.md").exists()
    assert (out_dir / "summary.json").exists()
    for fig in [
        "currency_small_multiples.png",
        "correlation_heatmap.png",
        "rolling_risk.png",
        "pca.png",
        "var_backtest.png",
        "risk_contributions.png",
    ]:
        path = out_dir / "figures" / fig
        assert path.exists() and path.stat().st_size > 10_000
    for table in [
        "data_quality.csv",
        "currency_statistics.csv",
        "correlation_matrix.csv",
        "pca_explained_variance.csv",
        "pca_loadings.csv",
        "volatility_clustering.csv",
        "stress_episodes.csv",
        "risk_contributions.csv",
        "var_backtest_basket.csv",
    ]:
        assert (out_dir / "tables" / table).exists()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["project"] == "fx-risk-lab"
    assert summary["data"]["n_currencies"] == 9
    assert summary["var_backtest"]["n_days"] > 100
    assert len(summary["var_backtest"]["models"]) == 10  # 5 models x 2 confidence levels
    models_99 = [r for r in summary["var_backtest"]["models"] if abs(r["confidence"] - 0.99) < 1e-9]
    assert {r["model"] for r in models_99} == set(result.basket_forecasts.keys())
    report = (out_dir / "fx_risk_report.md").read_text(encoding="utf-8")
    assert "Executive summary" in report
    assert "figures/var_backtest.png" in report

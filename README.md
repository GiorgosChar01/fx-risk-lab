# FX Risk Lab

### G10 currency analytics and out-of-sample tail-risk model backtests

[![Python](https://img.shields.io/badge/Python-3.10%2B-0B2545?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://github.com/GiorgosChar01/fx-risk-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/GiorgosChar01/fx-risk-lab/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-1B7F79.svg)](LICENSE)
[![Data: ECB](https://img.shields.io/badge/Data-ECB%20reference%20rates-C99700)](data/README.md)

An end-to-end empirical risk study of the nine non-USD G10 currencies against the US dollar, using **27 years of ECB daily reference rates (1999–2026)**. The project covers data validation, stylised facts, correlation regimes, principal components, volatility clustering, and out-of-sample backtests of five one-day Value-at-Risk (VaR) models. It closes with an equal-risk-contribution (ERC) risk-budgeting analysis.

**Full research write-up:** [`reports/fx_risk_report.md`](reports/fx_risk_report.md)

---

## Headline results

| Question | Result |
|---|---|
| Is FX risk constant? | No. Annualised currency volatility ranges from **8.5% (CAD) to 12.4% (NZD)**. Ljung–Box tests on squared returns reject no volatility clustering for **8 of 9 currencies** at the 1% level (CHF is the exception). |
| What drives co-movement? | The first principal component is a broad **dollar factor** explaining **58.9%** of variance; PC1–PC3 explain **80.3%**. JPY is the clearest diversifier (average correlation **0.21** vs **0.51** for the panel). |
| Do correlations always rise in stress? | Not for a long USD-denominated G10 basket. On the worst 10% of basket days, **93.5% of currency-days are negative** and the average currency loses **0.89%**, yet pooled pairwise correlation is lower (**0.18 vs 0.44**), because the dispersion of losses is large. Volatility and tail breadth are better stress signals than a single correlation average. |
| Which VaR model survives out of sample? | At 99% on an equal-weight G10 basket (**6,417 common days**), **GARCH(1,1)-t** is the only model that passes Kupiec unconditional coverage, Christoffersen independence and conditional coverage: **64 exceptions vs 64.2 expected (1.00%)**, Kupiec *p* = 0.98, CC *p* = 0.91. |
| Do static models fail? | Historical simulation (**1.32%**, *p* = 0.013) and parametric Normal (**1.64%**, *p* < 0.001) have too many 99% exceptions and strongly clustered exceedances (independence *p* < 0.001 for both). |
| Does the basket winner generalise to every currency? | Only partly. Across the nine-currency panel at 99%, GARCH-t rejects conditional coverage for **3/9** currencies while EWMA Filtered Historical Simulation rejects for only **1/9**, despite GARCH-t having the best average exception rate (**1.02%**). |
| Is equal weight equal risk? | No. With trailing two-year covariance, equal 11.1% capital weights produce risk shares from **6.6% (CAD) to 15.4% (SEK)** — a **2.3× spread**. ERC weights equalise risk at 11.1% each (CAD rises to 17.3%, SEK falls to 7.8%). |

![VaR model backtest](reports/figures/var_backtest.png)

### 99% VaR backtest — equal-weight G10 basket, 2001-12-04 to 2026-12-30

| Model | Exceptions | Expected | Rate | Kupiec *p* | Independence *p* | CC *p* | Tick loss (bps) | ES ratio | Worst 250d | Basel zone |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Historical | 85 | 64.2 | 1.32% | 0.013 | <0.001 | <0.001 | 117.7 | 1.01 | 14 | Red |
| Normal | 105 | 64.2 | 1.64% | <0.001 | <0.001 | <0.001 | 115.0 | 1.15 | 26 | Red |
| EWMA-Normal | 95 | 64.2 | 1.48% | <0.001 | 0.714 | 0.001 | **110.4** | 1.13 | 8 | Yellow |
| EWMA-FHS | 80 | 64.2 | 1.25% | 0.056 | 0.998 | 0.161 | 120.5 | 1.00 | 8 | Yellow |
| **GARCH-t** | **64** | 64.2 | **1.00%** | **0.983** | **0.673** | **0.914** | 117.4 | 1.07 | **6** | Yellow |

*Tick loss (mean pinball loss, lower is better) and coverage rank models differently: EWMA-Normal is the sharpest 99% quantile forecast but is too thin in the tail. ES ratio is average realised loss on exception days divided by average forecast ES; values near 1 indicate well-calibrated severity. Basel zone is shown for the worst rolling 250-day window and is descriptive, not regulatory.*

![Risk contributions](reports/figures/risk_contributions.png)

---

## What the project does

1. **Data engineering** — downloads and caches ECB euro reference rates, validates the G10 extract, derives USD cross rates (`USD per foreign currency`) and builds daily spot returns with no missing observations.
2. **Descriptive and dependence analytics** — per-currency performance, drawdowns, skew and kurtosis; correlation matrix; rolling volatility and correlation; stress-episode anatomy; Ljung–Box volatility-clustering diagnostics; PCA of the correlation matrix.
3. **Tail-risk forecasting** — implements five one-day VaR/ES models from scratch:
   - Historical simulation (rolling 500 days)
   - Parametric Normal
   - RiskMetrics EWMA-Normal (λ = 0.94)
   - EWMA Filtered Historical Simulation
   - GARCH(1,1) with standardised Student-t innovations (maximum likelihood, expanding-window annual refits, analytic VaR and ES)
4. **Backtesting** — Kupiec unconditional coverage, Christoffersen independence and conditional coverage, quantile (tick) loss, ES severity ratio, Basel traffic-light zones and worst rolling 250-day exception counts. All models are compared on the **same evaluation dates**.
5. **Risk budgeting** — Euler risk contributions, inverse-volatility intuition and equal-risk-contribution weights, bridging risk measurement and portfolio construction.

Every forecast for day *t* uses information through day *t−1* only. The GARCH model is refitted on an expanding window every 252 trading days and filtered daily between refits. Unit tests explicitly check forecast causality.

## Selected exhibits

| Currency risk | Dependence structure |
|---|---|
| ![Currency small multiples](reports/figures/currency_small_multiples.png) | ![Correlation heatmap](reports/figures/correlation_heatmap.png) |

| Time-varying risk | Dollar factor |
|---|---|
| ![Rolling volatility and correlation](reports/figures/rolling_risk.png) | ![PCA](reports/figures/pca.png) |

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python -m fxrisk run                 # full pipeline: figures, tables, report (~2 minutes)
python -m fxrisk run --skip-panel    # skip the nine-currency GARCH panel (~20 seconds)
pytest                               # 33 unit and end-to-end tests
```

The committed snapshot in `data/` means the analysis runs fully offline. To refresh from the ECB:

```bash
python -m fxrisk refresh-data
```

This overwrites `data/ecb_g10_quotes.csv` with the latest history; rerun `python -m fxrisk run` to regenerate all results. Update the snapshot date/hash in `data/README.md` if you refresh it.

### CLI options

```text
python -m fxrisk run [--config config.yaml] [--output reports/] [--skip-panel]
python -m fxrisk refresh-data [--path data/ecb_g10_quotes.csv] [--start YYYY-MM-DD] [--end YYYY-MM-DD]
```

All model settings (windows, EWMA λ, GARCH refit frequency, stress episodes, confidence levels) live in [`config.yaml`](config.yaml).

## Repository structure

```text
fx-risk-lab/
├── config.yaml                    # Analysis and risk-model settings
├── data/
│   ├── ecb_g10_quotes.csv         # Committed ECB G10 snapshot (currency units per EUR)
│   └── README.md                  # Source, columns, vintage and SHA-256
├── src/fxrisk/
│   ├── data.py                    # ECB download, validation, USD cross rates, returns
│   ├── analytics.py               # Performance, drawdowns, correlation, PCA, Ljung–Box, ERC
│   ├── risk.py                    # EWMA, GARCH-t, VaR/ES models and backtests
│   ├── plots.py                   # Charts (matplotlib, consistent visual style)
│   ├── report.py                  # End-to-end pipeline + Markdown report generator
│   └── cli.py                     # `python -m fxrisk` entry point
├── tests/                         # 33 tests incl. causality checks and synthetic pipeline run
├── reports/
│   ├── fx_risk_report.md          # Full research write-up
│   ├── summary.json               # Machine-readable headline results
│   ├── figures/                   # Six PNG exhibits
│   └── tables/                    # All result tables (CSV)
├── .github/workflows/tests.yml    # GitHub Actions CI
├── pyproject.toml
└── requirements.txt
```

## Data

- **Source:** European Central Bank, euro foreign exchange reference rates, full history (`eurofxref-hist.zip`).
- **Retrieved:** 2026-12-30.
- **Vintage:** 7,168 TARGET business days from 1999-01-04 to 2026-12-30, nine non-USD G10 currencies (EUR, JPY, GBP, CHF, AUD, NZD, CAD, NOK, SEK), zero missing quotes.
- **Derivation:** the ECB publishes currency units per EUR. The USD price of foreign currency *c* is `USD per EUR / c per EUR`; EUR/USD is `USD per EUR`. Returns are simple daily USD spot returns.
- The largest observation is a real event, not an error: CHF +16.2% on 2015-01-15, when the SNB abandoned its EUR/CHF floor. It is retained.

## Limitations and honest scope

- **Spot-only, not a trading strategy.** Carry, forward points, bid–ask spreads and hedging costs are excluded; this is a risk-measurement study. Do not read the annualised spot returns as implementable excess returns.
- **Daily fixings, not intraday quotes.** ECB reference rates are 14:15 CET fixings, not executable bid/ask prices. VaR is close-to-close.
- **One conditional-volatility family.** GARCH(1,1)-t is deliberately simple; GJR-GARCH, realised volatility, regime switching and formal ES backtests (e.g. Acerbi–Szekely) are natural extensions.
- **No model is universal.** The basket and panel results disagree on the best model for individual currencies; the report treats this as evidence for volatility-adaptive risk with explicit diagnostics, not as a single-winner claim.
- **Descriptive Basel zone.** The traffic-light column summarises the worst rolling 250-day window at 99% and is not a regulatory backtest.

## Skills demonstrated

Time-series econometrics · volatility modelling (EWMA, GARCH-t, FHS) · VaR/ES estimation and coverage backtests · statistical testing (Ljung–Box, Kupiec, Christoffersen) · PCA and risk attribution · Python packaging, CLI design, automated testing and reproducible reporting.

## Author

**Giorgos Charalampous** — [GitHub](https://github.com/GiorgosChar01)

Licensed under the [MIT License](LICENSE). Data © European Central Bank; see [`data/README.md`](data/README.md).

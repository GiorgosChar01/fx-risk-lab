# G10 Currency Risk Analytics: Stylised Facts, Dependence and Tail-Risk Model Backtests

**Data:** ECB euro foreign exchange reference rates, 1999-01-05 to 2026-12-30 (7,167 daily returns; nine non-USD G10 currencies vs USD).  
**Author:** Giorgos Charalampous  
**Reproducibility:** `python -m fxrisk run` regenerates every table, figure and this report from the committed data snapshot.

## Executive summary

This study analyses 27 years of daily G10 currency data and backtests five one-day value-at-risk (VaR) models on an equal-weight G10 basket. The central result is that **currency risk is strongly time-varying and fat-tailed, so static risk models fail while volatility-adaptive models come much closer to passing out-of-sample coverage tests**. On the basket, GARCH(1,1)-t is the only model that passes the Kupiec unconditional-coverage, Christoffersen independence and conditional-coverage tests at the 99% level over the common evaluation window (2001-12-04 to 2026-12-30, 6,417 days): it predicts 64 exceptions versus 64.2 expected (1.00%), with a Kupiec p-value of 0.98 and a conditional-coverage p-value of 0.91. Historical simulation and parametric normal VaR both fail badly at 99% (1.32% and 1.64% exceptions), because they respond too slowly to volatility regimes.

**Main findings**

- **Currencies versus USD:** over the full sample, annualised volatility ranges from 8.5% (CAD) to 12.4% (NZD); excess kurtosis is above 2.8 for every currency. The largest single move is CHFUSD +16.2% on 2015-01-15 (SNB abandonment of the EUR/CHF floor), a genuine event that must not be winsorised away.
- **One dollar factor:** the first principal component of the correlation matrix explains 58.9% of variation, and PC1–PC3 explain 80.3%. JPY is the clearest diversifier: its average correlation with the other eight currencies is only 0.21, versus 0.51 for the panel as a whole.
- **Stress is broad, not necessarily more correlated:** on the worst 10% of equal-weight basket days, 93% of currency-days are negative and the average currency loses 0.89%, yet measured pairwise correlation is lower (0.18 vs 0.44 on other days). Relative moves (notably JPY) widen, so pairwise correlation is an unreliable crisis thermometer; tail losses are the better warning.
- **Volatility clustering:** Ljung–Box tests on squared returns reject no serial correlation for 9 of 10 series at the 1% level (CHF is the exception, p = 0.106), motivating EWMA and GARCH volatility dynamics.
- **Equal weight is not equal risk:** using trailing two-year covariance, the equal-weight portfolio's risk share ranges from 6.6% (CAD) to 15.4% (SEK). Equal-risk-contribution (ERC) weights range from 7.8% (SEK) to 17.3% (CAD) and give every currency an 11.1% risk budget.
- **Model choice is not one-dimensional:** GARCH-t wins on 99% coverage, while EWMA-Normal has the lowest 99% tick loss (110.4 bps vs 117.4 bps) because it is sharper; it pays for that sharpness with 95 exceptions, well above the 64.2 expected. Coverage, independence and sharpness should be assessed together.

## 1. Data and research design

The raw input is the ECB daily euro foreign exchange reference rate history, a public, audited and holiday-consistent fixing. It is published as units of currency per euro. For a USD-based investor, the price of foreign currency *c* in USD is derived as `(USD per EUR) / (c per EUR)`; EUR/USD is read directly as USD per EUR. Daily simple returns are therefore the USD spot return from holding each foreign currency. There are nine assets (EUR, JPY, GBP, CHF, AUD, NZD, CAD, NOK, SEK); USD is the base and funding currency. The equal-weight G10 basket (G10 EW) is the average of the nine returns.

The scope is **spot FX risk in USD terms**. Interest-rate carry, forward points, bid–ask spreads and hedging costs are not modelled because this project is a risk-measurement study, not a trading backtest. That distinction matters when reading the performance statistics: a currency with a positive spot return versus USD is not the same as a positive excess return on a forward position.

| Data-quality check | Result |
|---|---|
| Price observations (business days) | 7,168 |
| Return observations | 7,167 |
| First / last return | 1999-01-05 / 2026-12-30 |
| Currencies vs USD | 9 |
| Missing raw quotes | 0 |
| Missing daily returns | 0 |
| Duplicate dates | 0 |
| Non-positive quotes | 0 |
| Zero daily returns | 64 |
| Longest constant-price run | 1 day(s) |
| Largest absolute daily move | 16.16% (CHFUSD, 2015-01-15) |

The G10 extract contains no missing observations, no duplicate dates and no non-positive quotes. The longest run of unchanged reference rates is 1 day(s), so no multi-day stale-price adjustment is required. The 2015 CHF spike is retained: it is one of the most important tail observations in modern FX.

## 2. Currency-level performance and risk

| Currency | Ann. return | Ann. vol | Sharpe | Skew | Excess kurtosis | Max drawdown | Worst day | 99% VaR | 99% ES |
|---|---|---|---|---|---|---|---|---|---|
| EUR | -0.4% | 9.2% | 0.01 | 0.10 | 3.4 | -40.2% | -4.6% | 1.53% | 1.90% |
| JPY | -1.3% | 9.8% | -0.08 | 0.40 | 4.2 | -53.8% | -3.2% | 1.60% | 2.08% |
| GBP | -0.9% | 9.1% | -0.06 | -0.44 | 8.5 | -49.7% | -7.8% | 1.48% | 2.08% |
| CHF | +1.6% | 10.2% | 0.21 | 2.24 | 62.8 | -29.5% | -7.9% | 1.47% | 2.00% |
| AUD | +0.2% | 11.8% | 0.07 | -0.21 | 6.0 | -47.6% | -7.1% | 1.99% | 2.76% |
| NZD | +0.0% | 12.4% | 0.06 | -0.25 | 3.2 | -39.7% | -6.1% | 2.14% | 2.80% |
| CAD | +0.2% | 8.5% | 0.07 | -0.06 | 4.2 | -38.1% | -3.6% | 1.50% | 1.95% |
| NOK | -1.0% | 11.9% | -0.03 | -0.08 | 3.7 | -56.8% | -6.2% | 1.97% | 2.57% |
| SEK | -1.0% | 11.3% | -0.03 | 0.08 | 2.8 | -48.8% | -4.5% | 1.86% | 2.37% |

*Full-sample annualised simple return and volatility (252 trading days), skewness, excess kurtosis, maximum drawdown of a long spot position, worst daily return, and historical 99% VaR/ES expressed as positive losses. Past spot moves are not indicative of future returns.*

![Growth of 1 USD in each G10 currency](figures/currency_small_multiples.png)

The small multiples show why a single full-sample volatility number is inadequate. Volatility is visibly regime-dependent: the 2008 crisis, the 2011–12 euro crisis, the 2015 franc shock and the 2020 COVID shock all produce abrupt changes in both level and dispersion. The equal-weight basket has an annualised volatility of 7.9%, a maximum drawdown of -37.3% and historical 99% ES of 1.67% per day.

## 3. Dependence structure and the dollar factor

![Correlation matrix](figures/correlation_heatmap.png)

The correlation matrix has a clear geographic and commodity structure: EUR–SEK (0.83), EUR–NOK (0.75), AUD–NZD (0.84) and EUR–CHF (0.79) are the tightest pairs, while JPY has the weakest average correlation (0.21). The first principal component is a broad dollar factor: all nine currencies load positively on it and it explains 58.9% of total variance. PC2 (13.3%) separates JPY and CHF (positive loadings) from AUD, NZD and CAD (negative loadings), consistent with a risk-off / commodity bloc split.

![Principal components](figures/pca.png)

**A stress-period caution.** A common caricature is that correlations rise in every crisis. For a long-only G10 basket measured against USD, that is not what the data show. Across the worst 10% of basket days, 93% of currency-days are negative (versus 45% on other days) and the average currency moves -0.89%, so losses are broad-based. Yet the pooled pairwise correlation across those days is only 0.18, below the 0.44 on other days: the dispersion of losses across currencies is large, and JPY falls far less than the commodity currencies (and rises on roughly 30% of those worst days). Calendar stress episodes make the same point: average correlation was not uniformly higher in 2008–09, while volatility was much higher. Risk managers should therefore monitor volatility and tail breadth, not just a single correlation average.

### Stress-episode anatomy

| Episode | Window | Days | Basket ann. return | Basket ann. vol | Max drawdown | Avg. correlation | Share of currency-days negative |
|---|---|---|---|---|---|---|---|
| Global financial crisis | 2008-09-01 to 2009-06-30 | 211 | -6.3% | 16.8% | -18.6% | 0.49 | 52% |
| Euro area debt crisis | 2011-07-01 to 2012-09-28 | 322 | -2.3% | 8.6% | -11.7% | 0.54 | 50% |
| COVID-19 shock | 2020-02-19 to 2020-04-30 | 50 | -10.0% | 12.2% | -9.3% | 0.54 | 49% |
| Inflation and rate shock | 2022-01-03 to 2022-10-31 | 214 | -16.1% | 9.3% | -16.9% | 0.61 | 54% |

![Rolling volatility and correlation](figures/rolling_risk.png)

Rolling 63-day correlation spends most of its time between 0.43 and 0.62 (5th–95th percentile range 0.33–0.70), far from a stable constant. The upper panel shows the volatility clustering that the VaR models below try to capture.

## 4. Volatility clustering

| Series | ACF(r, 1) | ACF(r², 1) | ACF(r², 5) | Ljung–Box Q(10) | p-value |
|---|---|---|---|---|---|
| EUR | -0.01 | 0.17 | 0.11 | 851 | <0.001 |
| JPY | -0.02 | 0.11 | 0.07 | 553 | <0.001 |
| GBP | +0.03 | 0.21 | 0.10 | 974 | <0.001 |
| CHF | +0.01 | 0.02 | 0.01 | 16 | 0.106 |
| AUD | -0.02 | 0.19 | 0.16 | 3577 | <0.001 |
| NZD | -0.01 | 0.13 | 0.12 | 1267 | <0.001 |
| CAD | -0.03 | 0.24 | 0.19 | 3056 | <0.001 |
| NOK | -0.02 | 0.12 | 0.19 | 1209 | <0.001 |
| SEK | -0.01 | 0.18 | 0.13 | 1475 | <0.001 |
| G10 EW | -0.01 | 0.13 | 0.10 | 893 | <0.001 |

Daily returns themselves are close to serially uncorrelated (first-order ACF between -0.03 and +0.03), but squared returns are strongly persistent: the first-order ACF of squared returns is 0.02–0.24 across currencies, and the Ljung–Box Q(10) statistic rejects independence at the 1% level for 9 of 10 series. This is the empirical case for conditional-heteroskedasticity models rather than constant-variance risk measures.

## 5. Tail-risk model backtests

The forecasting exercise compares five one-day VaR/ES models on the equal-weight G10 basket. Every forecast for day *t* uses data available through day *t−1*. Models are estimated on rolling or expanding windows with no look-ahead; GARCH-t parameters are re-estimated every 252 trading days on an expanding window and filtered daily between refits. All models are evaluated on the **same dates** where all five have a forecast.

| Model | Forecast construction | Estimation / window |
|---|---|---|
| Historical | Empirical 1% / 5% quantile and tail mean of the trailing 500 daily returns | 500-day rolling window |
| Normal | Rolling mean and standard deviation with Gaussian quantile / ES formula | 500-day rolling window |
| EWMA-Normal | RiskMetrics EWMA variance (λ = 0.94), zero mean, Gaussian quantile / ES | 250-day seed, daily recursion |
| EWMA-FHS | Filtered historical simulation: EWMA-standardised residuals, empirical tail of trailing 500 residuals | 250-day seed; 500-day residual window |
| GARCH-t | GARCH(1,1) with constant mean and standardised Student-t innovations; analytic VaR and ES | 500-day initial window; 252-day refit |

**Basket results (common window 2001-12-04 to 2026-12-30; 6,417 days).** Kupiec tests unconditional coverage (*H₀*: exception rate equals 1−confidence). Christoffersen independence tests whether exceptions cluster; the conditional-coverage (CC) test combines both. Tick loss is the mean pinball loss for the predicted lower-tail quantile (lower is better). ES ratio is average realised loss on exception days divided by average forecast ES (>1 means ES is understated). Basel zone uses the worst 250-day window at 99%; it is descriptive here, not a regulatory verdict.

| Model | Conf. | Exceptions | Expected | Rate | Kupiec p | Indep. p | CC p | Tick loss (bps) | ES ratio | Worst 250d | Basel |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Historical | 95% | 331 | 320.9 | 5.16% | 0.563 | <0.001 | <0.001 | 77.0 | 1.02 | 44 | — |
| Historical | 99% | 85 | 64.2 | 1.32% | 0.013 | <0.001 | <0.001 | 117.7 | 1.01 | 14 | Red |
| Normal | 95% | 301 | 320.9 | 4.69% | 0.251 | <0.001 | <0.001 | 79.2 | 1.13 | 44 | — |
| Normal | 99% | 105 | 64.2 | 1.64% | <0.001 | <0.001 | <0.001 | 115.0 | 1.15 | 26 | Red |
| EWMA-Normal | 95% | 328 | 320.9 | 5.11% | 0.683 | 0.027 | 0.079 | 76.0 | 1.08 | 24 | — |
| EWMA-Normal | 99% | 95 | 64.2 | 1.48% | <0.001 | 0.714 | 0.001 | 110.4 | 1.13 | 8 | Yellow |
| EWMA-FHS | 95% | 335 | 320.9 | 5.22% | 0.421 | 0.073 | 0.145 | 76.8 | 0.99 | 23 | — |
| EWMA-FHS | 99% | 80 | 64.2 | 1.25% | 0.056 | 0.998 | 0.161 | 120.5 | 1.00 | 8 | Yellow |
| GARCH-t | 95% | 308 | 320.9 | 4.80% | 0.459 | 0.010 | 0.028 | 75.9 | 1.03 | 24 | — |
| GARCH-t | 99% | 64 | 64.2 | 1.00% | 0.983 | 0.673 | 0.914 | 117.4 | 1.07 | 6 | Yellow |

![VaR backtests](figures/var_backtest.png)

**Reading the results**

1. **Coverage at 99%.** GARCH-t is essentially exact: 64 exceptions vs 64.2 expected (1.00%), Kupiec p = 0.983, independence p = 0.673, CC p = 0.914. EWMA-FHS is close (1.25%, 80 exceptions) and does not reject independence (p = 0.998), but its unconditional coverage is borderline (p = 0.056). Historical simulation (1.32%) and Normal (1.64%) both reject correct coverage (p = 0.013 and p < 0.001) and cluster exceptions heavily (independence p < 0.001 and p < 0.001). EWMA-Normal is also too thin at 99% (1.48%, Kupiec p < 0.001), despite much better timing than Historical or Normal.
2. **At 95%.** Every model is close to the 5% target (rates 4.69%–5.22%), so the differences are concentrated in the tail. However, Historical, Normal, EWMA-Normal and GARCH-t all reject independence at 95% at the 5% level, while EWMA-FHS does not (p = 0.073). This is a useful reminder that a model can have the right average number of exceptions yet still mis-time them.
3. **Sharpness vs coverage.** EWMA-Normal has the lowest 99% tick loss (110.4 bps) because its VaR forecasts are lower and it is penalised less for occasional under-prediction by the asymmetric tick score; GARCH-t is slightly more conservative on average (1.18% vs 1.11% average 99% VaR) and has tick loss 117.4 bps. If the objective is reliable tail coverage and exception timing, GARCH-t is the preferred model; if the objective is a sharp quantile forecast without a hard coverage constraint, the ranking is less clear. Reporting both avoids reducing model selection to a single number.
4. **Exception severity.** Average realised loss on GARCH-t 99% exception days is 1.07× the forecast ES, i.e. close to unbiased on average; EWMA-Normal's ratio is 1.13 and Normal's is 1.15, consistent with thin-tail models understating the size of losses when they do occur.

### Currency-panel robustness

The same five models are backtested separately on each of the nine currencies. The table reports, for each model and confidence level, the average exception rate across currencies, the range across currencies, how many of the nine currencies reject each specification at the 5% level, and average scores.

| Model | Conf. | Mean exception rate | Range across G10 | Kupiec rejections | Indep. rejections | CC rejections | Mean tick loss (bps) | Mean ES ratio |
|---|---|---|---|---|---|---|---|---|
| Historical | 95% | 5.03% | 4.75%–5.20% | 0/9 | 6/9 | 5/9 | 99.6 | 1.02 |
| Normal | 95% | 4.55% | 3.54%–5.06% | 2/9 | 9/9 | 9/9 | 103.0 | 1.14 |
| EWMA-Normal | 95% | 5.20% | 4.38%–5.61% | 2/9 | 2/9 | 3/9 | 98.0 | 1.10 |
| EWMA-FHS | 95% | 5.16% | 5.00%–5.35% | 0/9 | 1/9 | 1/9 | 100.4 | 1.00 |
| GARCH-t | 95% | 4.65% | 3.48%–5.31% | 3/9 | 2/9 | 5/9 | 99.0 | 1.03 |
| Historical | 99% | 1.27% | 1.14%–1.43% | 5/9 | 7/9 | 9/9 | 159.5 | 1.01 |
| Normal | 99% | 1.63% | 1.04%–1.87% | 8/9 | 7/9 | 8/9 | 149.7 | 1.18 |
| EWMA-Normal | 99% | 1.72% | 1.20%–2.03% | 8/9 | 1/9 | 8/9 | 142.2 | 1.12 |
| EWMA-FHS | 99% | 1.22% | 1.08%–1.39% | 2/9 | 0/9 | 1/9 | 160.2 | 1.00 |
| GARCH-t | 99% | 1.02% | 0.53%–1.31% | 3/9 | 2/9 | 3/9 | 156.8 | 1.04 |

Panel evidence adds an important qualification to the basket result. At 99%, GARCH-t has the lowest mean exception rate (1.02%) but still rejects Kupiec for 3/9 currencies and conditional coverage for 3/9. EWMA-FHS is the most stable across the currency panel, with only 1/9 conditional-coverage rejections (Kupiec 2/9), while Historical (9/9) and Normal (8/9) remain the weakest. No model is perfect for every currency; the practical recommendation is a volatility-adaptive model with explicit tail diagnostics, not a claim that one specification is universally correct.

## 6. From measurement to risk budgeting

| Currency | 2y vol | Next-day EWMA vol | EW weight | EW risk share | ERC weight = risk share |
|---|---|---|---|---|---|
| EUR | 6.8% | 5.0% | 11.1% | 10.1% | 11.5% |
| JPY | 8.8% | 4.8% | 11.1% | 9.1% | 12.4% |
| GBP | 6.8% | 5.1% | 11.1% | 10.1% | 11.7% |
| CHF | 7.5% | 5.4% | 11.1% | 10.0% | 11.5% |
| AUD | 9.0% | 7.8% | 11.1% | 12.4% | 9.7% |
| NZD | 9.4% | 6.4% | 11.1% | 13.7% | 8.7% |
| CAD | 5.1% | 4.1% | 11.1% | 6.6% | 17.3% |
| NOK | 9.2% | 8.2% | 11.1% | 12.7% | 9.4% |
| SEK | 10.1% | 7.2% | 11.1% | 15.4% | 7.8% |

![Risk contributions](figures/risk_contributions.png)

With trailing two-year covariance, an equal 11.1% capital weight gives SEK 15.4% of portfolio volatility and CAD only 6.6%. That is a 2.3× spread in risk per unit of capital. Equal-risk-contribution weights equalise the Euler risk shares at 11.1% each, cutting SEK from 11.1% to 7.8% and raising CAD to 17.3%. CAD receives the largest ERC weight because its trailing two-year volatility is the lowest (5.1%), while SEK receives the smallest (7.8%) with the highest volatility (10.1%). This is a static risk-budgeting illustration, not an optimised alpha strategy.

## 7. Limitations and next steps

- **Spot-only scope.** Carry and forward points are excluded. The next extension is to add a point-in-time short-rate panel and test whether carry explains part of the tail and whether a carry-aware risk model improves coverage.
- **Daily reference fixings.** ECB rates are 14:15 CET fixings, not executable bid/ask quotes. VaR is a one-day close-to-close measure. Intraday risk, bid–ask execution costs and liquidity gaps are outside scope.
- **Single model family for conditional volatility.** GARCH(1,1)-t is a deliberately simple benchmark. GJR-GARCH, realised-volatility or regime-switching models, and a formal ES backtest (e.g. Acerbi–Szekely) would add depth.
- **Multiple testing and model selection.** Five models and two confidence levels are compared descriptively; no formal model-confidence-set correction is applied. The panel results should be read as robustness evidence, not independent confirmations.
- **Structural breaks.** The sample includes the euro launch, the 2015 CHF de-peg and the 2020 dash for dollars. A rolling-window analysis could quantify parameter instability more explicitly.

## 8. Reproducibility and repository map

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                     # installs the fxrisk package and CLI
python -m fxrisk run                 # regenerates reports/, figures and tables
pytest                               # unit and regression tests
```

- `data/ecb_g10_quotes.csv` — committed ECB extract (currency units per EUR), downloaded via `python -m fxrisk refresh-data`.  
- `src/fxrisk/data.py` — validation, USD cross-rate construction and return panel.  
- `src/fxrisk/analytics.py` — performance, drawdowns, correlations, PCA, Ljung–Box and risk contributions.  
- `src/fxrisk/risk.py` — EWMA, GARCH-t, Historical/Normal/FHS VaR/ES, coverage tests and scoring.  
- `src/fxrisk/report.py` — reproducible pipeline and report generation.  
- `reports/tables/` — all result tables as CSV; `reports/summary.json` — machine-readable headline results.  
- `reports/figures/` — the six figures embedded above.

*This report is for research and portfolio illustration only. It is not investment advice.*

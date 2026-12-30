from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fxrisk.data import (
    G10_CURRENCIES,
    PANEL_COLUMNS,
    RAW_QUOTE_COLUMNS,
    build_usd_panel,
    data_quality_summary,
    fx_returns,
    load_ecb_quotes,
)


def test_snapshot_shape_and_columns(quotes: pd.DataFrame) -> None:
    assert list(quotes.columns) == list(RAW_QUOTE_COLUMNS)
    assert len(quotes) == 7168
    assert str(quotes.index.min().date()) == "1999-01-04"
    assert str(quotes.index.max().date()) == "2026-12-30"
    assert not quotes.isna().any().any()
    assert (quotes > 0).all().all()
    assert quotes.index.is_monotonic_increasing


def test_usd_cross_rates(quotes: pd.DataFrame, prices: pd.DataFrame) -> None:
    assert list(prices.columns) == list(PANEL_COLUMNS)
    assert prices.shape == (len(quotes), 9)
    # EURUSD is the quoted USD per EUR.
    pd.testing.assert_series_equal(prices["EURUSD"], quotes["USD"], check_names=False)
    # JPYUSD = USD per EUR / JPY per EUR.
    expected_jpy = quotes["USD"] / quotes["JPY"]
    pd.testing.assert_series_equal(prices["JPYUSD"], expected_jpy, check_names=False, rtol=1e-12)
    # Cross identity: EURJPY (JPY per EUR) = EURUSD / JPYUSD.
    eurjpy_implied = prices["EURUSD"] / prices["JPYUSD"]
    pd.testing.assert_series_equal(eurjpy_implied, quotes["JPY"], check_names=False, rtol=1e-12)
    # Cross identity: AUDNZD (NZD per AUD) = AUDUSD / NZDUSD.
    audnzd_implied = prices["AUDUSD"] / prices["NZDUSD"]
    expected = quotes["NZD"] / quotes["AUD"]
    np.testing.assert_allclose(audnzd_implied.to_numpy(), expected.to_numpy(), rtol=1e-12)


def test_returns_are_simple_returns(returns, prices) -> None:
    assert len(returns) == len(prices) - 1
    assert not returns.isna().any().any()
    np.testing.assert_allclose(returns["EURUSD"].iloc[0], prices["EURUSD"].iloc[1] / prices["EURUSD"].iloc[0] - 1.0)
    # Equal-weight basket is invariant to which currency is used as numeraire only
    # conceptually; here we check the mechanical average.
    basket = returns.mean(axis=1)
    assert len(basket) == len(returns)
    assert np.isfinite(basket).all()


def test_known_fx_fixing() -> None:
    # On 4 January 1999 the ECB reference rates were USD 1.1789 and JPY 133.73 per EUR.
    raw = pd.DataFrame({"date": ["1999-01-04"], "USD": [1.1789], "JPY": [133.73], "GBP": [0.7111],
                        "CHF": [1.6168], "AUD": [1.91], "NZD": [2.2225], "CAD": [1.8004], "NOK": [8.855],
                        "SEK": [9.4696]})
    panel = build_usd_panel(raw)
    assert panel.loc[pd.Timestamp("1999-01-04"), "EURUSD"] == pytest.approx(1.1789)
    assert panel.loc[pd.Timestamp("1999-01-04"), "JPYUSD"] == pytest.approx(1.1789 / 133.73)


def test_start_end_filtering(quotes: pd.DataFrame) -> None:
    panel = build_usd_panel(quotes, start="2020-01-01", end="2020-12-31")
    assert panel.index.min() >= pd.Timestamp("2020-01-01")
    assert panel.index.max() <= pd.Timestamp("2020-12-31")
    assert len(panel) == 257  # ECB TARGET business days in 2020


def test_validation_rejects_bad_data() -> None:
    base = {"date": ["2020-01-02", "2020-01-03"], "USD": [1.1, 1.2], "JPY": [120.0, 121.0], "GBP": [0.85, 0.86],
            "CHF": [1.08, 1.09], "AUD": [1.6, 1.61], "NZD": [1.7, 1.71], "CAD": [1.45, 1.46], "NOK": [10.0, 10.1],
            "SEK": [10.5, 10.6]}
    good = pd.DataFrame(base)
    with pytest.raises(ValueError, match="Missing or non-numeric"):
        build_usd_panel(good.assign(JPY=[120.0, np.nan]))
    with pytest.raises(ValueError, match="strictly positive"):
        build_usd_panel(good.assign(GBP=[0.85, 0.0]))
    with pytest.raises(ValueError, match="duplicate"):
        build_usd_panel(pd.concat([good, good.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError, match="Missing required quote columns"):
        build_usd_panel(good.drop(columns=["SEK"]))


def test_data_quality_summary(quotes, prices, returns) -> None:
    table = data_quality_summary(quotes, prices, returns)
    checks = dict(zip(table["check"], table["value"]))
    assert checks["Currencies (vs USD)"] == "9"
    assert checks["Missing raw quotes"] == "0"
    assert checks["Missing daily returns"] == "0"
    assert checks["Duplicate dates"] == "0"
    assert checks["First observation"] == "1999-01-04"


def test_snapshot_is_loaded_from_expected_path() -> None:
    path = load_ecb_quotes.__defaults__[0]
    assert path.parts[-2:] == ("data", "ecb_g10_quotes.csv")
    assert len(G10_CURRENCIES) == 9

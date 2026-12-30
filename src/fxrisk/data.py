"""Data loading, validation and USD cross-rate construction.

The raw snapshot contains ECB euro reference rates: units of each currency per
1 EUR, published around 14:15 CET on TARGET business days.  The analysis works
with the nine non-USD G10 currencies quoted in USD per unit of foreign currency
(so a positive return is a gain for a USD-based investor holding the currency).
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ECB_HIST_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "ecb_g10_quotes.csv"

# Non-USD G10 currencies. Quotes are expressed as currency units per EUR.
G10_CURRENCIES: tuple[str, ...] = (
    "EUR",
    "JPY",
    "GBP",
    "CHF",
    "AUD",
    "NZD",
    "CAD",
    "NOK",
    "SEK",
)
RAW_QUOTE_COLUMNS: tuple[str, ...] = ("USD",) + G10_CURRENCIES[1:]
# Panel columns are USD per unit of the named currency.
PANEL_COLUMNS: tuple[str, ...] = tuple(f"{ccy}USD" for ccy in G10_CURRENCIES)

TRADING_DAYS = 252


def _clean_quotes(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise a raw ECB-style snapshot."""
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    if "date" not in frame.columns:
        raise ValueError("Quotes file must contain a 'date' column.")
    missing_cols = [c for c in RAW_QUOTE_COLUMNS if c not in frame.columns]
    if missing_cols:
        raise ValueError(f"Missing required quote columns: {missing_cols}")

    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame = frame[["date", *RAW_QUOTE_COLUMNS]]
    for col in RAW_QUOTE_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    if frame["date"].duplicated().any():
        raise ValueError("Quotes file contains duplicate dates.")
    if not frame["date"].is_monotonic_increasing:
        frame = frame.sort_values("date")
    quote_cols = list(RAW_QUOTE_COLUMNS)
    if frame[quote_cols].isna().any().any():
        bad = frame.loc[frame[quote_cols].isna().any(axis=1), "date"].dt.date.unique()
        raise ValueError(f"Missing or non-numeric quotes on {len(bad)} dates (first: {bad[:3]}).")
    if (frame[quote_cols] <= 0).any().any():
        raise ValueError("Quotes must be strictly positive.")

    frame = frame.set_index("date").astype(float)
    frame.index.name = "date"
    return frame


def load_ecb_quotes(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the local ECB G10 snapshot (currency units per EUR)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Quotes file not found: {path}. Run `python -m fxrisk refresh-data` first."
        )
    raw = pd.read_csv(path)
    return _clean_quotes(raw)


def refresh_ecb_snapshot(
    path: str | Path = DEFAULT_DATA_PATH,
    start: str | None = None,
    end: str | None = None,
    url: str = ECB_HIST_URL,
    timeout: int = 90,
) -> pd.DataFrame:
    """Download the full ECB history and save a validated G10 extract.

    Requires network access. The committed snapshot allows the analysis to run
    fully offline and keeps the published results tied to a known data vintage.
    """
    request = urllib.request.Request(url, headers={"User-Agent": "fx-risk-lab/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("ECB archive did not contain a CSV file.")
        with archive.open(csv_names[0]) as handle:
            raw = pd.read_csv(handle, na_values=["N/A", ""])
    raw = raw.rename(columns={"Date": "date"})
    raw = raw[[c for c in ["date", *RAW_QUOTE_COLUMNS] if c in raw.columns]]

    # The full history includes currencies that stopped being published (e.g.
    # pre-euro legacy currencies). Restrict to dates where all G10 quotes exist.
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    for col in RAW_QUOTE_COLUMNS:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna(subset=["date", *RAW_QUOTE_COLUMNS]).sort_values("date")
    if start:
        raw = raw[raw["date"] >= pd.Timestamp(start)]
    if end:
        raw = raw[raw["date"] <= pd.Timestamp(end)]
    raw["date"] = raw["date"].dt.strftime("%Y-%m-%d")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(path, index=False, lineterminator="\n")
    return _clean_quotes(raw)


def build_usd_panel(quotes: pd.DataFrame, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Convert ECB quotes (ccy per EUR) to USD per unit of foreign currency.

    For EUR: USD per EUR is the quoted USD rate.
    For any other currency c: USD per c = (USD per EUR) / (c per EUR).
    """
    quotes = _clean_quotes(quotes.reset_index()) if "date" not in quotes.columns else _clean_quotes(quotes)
    usd_per_eur = quotes["USD"]
    panel = pd.DataFrame(index=quotes.index)
    panel["EURUSD"] = usd_per_eur
    for ccy in G10_CURRENCIES[1:]:
        panel[f"{ccy}USD"] = usd_per_eur / quotes[ccy]
    panel = panel[list(PANEL_COLUMNS)]

    if start:
        panel = panel.loc[panel.index >= pd.Timestamp(start)]
    if end:
        panel = panel.loc[panel.index <= pd.Timestamp(end)]
    return panel


def fx_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns of holding each foreign currency versus USD."""
    returns = prices.pct_change(fill_method=None)
    returns = returns.iloc[1:]
    if returns.isna().any().any():
        raise ValueError("Return panel contains missing values; check the price series.")
    return returns


def currency_labels(columns: Iterable[str] | None = None) -> list[str]:
    """Turn panel column names (EURUSD) into short currency codes (EUR)."""
    cols = list(PANEL_COLUMNS if columns is None else columns)
    return [c[:-3] if c.endswith("USD") else c for c in cols]


def data_quality_summary(quotes: pd.DataFrame, prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Compact data-quality audit used in the report and README."""
    longest_stale = 0
    for col in prices.columns:
        unchanged = prices[col].diff().eq(0.0)
        run = 0
        for flag in unchanged:
            run = run + 1 if flag else 0
            longest_stale = max(longest_stale, run)
    zero_returns = int((returns == 0).sum().sum())
    rows = [
        ("Business days in sample", f"{len(prices):,}"),
        ("First observation", prices.index.min().strftime("%Y-%m-%d")),
        ("Last observation", prices.index.max().strftime("%Y-%m-%d")),
        ("Currencies (vs USD)", str(prices.shape[1])),
        ("Missing raw quotes", f"{int(quotes.isna().sum().sum())}"),
        ("Duplicate dates", f"{int(quotes.index.duplicated().sum())}"),
        ("Non-positive quotes", f"{int((quotes <= 0).sum().sum())}"),
        ("Missing daily returns", f"{int(returns.isna().sum().sum())}"),
        ("Zero daily returns", f"{zero_returns:,}"),
        ("Longest constant-price run (days)", f"{longest_stale}"),
        ("Largest absolute daily move", f"{returns.abs().max().max():.2%}"),
    ]
    return pd.DataFrame(rows, columns=["check", "value"])

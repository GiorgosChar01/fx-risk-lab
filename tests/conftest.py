from __future__ import annotations

import pandas as pd
import pytest

from fxrisk.data import build_usd_panel, fx_returns, load_ecb_quotes


@pytest.fixture(scope="session")
def quotes() -> pd.DataFrame:
    return load_ecb_quotes()


@pytest.fixture(scope="session")
def prices(quotes: pd.DataFrame) -> pd.DataFrame:
    return build_usd_panel(quotes)


@pytest.fixture(scope="session")
def returns(prices: pd.DataFrame) -> pd.DataFrame:
    return fx_returns(prices)

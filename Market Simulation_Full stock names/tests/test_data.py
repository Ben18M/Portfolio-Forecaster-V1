from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_forecaster.data import MarketDataError, clean_prices


def test_clean_prices_keeps_valid_flat_assets() -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    prices = pd.DataFrame(
        {
            "CASH": [100.0] * 5,
            "EQUITY": [100.0, 101.0, 100.5, 102.0, 103.0],
        },
        index=dates,
    )

    clean = clean_prices(prices)

    assert list(clean.columns) == ["CASH", "EQUITY"]
    assert clean["CASH"].nunique() == 1


def test_clean_prices_reports_non_overlapping_history_ranges() -> None:
    dates = pd.date_range("2020-01-01", periods=6, freq="D")
    prices = pd.DataFrame(
        {
            "OLD": [100.0, 101.0, 102.0, np.nan, np.nan, np.nan],
            "NEW": [np.nan, np.nan, np.nan, 50.0, 51.0, 52.0],
        },
        index=dates,
    )

    with pytest.raises(MarketDataError, match="do not have overlapping price histories") as exc:
        clean_prices(prices)

    assert "OLD: 2020-01-01 to 2020-01-03" in str(exc.value)
    assert "NEW: 2020-01-04 to 2020-01-06" in str(exc.value)


def test_clean_prices_reports_all_empty_columns() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"INVALID": [np.nan, np.nan, np.nan]}, index=dates)

    with pytest.raises(MarketDataError, match="no historical prices"):
        clean_prices(prices)

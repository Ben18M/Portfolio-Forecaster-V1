"""Historical market data loading and return preparation."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


class MarketDataError(ValueError):
    """Raised when price data cannot be loaded or cleaned."""


@dataclass(frozen=True)
class MarketData:
    """Cleaned price data with daily and monthly returns."""

    prices: pd.DataFrame
    daily_returns: pd.DataFrame
    monthly_prices: pd.DataFrame
    monthly_returns: pd.DataFrame


def normalize_tickers(tickers: Iterable[str]) -> list[str]:
    """Normalize, de-duplicate, and validate ticker symbols."""

    cleaned: list[str] = []
    for ticker in tickers:
        symbol = str(ticker).strip().upper()
        if symbol and symbol not in cleaned:
            cleaned.append(symbol)
    if not cleaned:
        raise MarketDataError("At least one ticker is required.")
    return cleaned


def download_adjusted_close(
    tickers: Iterable[str],
    start_date: str,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance with yfinance.

    The function handles the different column layouts returned by yfinance for
    one or many tickers and raises a clear error for empty or invalid results.
    """

    symbols = normalize_tickers(tickers)
    try:
        import yfinance as yf
    except ImportError as exc:
        raise MarketDataError(
            "yfinance is required for downloads. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    configure_yfinance_cache(yf)

    raw = yf.download(
        symbols,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw.empty:
        raise MarketDataError(
            "No market data was returned. Check tickers, dates, and internet access."
        )

    prices = _extract_adjusted_close(raw, symbols)
    prices = prices.reindex(columns=symbols)

    missing = [
        symbol
        for symbol in symbols
        if symbol not in prices.columns or prices[symbol].dropna().empty
    ]
    if missing:
        raise MarketDataError(
            "Yahoo returned no historical prices for: "
            f"{', '.join(missing)}. Choose another search result or exchange listing."
        )

    insufficient = [
        symbol
        for symbol in symbols
        if pd.to_numeric(prices[symbol], errors="coerce").dropna().shape[0] < 2
    ]
    if insufficient:
        raise MarketDataError(
            "Yahoo returned fewer than two historical prices for: "
            f"{', '.join(insufficient)}. Choose another listing or a wider history range."
        )

    prices = clean_prices(prices)
    if len(prices) < 2:
        raise MarketDataError(
            "The selected investments have fewer than two shared price dates. "
            "Use a wider history range or choose listings with overlapping histories."
        )
    return prices


def prepare_market_data(prices: pd.DataFrame) -> MarketData:
    """Clean price data and calculate daily and monthly returns."""

    clean = clean_prices(prices)
    daily_returns = calculate_returns(clean)
    monthly_prices = clean.resample("ME").last().dropna(how="all")
    monthly_returns = calculate_returns(monthly_prices)
    return MarketData(
        prices=clean,
        daily_returns=daily_returns,
        monthly_prices=monthly_prices,
        monthly_returns=monthly_returns,
    )


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate percentage returns from price data."""

    returns = prices.pct_change(fill_method=None)
    returns = returns.replace([np.inf, -np.inf], np.nan)
    return returns.dropna(how="all")


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Sort, coerce, and clean a price frame.

    Missing values are forward-filled and then rows with remaining gaps are
    dropped so covariance estimates are aligned across assets. Flat price
    series remain valid because cash-like instruments can legitimately have
    zero historical volatility.
    """

    if prices.empty:
        raise MarketDataError("Price data is empty.")

    clean = prices.copy()
    clean.index = pd.to_datetime(clean.index)
    clean = clean.sort_index()
    clean = clean[~clean.index.duplicated(keep="last")]
    clean = clean.apply(pd.to_numeric, errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(axis=1, how="all")

    if clean.shape[1] == 0:
        raise MarketDataError(
            "Yahoo returned no historical prices for the selected investments. "
            "Choose another search result or exchange listing."
        )

    coverage = _price_coverage(clean)
    available_ranges = [date_range for date_range in coverage.values() if date_range is not None]
    common_start = max(date_range[0] for date_range in available_ranges)
    common_end = min(date_range[1] for date_range in available_ranges)
    if common_start > common_end:
        raise MarketDataError(
            "The selected investments do not have overlapping price histories. "
            f"Available ranges: {_format_coverage(coverage)}. "
            "Choose a later history start date or another exchange listing."
        )

    clean = clean.loc[common_start:common_end]
    clean = clean.ffill().dropna(how="any")

    if clean.empty:
        raise MarketDataError(
            "The selected investments do not have overlapping price histories. "
            f"Available ranges: {_format_coverage(coverage)}. "
            "Choose a later history start date or another exchange listing."
        )
    return clean


def _price_coverage(prices: pd.DataFrame) -> dict[str, tuple[pd.Timestamp, pd.Timestamp] | None]:
    """Return first and last available dates for each price column."""

    coverage: dict[str, tuple[pd.Timestamp, pd.Timestamp] | None] = {}
    for column in prices.columns:
        available = prices[column].dropna()
        coverage[str(column)] = (
            (pd.Timestamp(available.index[0]), pd.Timestamp(available.index[-1]))
            if not available.empty
            else None
        )
    return coverage


def _format_coverage(
    coverage: dict[str, tuple[pd.Timestamp, pd.Timestamp] | None],
) -> str:
    """Format price-history coverage for a concise user-facing error."""

    parts = []
    for symbol, date_range in coverage.items():
        if date_range is None:
            parts.append(f"{symbol}: none")
        else:
            start, end = date_range
            parts.append(f"{symbol}: {start.date()} to {end.date()}")
    return "; ".join(parts)


def _extract_adjusted_close(raw: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    """Extract adjusted close columns from a yfinance download response."""

    if isinstance(raw.columns, pd.MultiIndex):
        level_zero = [str(value) for value in raw.columns.get_level_values(0)]
        if "Adj Close" in level_zero:
            prices = raw["Adj Close"]
        elif "Close" in level_zero:
            prices = raw["Close"]
        else:
            raise MarketDataError("Yahoo data did not include close prices.")
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(symbols[0])
        return prices

    column_lookup = {str(column).lower(): column for column in raw.columns}
    close_column = column_lookup.get("adj close") or column_lookup.get("close")
    if close_column is None:
        raise MarketDataError("Yahoo data did not include close prices.")
    return raw[[close_column]].rename(columns={close_column: symbols[0]})


def configure_yfinance_cache(yf_module) -> None:
    """Point yfinance sqlite caches at a writable project-local directory."""

    cache_dir = Path(
        os.environ.get("PORTFOLIO_FORECASTER_YF_CACHE_DIR", ".cache/yfinance")
    ).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(yf_module, "set_tz_cache_location"):
        yf_module.set_tz_cache_location(str(cache_dir))
    cache_module = getattr(yf_module, "cache", None)
    if cache_module is not None and hasattr(cache_module, "set_cache_location"):
        cache_module.set_cache_location(str(cache_dir))


_configure_yfinance_cache = configure_yfinance_cache

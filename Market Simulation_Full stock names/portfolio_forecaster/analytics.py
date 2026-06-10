"""Historical return and risk analytics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_forecaster.config import (
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS_PER_YEAR,
)
from portfolio_forecaster.data import calculate_returns


@dataclass(frozen=True)
class HistoricalAnalytics:
    """Historical analytics for assets and the weighted portfolio."""

    asset_metrics: pd.DataFrame
    portfolio_metrics: dict[str, float]
    correlation_matrix: pd.DataFrame
    covariance_matrix: pd.DataFrame
    beta_vs_benchmark: pd.Series


def cagr(values: pd.Series) -> float:
    """Calculate compound annual growth rate from a value series."""

    clean = values.dropna()
    if len(clean) < 2:
        return float("nan")
    start = float(clean.iloc[0])
    end = float(clean.iloc[-1])
    if start <= 0 or end <= 0:
        return float("nan")
    years = max((clean.index[-1] - clean.index[0]).days / 365.25, 1 / 365.25)
    return (end / start) ** (1 / years) - 1


def annualized_volatility(
    returns: pd.Series | pd.DataFrame,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series | float:
    """Calculate annualized volatility."""

    volatility = returns.std(ddof=1) * np.sqrt(periods_per_year)
    return _maybe_scalar(volatility)


def monthly_volatility(monthly_returns: pd.Series | pd.DataFrame) -> pd.Series | float:
    """Calculate unannualized monthly volatility."""

    return _maybe_scalar(monthly_returns.std(ddof=1))


def max_drawdown(values: pd.Series) -> float:
    """Calculate maximum drawdown as a negative decimal return."""

    clean = values.dropna()
    if clean.empty:
        return float("nan")
    peaks = clean.cummax()
    drawdowns = clean / peaks - 1
    return float(drawdowns.min())


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Calculate annualized Sharpe ratio."""

    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    excess = clean - risk_free_rate / periods_per_year
    std = clean.std(ddof=1)
    if std == 0 or np.isnan(std):
        return float("nan")
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Calculate annualized Sortino ratio using downside deviation."""

    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    excess = clean - risk_free_rate / periods_per_year
    downside = excess[excess < 0]
    downside_std = downside.std(ddof=1)
    if downside_std == 0 or np.isnan(downside_std):
        return float("nan")
    return float(excess.mean() / downside_std * np.sqrt(periods_per_year))


def value_at_risk(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical Value at Risk as a positive loss decimal."""

    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    return float(-np.quantile(clean, 1 - confidence))


def expected_shortfall(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical Expected Shortfall as a positive average tail loss."""

    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    threshold = np.quantile(clean, 1 - confidence)
    tail = clean[clean <= threshold]
    if tail.empty:
        return float("nan")
    return float(-tail.mean())


def beta_vs_benchmark(
    returns: pd.DataFrame,
    benchmark: str = "SPY",
) -> pd.Series:
    """Calculate beta for each asset versus a benchmark return series."""

    if benchmark not in returns.columns:
        return pd.Series(np.nan, index=returns.columns, name="beta")

    benchmark_returns = returns[benchmark].dropna()
    variance = benchmark_returns.var(ddof=1)
    if variance == 0 or np.isnan(variance):
        return pd.Series(np.nan, index=returns.columns, name="beta")

    beta_values = {}
    for column in returns.columns:
        aligned = pd.concat([returns[column], benchmark_returns], axis=1).dropna()
        if len(aligned) < 2:
            beta_values[column] = np.nan
        else:
            beta_values[column] = aligned.iloc[:, 0].cov(aligned.iloc[:, 1]) / variance
    return pd.Series(beta_values, name="beta")


def analyze_historical_returns(
    prices: pd.DataFrame,
    weights: pd.Series | dict[str, float] | None = None,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    benchmark: str = "SPY",
) -> HistoricalAnalytics:
    """Calculate asset-level and portfolio-level historical analytics."""

    returns = calculate_returns(prices)
    monthly_returns = calculate_returns(prices.resample("ME").last().dropna(how="all"))
    asset_metrics = _asset_metric_frame(prices, returns, monthly_returns, risk_free_rate)

    investable_columns = [column for column in prices.columns if column != benchmark]
    if not investable_columns:
        investable_columns = list(prices.columns)
    portfolio_weights = _portfolio_weight_series(investable_columns, weights)
    portfolio_returns = returns[investable_columns].dropna().dot(portfolio_weights)
    portfolio_values = (1 + portfolio_returns).cumprod()

    portfolio_metrics = {
        "cagr": cagr(portfolio_values),
        "annualized_volatility": float(annualized_volatility(portfolio_returns)),
        "monthly_volatility": float(
            monthly_volatility(
                monthly_returns[investable_columns].dropna().dot(portfolio_weights)
            )
        ),
        "max_drawdown": max_drawdown(portfolio_values),
        "sharpe_ratio": sharpe_ratio(portfolio_returns, risk_free_rate),
        "sortino_ratio": sortino_ratio(portfolio_returns, risk_free_rate),
        "var_95": value_at_risk(portfolio_returns, 0.95),
        "var_99": value_at_risk(portfolio_returns, 0.99),
        "expected_shortfall_95": expected_shortfall(portfolio_returns, 0.95),
        "expected_shortfall_99": expected_shortfall(portfolio_returns, 0.99),
    }

    return HistoricalAnalytics(
        asset_metrics=asset_metrics,
        portfolio_metrics=portfolio_metrics,
        correlation_matrix=returns.corr(),
        covariance_matrix=returns.cov(),
        beta_vs_benchmark=beta_vs_benchmark(returns, benchmark),
    )


def _asset_metric_frame(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    risk_free_rate: float,
) -> pd.DataFrame:
    rows: dict[str, dict[str, float]] = {}
    for column in prices.columns:
        series_returns = returns[column].dropna()
        rows[column] = {
            "cagr": cagr(prices[column]),
            "annualized_volatility": float(annualized_volatility(series_returns)),
            "monthly_volatility": float(monthly_volatility(monthly_returns[column].dropna()))
            if column in monthly_returns
            else np.nan,
            "max_drawdown": max_drawdown(prices[column]),
            "sharpe_ratio": sharpe_ratio(series_returns, risk_free_rate),
            "sortino_ratio": sortino_ratio(series_returns, risk_free_rate),
            "var_95": value_at_risk(series_returns, 0.95),
            "var_99": value_at_risk(series_returns, 0.99),
            "expected_shortfall_95": expected_shortfall(series_returns, 0.95),
            "expected_shortfall_99": expected_shortfall(series_returns, 0.99),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _portfolio_weight_series(
    columns: list[str],
    weights: pd.Series | dict[str, float] | None,
) -> pd.Series:
    if weights is None:
        return pd.Series(1 / len(columns), index=columns)

    weight_series = pd.Series(weights, dtype=float).reindex(columns).fillna(0.0)
    total = float(weight_series.sum())
    if total <= 0:
        raise ValueError("Portfolio weights must sum to a positive value.")
    return weight_series / total


def _maybe_scalar(value: pd.Series | float) -> pd.Series | float:
    if isinstance(value, pd.Series):
        return value
    return float(value)

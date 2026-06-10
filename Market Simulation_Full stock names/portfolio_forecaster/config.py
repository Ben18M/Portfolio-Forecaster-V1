"""Configuration objects and shared constants for portfolio forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from portfolio_forecaster.profiles import AssetProfile


TRADING_DAYS_PER_YEAR = 252
MONTHS_PER_YEAR = 12
DEFAULT_BENCHMARK = "SPY"
DEFAULT_INFLATION_RATE = 0.02
DEFAULT_RISK_FREE_RATE = 0.02
DEFAULT_RANDOM_SEED = 42

InputMode = Literal["auto", "weights", "values"]
RebalanceFrequency = Literal["monthly", "quarterly", "yearly", "never"]


@dataclass(frozen=True)
class PortfolioInput:
    """User-facing portfolio and forecast configuration.

    ``positions`` can be weights that sum to one or current market values.
    For weights, ``initial_capital`` is the starting portfolio value. For
    values, the sum of ``positions`` is the starting portfolio value and
    ``initial_capital`` is treated as the invested basis for ROI and taxes.
    """

    positions: dict[str, float]
    initial_capital: float | None = None
    input_mode: InputMode = "auto"
    monthly_contribution: float = 0.0
    contribution_allocation: dict[str, float] | None = None
    forecast_years: int = 10
    simulations: int = 1_000
    rebalance_frequency: RebalanceFrequency = "monthly"
    target_value: float | None = None
    benchmark: str = DEFAULT_BENCHMARK
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE
    inflation_rate: float = DEFAULT_INFLATION_RATE
    random_seed: int | None = DEFAULT_RANDOM_SEED
    scenario_name: str = "normal_market"
    custom_scenario: dict | None = None
    asset_profiles: dict[str, AssetProfile] | None = None
    apply_taxes: bool = False


@dataclass(frozen=True)
class NormalizedPortfolio:
    """Validated portfolio arrays aligned to a stable ticker order."""

    tickers: tuple[str, ...]
    weights: np.ndarray
    start_values: np.ndarray
    starting_value: float
    invested_basis: float
    monthly_contributions: np.ndarray
    total_monthly_contribution: float
    input_mode: Literal["weights", "values"]
    asset_profiles: dict[str, AssetProfile]

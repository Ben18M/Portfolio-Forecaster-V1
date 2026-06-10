"""Portfolio forecast orchestration and output metric calculation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_forecaster.analytics import HistoricalAnalytics, analyze_historical_returns
from portfolio_forecaster.config import MONTHS_PER_YEAR, NormalizedPortfolio, PortfolioInput
from portfolio_forecaster.data import prepare_market_data
from portfolio_forecaster.gbm import GBMResult, simulate_multi_asset_gbm
from portfolio_forecaster.profiles import AssetProfile, default_asset_profile
from portfolio_forecaster.scenarios import MarketScenario, get_scenario, scenario_from_dict
from portfolio_forecaster.taxes import GermanTaxModel, TaxConfig, TaxSummary


@dataclass(frozen=True)
class ForecastMetrics:
    """Summary metrics calculated from simulation output."""

    total_invested: float
    median_final_value: float
    mean_final_value: float
    percentile_5: float
    percentile_10: float
    percentile_25: float
    percentile_75: float
    percentile_90: float
    percentile_95: float
    probability_of_loss: float
    probability_of_reaching_target: float | None
    expected_roi: float
    real_roi: float
    median_max_drawdown: float
    worst_max_drawdown: float
    worst_path_index: int
    best_path_index: int
    median_after_tax_final_value: float | None = None
    mean_after_tax_final_value: float | None = None


@dataclass(frozen=True)
class ForecastResult:
    """Full result object for a portfolio forecast."""

    portfolio: NormalizedPortfolio
    scenario: MarketScenario
    paths: GBMResult
    analytics: HistoricalAnalytics
    metrics: ForecastMetrics
    tax_summary: TaxSummary | None


def run_forecast(
    config: PortfolioInput,
    prices: pd.DataFrame,
    tax_config: TaxConfig | None = None,
) -> ForecastResult:
    """Run a complete historical analytics and Monte Carlo forecast workflow."""

    portfolio = normalize_portfolio(config)
    missing = [ticker for ticker in portfolio.tickers if ticker not in prices.columns]
    if missing:
        raise ValueError(f"Price data is missing required tickers: {', '.join(missing)}")

    market_data = prepare_market_data(prices)
    simulation_prices = market_data.prices.loc[:, list(portfolio.tickers)]
    expected_returns, covariance = estimate_monthly_assumptions(simulation_prices)
    scenario = _resolve_scenario(config)

    paths = simulate_multi_asset_gbm(
        start_values=portfolio.start_values,
        expected_returns=expected_returns,
        covariance_matrix=covariance,
        months=config.forecast_years * MONTHS_PER_YEAR,
        simulations=config.simulations,
        target_weights=portfolio.weights,
        monthly_contributions=portfolio.monthly_contributions,
        rebalance_frequency=config.rebalance_frequency,
        scenario=scenario,
        tickers=portfolio.tickers,
        asset_profiles=portfolio.asset_profiles,
        default_inflation=config.inflation_rate,
        seed=config.random_seed,
    )

    analytics = analyze_historical_returns(
        market_data.prices,
        weights=dict(zip(portfolio.tickers, portfolio.weights, strict=True)),
        risk_free_rate=config.risk_free_rate,
        benchmark=config.benchmark,
    )
    tax_model = GermanTaxModel(tax_config or TaxConfig(enabled=config.apply_taxes))
    total_invested = portfolio.invested_basis + (
        portfolio.total_monthly_contribution * config.forecast_years * MONTHS_PER_YEAR
    )
    tax_summary = None
    after_tax_final_values = None
    if tax_model.config.enabled:
        after_tax_final_values, _ = tax_model.apply_to_final_values(
            paths.portfolio_values[:, -1],
            total_invested,
            config.forecast_years,
        )
        tax_summary = tax_model.summarize(
            paths.portfolio_values[:, -1],
            total_invested,
            config.forecast_years,
        )

    metrics = calculate_output_metrics(
        paths=paths,
        total_invested=total_invested,
        target_value=config.target_value,
        after_tax_final_values=after_tax_final_values,
    )

    return ForecastResult(
        portfolio=portfolio,
        scenario=scenario,
        paths=paths,
        analytics=analytics,
        metrics=metrics,
        tax_summary=tax_summary,
    )


def normalize_portfolio(config: PortfolioInput) -> NormalizedPortfolio:
    """Validate positions and convert them into aligned numpy arrays."""

    if not config.positions:
        raise ValueError("positions cannot be empty.")
    if config.forecast_years <= 0:
        raise ValueError("forecast_years must be positive.")
    if config.simulations <= 0:
        raise ValueError("simulations must be positive.")
    if config.monthly_contribution < 0:
        raise ValueError("monthly_contribution cannot be negative.")

    positions = {str(k).strip().upper(): float(v) for k, v in config.positions.items()}
    if any(not ticker for ticker in positions):
        raise ValueError("Ticker symbols cannot be blank.")
    if any(value < 0 for value in positions.values()):
        raise ValueError("Position values cannot be negative.")

    tickers = tuple(positions.keys())
    raw_values = np.array([positions[ticker] for ticker in tickers], dtype=float)
    input_mode = _infer_input_mode(raw_values, config.input_mode)

    if input_mode == "weights":
        total_weight = raw_values.sum()
        if not np.isclose(total_weight, 1.0, atol=1e-6):
            raise ValueError("Weight-based positions must sum to 1.")
        if config.initial_capital is None or config.initial_capital <= 0:
            raise ValueError("initial_capital must be positive for weight-based input.")
        weights = raw_values / total_weight
        start_values = weights * config.initial_capital
        starting_value = float(config.initial_capital)
        invested_basis = float(config.initial_capital)
    else:
        starting_value = float(raw_values.sum())
        if starting_value <= 0:
            raise ValueError("Value-based positions must sum to a positive amount.")
        weights = raw_values / starting_value
        start_values = raw_values
        invested_basis = (
            float(config.initial_capital)
            if config.initial_capital is not None and config.initial_capital > 0
            else starting_value
        )

    monthly_contributions = _normalize_contributions(
        tickers,
        weights,
        config.monthly_contribution,
        config.contribution_allocation,
    )
    asset_profiles = _normalize_asset_profiles(tickers, config.asset_profiles)

    return NormalizedPortfolio(
        tickers=tickers,
        weights=weights,
        start_values=start_values,
        starting_value=starting_value,
        invested_basis=invested_basis,
        monthly_contributions=monthly_contributions,
        total_monthly_contribution=float(monthly_contributions.sum()),
        input_mode=input_mode,
        asset_profiles=asset_profiles,
    )


def estimate_monthly_assumptions(prices: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Estimate annualized expected returns and covariance from monthly returns."""

    market_data = prepare_market_data(prices)
    returns = market_data.monthly_returns.dropna(how="any")
    if len(returns) < 2:
        returns = market_data.daily_returns.dropna(how="any")
        periods_per_year = 252
    else:
        periods_per_year = 12

    if len(returns) < 2:
        raise ValueError("Not enough historical returns to estimate GBM assumptions.")

    expected_returns = returns.mean().to_numpy(dtype=float) * periods_per_year
    covariance = returns.cov().to_numpy(dtype=float) * periods_per_year
    covariance = np.nan_to_num(covariance, nan=0.0, posinf=0.0, neginf=0.0)
    covariance = (covariance + covariance.T) / 2
    return expected_returns, covariance


def calculate_output_metrics(
    paths: GBMResult,
    total_invested: float,
    target_value: float | None = None,
    after_tax_final_values: np.ndarray | None = None,
) -> ForecastMetrics:
    """Calculate required simulation output metrics."""

    final_values = paths.portfolio_values[:, -1]
    real_final_values = paths.real_portfolio_values[:, -1]
    drawdowns = max_drawdown_distribution(paths.portfolio_values)
    worst_path_index = int(np.argmin(final_values))
    best_path_index = int(np.argmax(final_values))
    probability_target = (
        float(np.mean(final_values >= target_value)) if target_value is not None else None
    )

    median_after_tax = None
    mean_after_tax = None
    if after_tax_final_values is not None:
        median_after_tax = float(np.median(after_tax_final_values))
        mean_after_tax = float(np.mean(after_tax_final_values))

    return ForecastMetrics(
        total_invested=float(total_invested),
        median_final_value=float(np.median(final_values)),
        mean_final_value=float(np.mean(final_values)),
        percentile_5=float(np.percentile(final_values, 5)),
        percentile_10=float(np.percentile(final_values, 10)),
        percentile_25=float(np.percentile(final_values, 25)),
        percentile_75=float(np.percentile(final_values, 75)),
        percentile_90=float(np.percentile(final_values, 90)),
        percentile_95=float(np.percentile(final_values, 95)),
        probability_of_loss=float(np.mean(final_values < total_invested)),
        probability_of_reaching_target=probability_target,
        expected_roi=float(np.mean(final_values / total_invested - 1)),
        real_roi=float(np.mean(real_final_values / total_invested - 1)),
        median_max_drawdown=float(np.median(drawdowns)),
        worst_max_drawdown=float(np.min(drawdowns)),
        worst_path_index=worst_path_index,
        best_path_index=best_path_index,
        median_after_tax_final_value=median_after_tax,
        mean_after_tax_final_value=mean_after_tax,
    )


def max_drawdown_distribution(paths: np.ndarray) -> np.ndarray:
    """Calculate maximum drawdown for each simulated path."""

    peaks = np.maximum.accumulate(paths, axis=1)
    drawdowns = paths / peaks - 1
    return drawdowns.min(axis=1)


def _infer_input_mode(values: np.ndarray, requested_mode: str) -> str:
    if requested_mode not in {"auto", "weights", "values"}:
        raise ValueError("input_mode must be 'auto', 'weights', or 'values'.")
    if requested_mode != "auto":
        return requested_mode
    if np.all(values <= 1.0) and np.isclose(values.sum(), 1.0, atol=1e-6):
        return "weights"
    return "values"


def _normalize_contributions(
    tickers: tuple[str, ...],
    weights: np.ndarray,
    monthly_contribution: float,
    allocation: dict[str, float] | None,
) -> np.ndarray:
    if allocation is None:
        return weights * monthly_contribution

    allocation_values = {str(k).strip().upper(): float(v) for k, v in allocation.items()}
    unknown = sorted(set(allocation_values) - set(tickers))
    if unknown:
        raise ValueError(f"Contribution allocation contains unknown tickers: {', '.join(unknown)}")
    if any(value < 0 for value in allocation_values.values()):
        raise ValueError("Contribution allocation values cannot be negative.")

    aligned = np.array([allocation_values.get(ticker, 0.0) for ticker in tickers], dtype=float)
    total = float(aligned.sum())
    if total == 0:
        return np.zeros_like(weights)
    if np.all(aligned <= 1.0) and np.isclose(total, 1.0, atol=1e-6):
        return aligned * monthly_contribution
    return aligned


def _resolve_scenario(config: PortfolioInput) -> MarketScenario:
    if config.custom_scenario:
        return scenario_from_dict(config.custom_scenario)
    return get_scenario(config.scenario_name)


def _normalize_asset_profiles(
    tickers: tuple[str, ...],
    profiles: dict[str, AssetProfile] | None,
) -> dict[str, AssetProfile]:
    provided = {
        str(ticker).strip().upper(): profile
        for ticker, profile in (profiles or {}).items()
        if str(ticker).strip()
    }
    return {
        ticker: provided.get(ticker, default_asset_profile())
        for ticker in tickers
    }

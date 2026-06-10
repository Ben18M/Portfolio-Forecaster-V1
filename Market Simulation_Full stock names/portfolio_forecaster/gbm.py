"""Geometric Brownian Motion simulation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from portfolio_forecaster.config import RebalanceFrequency
from portfolio_forecaster.profiles import AssetProfile
from portfolio_forecaster.scenarios import MarketScenario, get_scenario, scenario_assumptions_for_month


@dataclass(frozen=True)
class GBMResult:
    """Simulated nominal, real, and asset-level paths."""

    asset_values: np.ndarray
    portfolio_values: np.ndarray
    real_portfolio_values: np.ndarray
    inflation_index: np.ndarray


def simulate_single_asset_gbm(
    start_price: float,
    mu: float,
    sigma: float,
    months: int,
    simulations: int,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate single-asset monthly GBM price paths."""

    if start_price <= 0:
        raise ValueError("start_price must be positive.")
    if sigma < 0:
        raise ValueError("sigma cannot be negative.")
    if months < 1 or simulations < 1:
        raise ValueError("months and simulations must be positive.")

    rng = np.random.default_rng(seed)
    dt = 1 / 12
    shocks = rng.standard_normal((simulations, months))
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    paths = np.empty((simulations, months + 1), dtype=float)
    paths[:, 0] = start_price
    paths[:, 1:] = start_price * np.exp(np.cumsum(log_returns, axis=1))
    return paths


def simulate_multi_asset_gbm(
    start_values: np.ndarray,
    expected_returns: np.ndarray,
    covariance_matrix: np.ndarray,
    months: int,
    simulations: int,
    target_weights: np.ndarray,
    monthly_contributions: np.ndarray | None = None,
    rebalance_frequency: RebalanceFrequency = "monthly",
    scenario: MarketScenario | None = None,
    tickers: tuple[str, ...] | None = None,
    asset_profiles: dict[str, AssetProfile] | None = None,
    default_inflation: float = 0.02,
    seed: int | None = None,
) -> GBMResult:
    """Simulate correlated monthly GBM paths for multiple assets."""

    start_values = np.asarray(start_values, dtype=float)
    expected_returns = np.asarray(expected_returns, dtype=float)
    covariance_matrix = np.asarray(covariance_matrix, dtype=float)
    target_weights = np.asarray(target_weights, dtype=float)
    contributions = (
        np.zeros_like(start_values, dtype=float)
        if monthly_contributions is None
        else np.asarray(monthly_contributions, dtype=float)
    )
    _validate_multi_asset_inputs(
        start_values,
        expected_returns,
        covariance_matrix,
        months,
        simulations,
        target_weights,
        contributions,
    )

    scenario = scenario or get_scenario("normal_market")
    rng = np.random.default_rng(seed)
    asset_count = len(start_values)

    asset_values = np.empty((simulations, months + 1, asset_count), dtype=float)
    portfolio_values = np.empty((simulations, months + 1), dtype=float)
    real_values = np.empty((simulations, months + 1), dtype=float)
    inflation_index = np.empty(months + 1, dtype=float)
    active_assets = np.ones((simulations, asset_count), dtype=bool)

    asset_values[:, 0, :] = start_values
    portfolio_values[:, 0] = start_values.sum()
    inflation_index[0] = 1.0
    real_values[:, 0] = portfolio_values[:, 0]

    dt = 1 / 12
    for month in range(1, months + 1):
        prev_values = asset_values[:, month - 1, :] + contributions * active_assets
        assumptions = scenario_assumptions_for_month(
            expected_returns,
            covariance_matrix,
            scenario,
            month,
            default_inflation,
            tickers=tickers,
            asset_profiles=asset_profiles,
        )

        log_returns = _draw_correlated_log_returns(
            rng,
            assumptions.expected_returns,
            assumptions.covariance,
            simulations,
            dt,
        )
        if assumptions.crash_returns is not None:
            crash_returns = np.clip(assumptions.crash_returns, -0.999999, None)
            log_returns += np.log1p(crash_returns)

        current_values = np.where(active_assets, prev_values * np.exp(log_returns), 0.0)
        if np.any(assumptions.default_probabilities > 0):
            default_events = (
                rng.random((simulations, asset_count))
                < assumptions.default_probabilities
            ) & active_assets
            active_assets[default_events] = False
            current_values[default_events] = 0.0

        if _should_rebalance(rebalance_frequency, month):
            current_values = _rebalance_active_assets(
                current_values,
                target_weights,
                active_assets,
            )

        asset_values[:, month, :] = current_values
        portfolio_values[:, month] = current_values.sum(axis=1)

        monthly_inflation = (1 + assumptions.inflation) ** dt - 1
        inflation_index[month] = inflation_index[month - 1] * (1 + monthly_inflation)
        real_values[:, month] = portfolio_values[:, month] / inflation_index[month]

    return GBMResult(
        asset_values=asset_values,
        portfolio_values=portfolio_values,
        real_portfolio_values=real_values,
        inflation_index=inflation_index,
    )


def _draw_correlated_log_returns(
    rng: np.random.Generator,
    mu: np.ndarray,
    covariance: np.ndarray,
    simulations: int,
    dt: float,
) -> np.ndarray:
    variances = np.clip(np.diag(covariance), 0.0, None)
    drift = (mu - 0.5 * variances) * dt
    shocks = rng.standard_normal((simulations, len(mu)))
    cholesky = _stable_cholesky(covariance)
    correlated = shocks @ cholesky.T
    return drift + correlated * np.sqrt(dt)


def _stable_cholesky(covariance: np.ndarray) -> np.ndarray:
    covariance = np.array(covariance, dtype=float, copy=True)
    covariance = (covariance + covariance.T) / 2
    if np.allclose(covariance, 0.0):
        return np.zeros_like(covariance)
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        pass

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    clipped = np.clip(eigenvalues, 0.0, None)
    return eigenvectors @ np.diag(np.sqrt(clipped))


def _should_rebalance(frequency: RebalanceFrequency, month: int) -> bool:
    if frequency == "monthly":
        return True
    if frequency == "quarterly":
        return month % 3 == 0
    if frequency == "yearly":
        return month % 12 == 0
    if frequency == "never":
        return False
    raise ValueError(f"Unsupported rebalance frequency: {frequency}")


def _rebalance_active_assets(
    current_values: np.ndarray,
    target_weights: np.ndarray,
    active_assets: np.ndarray,
) -> np.ndarray:
    totals = current_values.sum(axis=1)
    active_weights = target_weights[None, :] * active_assets
    active_weight_totals = active_weights.sum(axis=1)
    rebalanced = np.zeros_like(current_values)
    can_rebalance = active_weight_totals > 0
    rebalanced[can_rebalance] = (
        totals[can_rebalance, None]
        * active_weights[can_rebalance]
        / active_weight_totals[can_rebalance, None]
    )
    return rebalanced


def _validate_multi_asset_inputs(
    start_values: np.ndarray,
    expected_returns: np.ndarray,
    covariance_matrix: np.ndarray,
    months: int,
    simulations: int,
    target_weights: np.ndarray,
    contributions: np.ndarray,
) -> None:
    asset_count = len(start_values)
    if asset_count < 1:
        raise ValueError("At least one asset is required.")
    if np.any(start_values < 0) or start_values.sum() <= 0:
        raise ValueError("start_values must be non-negative with a positive total.")
    if expected_returns.shape != (asset_count,):
        raise ValueError("expected_returns must align with start_values.")
    if covariance_matrix.shape != (asset_count, asset_count):
        raise ValueError("covariance_matrix must be square and asset-aligned.")
    if months < 1 or simulations < 1:
        raise ValueError("months and simulations must be positive.")
    if target_weights.shape != (asset_count,):
        raise ValueError("target_weights must align with start_values.")
    if np.any(target_weights < 0) or not np.isclose(target_weights.sum(), 1.0):
        raise ValueError("target_weights must be non-negative and sum to 1.")
    if contributions.shape != (asset_count,) or np.any(contributions < 0):
        raise ValueError("monthly_contributions must be non-negative and asset-aligned.")

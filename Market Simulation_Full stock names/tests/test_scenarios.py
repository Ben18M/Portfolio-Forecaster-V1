from __future__ import annotations

import numpy as np

from portfolio_forecaster.gbm import simulate_multi_asset_gbm
from portfolio_forecaster.scenarios import get_scenario
from portfolio_forecaster.simulation import max_drawdown_distribution


def test_great_depression_scenario_has_false_recovery_and_deep_drawdown() -> None:
    scenario = get_scenario("great_depression_1929_style")

    result = simulate_multi_asset_gbm(
        start_values=np.array([100.0]),
        expected_returns=np.array([0.0]),
        covariance_matrix=np.zeros((1, 1)),
        months=60,
        simulations=2_000,
        target_weights=np.array([1.0]),
        rebalance_frequency="never",
        scenario=scenario,
        default_inflation=0.02,
        seed=1,
    )

    path = np.median(result.portfolio_values, axis=0)
    drawdown = (path / np.maximum.accumulate(path) - 1).min()
    drawdown_distribution = max_drawdown_distribution(result.portfolio_values)

    assert scenario.period_for_month(7) is not None
    assert path[11] > path[5]
    assert -0.82 <= drawdown <= -0.75
    assert np.percentile(drawdown_distribution, 75) <= -0.65
    assert path[60] > path[42]
    assert np.all(result.portfolio_values >= 0)


def test_great_depression_scenario_uses_deflation_before_reflation() -> None:
    scenario = get_scenario("great_depression_1929_style")

    assert scenario.period_for_month(20).inflation < 0
    assert scenario.period_for_month(35).inflation < 0
    assert scenario.period_for_month(50).inflation > 0

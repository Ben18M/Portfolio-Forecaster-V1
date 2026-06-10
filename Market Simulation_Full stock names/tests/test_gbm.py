from __future__ import annotations

import numpy as np

from portfolio_forecaster.gbm import simulate_multi_asset_gbm, simulate_single_asset_gbm
from portfolio_forecaster.scenarios import get_scenario


def test_single_asset_gbm_shape_and_seed_reproducibility() -> None:
    first = simulate_single_asset_gbm(100, 0.08, 0.20, months=12, simulations=50, seed=7)
    second = simulate_single_asset_gbm(100, 0.08, 0.20, months=12, simulations=50, seed=7)

    assert first.shape == (50, 13)
    np.testing.assert_allclose(first, second)


def test_multi_asset_gbm_tracks_assets_and_contributions() -> None:
    result = simulate_multi_asset_gbm(
        start_values=np.array([600.0, 400.0]),
        expected_returns=np.array([0.0, 0.0]),
        covariance_matrix=np.zeros((2, 2)),
        months=2,
        simulations=3,
        target_weights=np.array([0.6, 0.4]),
        monthly_contributions=np.array([60.0, 40.0]),
        rebalance_frequency="never",
        scenario=get_scenario("normal_market"),
        default_inflation=0.0,
        seed=1,
    )

    assert result.asset_values.shape == (3, 3, 2)
    np.testing.assert_allclose(result.portfolio_values[:, 0], 1000.0)
    np.testing.assert_allclose(result.portfolio_values[:, 1], 1100.0)
    np.testing.assert_allclose(result.portfolio_values[:, 2], 1200.0)
    np.testing.assert_allclose(result.real_portfolio_values, result.portfolio_values)

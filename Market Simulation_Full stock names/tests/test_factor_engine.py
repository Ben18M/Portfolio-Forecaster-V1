from __future__ import annotations

import numpy as np

from portfolio_forecaster.gbm import simulate_multi_asset_gbm
from portfolio_forecaster.profiles import AssetProfile
from portfolio_forecaster.scenarios import get_scenario


def test_1929_factor_engine_treats_cash_as_stable() -> None:
    result = simulate_multi_asset_gbm(
        start_values=np.array([100.0]),
        expected_returns=np.array([0.0]),
        covariance_matrix=np.zeros((1, 1)),
        months=60,
        simulations=1,
        target_weights=np.array([1.0]),
        rebalance_frequency="never",
        scenario=get_scenario("great_depression_1929_style"),
        tickers=("CASH",),
        asset_profiles={"CASH": AssetProfile(asset_class="cash")},
        default_inflation=0.02,
        seed=1,
    )

    assert result.portfolio_values.min() >= 100.0
    assert result.portfolio_values[0, -1] > 100.0


def test_1929_factor_engine_bonds_help_during_deflation() -> None:
    result = simulate_multi_asset_gbm(
        start_values=np.array([100.0]),
        expected_returns=np.array([0.0]),
        covariance_matrix=np.zeros((1, 1)),
        months=42,
        simulations=1,
        target_weights=np.array([1.0]),
        rebalance_frequency="never",
        scenario=get_scenario("great_depression_1929_style"),
        tickers=("BOND",),
        asset_profiles={"BOND": AssetProfile(asset_class="government_bond_long")},
        default_inflation=0.02,
        seed=1,
    )

    assert result.portfolio_values[0, -1] > 100.0


def test_1929_factor_engine_punishes_distressed_banks_more_than_defensive_quality() -> None:
    result = simulate_multi_asset_gbm(
        start_values=np.array([100.0, 100.0]),
        expected_returns=np.array([0.0, 0.0]),
        covariance_matrix=np.zeros((2, 2)),
        months=42,
        simulations=1,
        target_weights=np.array([0.5, 0.5]),
        rebalance_frequency="never",
        scenario=get_scenario("great_depression_1929_style"),
        tickers=("BANK", "STAPLE"),
        asset_profiles={
            "BANK": AssetProfile(
                sector="banks_brokers_lending",
                risk_profile="speculative",
                leverage="distressed",
                profitability="weak",
                valuation="expensive",
                funding_dependence="constant_refinancing",
            ),
            "STAPLE": AssetProfile(
                sector="consumer_staples",
                risk_profile="defensive",
                leverage="low_debt_net_cash",
                profitability="high",
                valuation="cheap",
                funding_dependence="self_funding",
            ),
        },
        default_inflation=0.02,
        seed=1,
    )

    bank_value = result.asset_values[0, -1, 0]
    staple_value = result.asset_values[0, -1, 1]

    assert bank_value < staple_value
    assert bank_value < 20.0
    assert staple_value > 25.0


def test_1929_factor_engine_defaulted_assets_do_not_recover() -> None:
    result = simulate_multi_asset_gbm(
        start_values=np.array([100.0]),
        expected_returns=np.array([0.0]),
        covariance_matrix=np.zeros((1, 1)),
        months=60,
        simulations=1_000,
        target_weights=np.array([1.0]),
        rebalance_frequency="never",
        scenario=get_scenario("great_depression_1929_style"),
        tickers=("DISTRESSED",),
        asset_profiles={
            "DISTRESSED": AssetProfile(
                sector="banks_brokers_lending",
                risk_profile="speculative",
                leverage="distressed",
                profitability="unprofitable",
                valuation="bubble",
                funding_dependence="constant_refinancing",
                bankruptcy_enabled=True,
            )
        },
        default_inflation=0.02,
        seed=123,
    )

    final_values = result.asset_values[:, -1, 0]
    defaulted = final_values == 0

    assert defaulted.any()
    for path in result.asset_values[defaulted, :, 0]:
        first_default_month = int(np.where(path == 0)[0][0])
        assert np.all(path[first_default_month:] == 0)

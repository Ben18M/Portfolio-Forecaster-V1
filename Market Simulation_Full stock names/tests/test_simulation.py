from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_forecaster.config import PortfolioInput
from portfolio_forecaster.simulation import normalize_portfolio, run_forecast


def _price_frame() -> pd.DataFrame:
    dates = pd.date_range("2018-01-01", periods=900, freq="B")
    return pd.DataFrame(
        {
            "AAA": 100 * (1.0004 ** np.arange(len(dates))),
            "BBB": 80 * (1.0002 ** np.arange(len(dates))),
            "SPY": 200 * (1.0003 ** np.arange(len(dates))),
        },
        index=dates,
    )


def test_normalize_portfolio_accepts_weight_input() -> None:
    portfolio = normalize_portfolio(
        PortfolioInput(
            positions={"AAA": 0.6, "BBB": 0.4},
            initial_capital=10_000,
            monthly_contribution=500,
        )
    )

    assert portfolio.input_mode == "weights"
    np.testing.assert_allclose(portfolio.weights, [0.6, 0.4])
    np.testing.assert_allclose(portfolio.monthly_contributions, [300, 200])


def test_normalize_portfolio_accepts_value_input() -> None:
    portfolio = normalize_portfolio(
        PortfolioInput(
            positions={"AAA": 6_000, "BBB": 4_000},
            input_mode="values",
            contribution_allocation={"AAA": 100, "BBB": 50},
        )
    )

    assert portfolio.input_mode == "values"
    assert portfolio.starting_value == 10_000
    assert portfolio.total_monthly_contribution == 150


def test_invalid_weights_raise() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        normalize_portfolio(
            PortfolioInput(
                positions={"AAA": 0.7, "BBB": 0.4},
                input_mode="weights",
                initial_capital=10_000,
            )
        )


def test_run_forecast_returns_required_metrics() -> None:
    config = PortfolioInput(
        positions={"AAA": 0.6, "BBB": 0.4},
        initial_capital=10_000,
        monthly_contribution=100,
        forecast_years=2,
        simulations=100,
        target_value=15_000,
        random_seed=123,
    )

    result = run_forecast(config, _price_frame())

    assert result.paths.portfolio_values.shape == (100, 25)
    assert result.metrics.total_invested == 12_400
    assert result.metrics.median_final_value > 0
    assert result.metrics.probability_of_reaching_target is not None
    assert result.metrics.best_path_index != result.metrics.worst_path_index

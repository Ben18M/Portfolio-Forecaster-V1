from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_forecaster.analytics import (
    analyze_historical_returns,
    cagr,
    expected_shortfall,
    max_drawdown,
    value_at_risk,
)


def test_cagr_and_max_drawdown_are_calculated() -> None:
    dates = pd.date_range("2020-01-01", periods=366, freq="D")
    values = pd.Series(np.linspace(100, 121, len(dates)), index=dates)

    assert cagr(values) > 0.20
    assert max_drawdown(values) == 0.0


def test_var_and_expected_shortfall_are_positive_losses() -> None:
    returns = pd.Series([-0.20, -0.10, -0.02, 0.01, 0.03])

    assert value_at_risk(returns, 0.95) > 0
    assert expected_shortfall(returns, 0.95) > 0


def test_analyze_historical_returns_includes_required_outputs() -> None:
    dates = pd.date_range("2020-01-01", periods=300, freq="B")
    prices = pd.DataFrame(
        {
            "AAA": np.linspace(100, 140, len(dates)),
            "BBB": np.linspace(50, 65, len(dates)),
            "SPY": np.linspace(200, 260, len(dates)),
        },
        index=dates,
    )

    result = analyze_historical_returns(prices, {"AAA": 0.6, "BBB": 0.4}, benchmark="SPY")

    assert "sharpe_ratio" in result.portfolio_metrics
    assert "sortino_ratio" in result.portfolio_metrics
    assert result.correlation_matrix.shape == (3, 3)
    assert result.covariance_matrix.shape == (3, 3)
    assert "AAA" in result.beta_vs_benchmark

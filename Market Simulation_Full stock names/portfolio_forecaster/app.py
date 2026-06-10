"""Streamlit dashboard for portfolio forecasts."""

from __future__ import annotations

import json
from dataclasses import asdict

import pandas as pd
import streamlit as st

from portfolio_forecaster.config import PortfolioInput
from portfolio_forecaster.data import MarketDataError, download_adjusted_close
from portfolio_forecaster.scenarios import built_in_scenarios
from portfolio_forecaster.simulation import run_forecast
from portfolio_forecaster.taxes import TaxConfig
from portfolio_forecaster.visualization import (
    correlation_heatmap,
    drawdown_chart,
    final_value_histogram,
    nominal_vs_real_figure,
    percentile_bands_figure,
    simulated_paths_figure,
)


def main() -> None:
    st.set_page_config(page_title="Portfolio Forecaster", layout="wide")
    st.title("Portfolio Forecaster")

    with st.sidebar:
        tickers_text = st.text_input("Tickers", "AAPL, MSFT, SPY")
        tickers = [ticker.strip().upper() for ticker in tickers_text.split(",") if ticker.strip()]
        input_mode = st.radio("Portfolio input", ["weights", "values"], horizontal=True)
        initial_capital = st.number_input("Initial capital", min_value=0.0, value=10_000.0, step=500.0)
        monthly_contribution = st.number_input("Monthly contribution", min_value=0.0, value=500.0, step=50.0)
        forecast_years = st.slider("Forecast horizon (years)", 1, 40, 10)
        simulations = st.slider("Simulations", 100, 20_000, 2_000, step=100)
        rebalance = st.selectbox("Rebalance", ["monthly", "quarterly", "yearly", "never"])
        scenarios = built_in_scenarios()
        scenario_name = st.selectbox("Scenario", sorted(scenarios))
        st.caption(scenarios[scenario_name].description)
        target_value = st.number_input("Target value", min_value=0.0, value=250_000.0, step=5_000.0)
        start_date = st.date_input("History start date", pd.Timestamp("2010-01-01"))
        end_date = st.date_input("History end date", value=None)
        benchmark = st.text_input("Benchmark", "SPY").strip().upper() or "SPY"
        use_inflation = st.toggle("Inflation adjustment", value=True)
        inflation_rate = st.number_input("Inflation rate", min_value=0.0, value=0.02, step=0.005, format="%.3f")
        apply_tax = st.toggle("German tax adjustment", value=False)
        church_tax_rate = st.number_input("Church tax rate", min_value=0.0, max_value=0.09, value=0.0, step=0.01)
        custom_scenario_text = st.text_area("Custom scenario JSON", height=120)
        run_button = st.button("Run forecast", type="primary")

    if not tickers:
        st.warning("Enter at least one ticker.")
        return

    default_position_value = 1 / len(tickers) if input_mode == "weights" else initial_capital / len(tickers)
    position_rows = []
    st.subheader("Portfolio positions")
    position_columns = st.columns(min(len(tickers), 4))
    for index, ticker in enumerate(tickers):
        with position_columns[index % len(position_columns)]:
            value = st.number_input(
                ticker,
                min_value=0.0,
                value=float(default_position_value),
                step=0.01 if input_mode == "weights" else 100.0,
                key=f"position_{ticker}",
            )
            position_rows.append((ticker, value))

    allocation_mode = st.radio(
        "Contribution allocation",
        ["portfolio weights", "per asset amounts"],
        horizontal=True,
    )
    contribution_allocation = None
    if allocation_mode == "per asset amounts":
        contribution_allocation = {}
        st.subheader("Monthly contributions by asset")
        contribution_columns = st.columns(min(len(tickers), 4))
        for index, ticker in enumerate(tickers):
            with contribution_columns[index % len(contribution_columns)]:
                contribution_allocation[ticker] = st.number_input(
                    f"{ticker} contribution",
                    min_value=0.0,
                    value=monthly_contribution / len(tickers),
                    step=25.0,
                    key=f"contribution_{ticker}",
                )

    if not run_button:
        return

    custom_scenario = None
    if custom_scenario_text.strip():
        try:
            custom_scenario = json.loads(custom_scenario_text)
        except json.JSONDecodeError as exc:
            st.error(f"Invalid custom scenario JSON: {exc}")
            return

    config = PortfolioInput(
        positions=dict(position_rows),
        initial_capital=initial_capital if input_mode == "weights" else None,
        input_mode=input_mode,
        monthly_contribution=monthly_contribution,
        contribution_allocation=contribution_allocation,
        forecast_years=forecast_years,
        simulations=simulations,
        rebalance_frequency=rebalance,
        target_value=target_value if target_value > 0 else None,
        benchmark=benchmark,
        inflation_rate=inflation_rate if use_inflation else 0.0,
        scenario_name=scenario_name,
        custom_scenario=custom_scenario,
        apply_taxes=apply_tax,
    )
    tax_config = TaxConfig(enabled=apply_tax, church_tax_rate=church_tax_rate)

    with st.spinner("Downloading market data and running simulations..."):
        try:
            tickers_to_download = sorted(set(tickers) | {benchmark})
            prices = download_adjusted_close(
                tickers_to_download,
                str(start_date),
                str(end_date) if end_date else None,
            )
            result = run_forecast(config, prices, tax_config=tax_config)
        except (MarketDataError, ValueError) as exc:
            st.error(str(exc))
            return

    metrics = asdict(result.metrics)
    st.subheader("Forecast metrics")
    cols = st.columns(4)
    cols[0].metric("Median final", _money(metrics["median_final_value"]))
    cols[1].metric("Mean final", _money(metrics["mean_final_value"]))
    cols[2].metric("Probability of loss", _percent(metrics["probability_of_loss"]))
    cols[3].metric("Expected ROI", _percent(metrics["expected_roi"]))

    cols = st.columns(4)
    cols[0].metric("5th percentile", _money(metrics["percentile_5"]))
    cols[1].metric("95th percentile", _money(metrics["percentile_95"]))
    cols[2].metric("Real ROI", _percent(metrics["real_roi"]))
    cols[3].metric(
        "Target probability",
        "n/a"
        if metrics["probability_of_reaching_target"] is None
        else _percent(metrics["probability_of_reaching_target"]),
    )

    if result.tax_summary:
        st.subheader("Tax adjustment")
        tax_cols = st.columns(4)
        tax_cols[0].metric("Median tax", _money(result.tax_summary.median_tax))
        tax_cols[1].metric("Mean tax", _money(result.tax_summary.mean_tax))
        tax_cols[2].metric("Median after tax", _money(result.tax_summary.median_after_tax_final_value))
        tax_cols[3].metric("Mean after tax", _money(result.tax_summary.mean_after_tax_final_value))

    st.subheader("Charts")
    st.plotly_chart(percentile_bands_figure(result.paths.portfolio_values), use_container_width=True)
    chart_cols = st.columns(2)
    chart_cols[0].plotly_chart(
        simulated_paths_figure(result.paths.portfolio_values),
        use_container_width=True,
    )
    chart_cols[1].plotly_chart(
        final_value_histogram(result.paths.portfolio_values[:, -1]),
        use_container_width=True,
    )
    chart_cols = st.columns(2)
    chart_cols[0].plotly_chart(
        drawdown_chart(result.paths.portfolio_values, result.metrics.worst_path_index),
        use_container_width=True,
    )
    chart_cols[1].plotly_chart(
        nominal_vs_real_figure(result.paths.portfolio_values, result.paths.real_portfolio_values),
        use_container_width=True,
    )
    st.plotly_chart(correlation_heatmap(result.analytics.correlation_matrix), use_container_width=True)

    st.subheader("Historical analytics")
    st.dataframe(result.analytics.asset_metrics.style.format("{:.4f}"), use_container_width=True)
    st.dataframe(result.analytics.correlation_matrix.style.format("{:.2f}"), use_container_width=True)


def _money(value: float) -> str:
    return f"{value:,.2f}"


def _percent(value: float) -> str:
    return f"{value * 100:,.2f}%"


if __name__ == "__main__":
    main()

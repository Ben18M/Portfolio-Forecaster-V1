"""Streamlit dashboard that accepts ISINs instead of Yahoo tickers."""

from __future__ import annotations

import json
from dataclasses import asdict

import pandas as pd
import streamlit as st

from portfolio_forecaster.config import PortfolioInput
from portfolio_forecaster.data import MarketDataError, download_adjusted_close
from portfolio_forecaster.isin import (
    ISINResolutionError,
    is_valid_isin,
    parse_isin_list,
    resolve_isin_positions,
    resolved_table_rows,
)
from portfolio_forecaster.profiles import (
    ASSET_CLASS_OPTIONS,
    FUNDING_DEPENDENCE_OPTIONS,
    LEVERAGE_OPTIONS,
    PROFITABILITY_OPTIONS,
    RISK_PROFILE_OPTIONS,
    SECTOR_OPTIONS,
    TRADE_EXPOSURE_OPTIONS,
    VALUATION_OPTIONS,
    AssetProfile,
)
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
    st.set_page_config(page_title="Alternative Portfolio Forecaster - ISIN", layout="wide")
    st.title("Alternative Portfolio Forecaster - Factor-Aware ISIN Engine")

    with st.sidebar:
        isins_text = st.text_area(
            "ISINs",
            "US0378331005, US5949181045, US78462F1030",
            height=80,
        )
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
        benchmark = st.text_input("Benchmark ticker", "SPY").strip().upper() or "SPY"
        use_inflation = st.toggle("Inflation adjustment", value=True)
        inflation_rate = st.number_input("Inflation rate", min_value=0.0, value=0.02, step=0.005, format="%.3f")
        apply_tax = st.toggle("German tax adjustment", value=False)
        church_tax_rate = st.number_input("Church tax rate", min_value=0.0, max_value=0.09, value=0.0, step=0.01)
        isin_map_text = st.text_area("Optional ISIN to Yahoo ticker overrides JSON", height=90)
        custom_scenario_text = st.text_area("Custom scenario JSON", height=120)
        run_button = st.button("Run ISIN forecast", type="primary")

    try:
        isins = parse_isin_list(isins_text)
    except ISINResolutionError as exc:
        st.warning(str(exc))
        return

    invalid_isins = [isin for isin in isins if not is_valid_isin(isin)]
    if invalid_isins:
        st.warning(f"Invalid ISINs: {', '.join(invalid_isins)}")
        return

    default_position_value = 1 / len(isins) if input_mode == "weights" else initial_capital / len(isins)
    position_rows = []
    st.subheader("Portfolio positions by ISIN")
    position_columns = st.columns(min(len(isins), 4))
    for index, isin in enumerate(isins):
        with position_columns[index % len(position_columns)]:
            value = st.number_input(
                isin,
                min_value=0.0,
                value=float(default_position_value),
                step=0.01 if input_mode == "weights" else 100.0,
                key=f"position_{isin}",
            )
            position_rows.append((isin, value))

    isin_profiles = _profile_inputs(isins)

    allocation_mode = st.radio(
        "Contribution allocation",
        ["portfolio weights", "per ISIN amounts"],
        horizontal=True,
    )
    contribution_allocation = None
    if allocation_mode == "per ISIN amounts":
        contribution_allocation = {}
        st.subheader("Monthly contributions by ISIN")
        contribution_columns = st.columns(min(len(isins), 4))
        for index, isin in enumerate(isins):
            with contribution_columns[index % len(contribution_columns)]:
                contribution_allocation[isin] = st.number_input(
                    f"{isin} contribution",
                    min_value=0.0,
                    value=monthly_contribution / len(isins),
                    step=25.0,
                    key=f"contribution_{isin}",
                )

    if not run_button:
        return

    overrides = None
    if isin_map_text.strip():
        try:
            overrides = json.loads(isin_map_text)
        except json.JSONDecodeError as exc:
            st.error(f"Invalid ISIN override JSON: {exc}")
            return

    custom_scenario = None
    if custom_scenario_text.strip():
        try:
            custom_scenario = json.loads(custom_scenario_text)
        except json.JSONDecodeError as exc:
            st.error(f"Invalid custom scenario JSON: {exc}")
            return

    with st.spinner("Resolving ISINs, downloading market data, and running simulations..."):
        try:
            positions, resolved = resolve_isin_positions(dict(position_rows), overrides)
            asset_profiles = _profiles_by_ticker(resolved, isin_profiles)
            ticker_contributions = None
            if contribution_allocation is not None:
                ticker_contributions, contribution_resolved = resolve_isin_positions(
                    contribution_allocation,
                    overrides,
                )
                resolved.extend(contribution_resolved)

            config = PortfolioInput(
                positions=positions,
                initial_capital=initial_capital if input_mode == "weights" else None,
                input_mode=input_mode,
                monthly_contribution=monthly_contribution,
                contribution_allocation=ticker_contributions,
                forecast_years=forecast_years,
                simulations=simulations,
                rebalance_frequency=rebalance,
                target_value=target_value if target_value > 0 else None,
                benchmark=benchmark,
                inflation_rate=inflation_rate if use_inflation else 0.0,
                scenario_name=scenario_name,
                custom_scenario=custom_scenario,
                asset_profiles=asset_profiles,
                apply_taxes=apply_tax,
            )
            tax_config = TaxConfig(enabled=apply_tax, church_tax_rate=church_tax_rate)
            tickers_to_download = sorted(set(config.positions) | {benchmark})
            prices = download_adjusted_close(
                tickers_to_download,
                str(start_date),
                str(end_date) if end_date else None,
            )
            result = run_forecast(config, prices, tax_config=tax_config)
        except (ISINResolutionError, MarketDataError, ValueError) as exc:
            st.error(str(exc))
            return

    st.subheader("ISIN resolution")
    st.dataframe(pd.DataFrame(resolved_table_rows(_unique_resolved(resolved))), use_container_width=True)

    metrics = asdict(result.metrics)
    st.subheader("Forecast metrics")
    cols = st.columns(4)
    cols[0].metric("Total invested", _money(metrics["total_invested"]))
    cols[1].metric("Median final", _money(metrics["median_final_value"]))
    cols[2].metric("Mean final", _money(metrics["mean_final_value"]))
    cols[3].metric("Expected ROI", _percent(metrics["expected_roi"]))

    cols = st.columns(4)
    cols[0].metric("Probability of loss", _percent(metrics["probability_of_loss"]))
    cols[1].metric("5th percentile", _money(metrics["percentile_5"]))
    cols[2].metric("95th percentile", _money(metrics["percentile_95"]))
    cols[3].metric(
        "Target probability",
        "n/a"
        if metrics["probability_of_reaching_target"] is None
        else _percent(metrics["probability_of_reaching_target"]),
    )

    cols = st.columns(4)
    cols[0].metric("Real ROI", _percent(metrics["real_roi"]))
    cols[1].metric("Median max drawdown", _percent(metrics["median_max_drawdown"]))
    cols[2].metric("Worst max drawdown", _percent(metrics["worst_max_drawdown"]))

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


def _unique_resolved(items):
    seen = set()
    unique = []
    for item in items:
        key = (item.isin, item.ticker)
        if key not in seen:
            unique.append(item)
            seen.add(key)
    return unique


def _profile_inputs(isins: list[str]) -> dict[str, AssetProfile]:
    st.subheader("Asset scenario profiles")
    st.caption(
        "These profiles only affect factor-aware stress scenarios such as "
        "great_depression_1929_style. Leave defaults for broad equity-like assets."
    )
    profiles: dict[str, AssetProfile] = {}
    with st.expander("Advanced per-ISIN classifications", expanded=False):
        for isin in isins:
            st.markdown(f"**{isin}**")
            first_row = st.columns(4)
            second_row = st.columns(4)
            asset_class = first_row[0].selectbox(
                "Asset class",
                ASSET_CLASS_OPTIONS,
                key=f"profile_asset_class_{isin}",
            )
            sector = first_row[1].selectbox(
                "Sector",
                SECTOR_OPTIONS,
                key=f"profile_sector_{isin}",
            )
            risk_profile = first_row[2].selectbox(
                "Risk profile",
                RISK_PROFILE_OPTIONS,
                index=RISK_PROFILE_OPTIONS.index("normal"),
                key=f"profile_risk_{isin}",
            )
            leverage = first_row[3].selectbox(
                "Leverage",
                LEVERAGE_OPTIONS,
                index=LEVERAGE_OPTIONS.index("moderate"),
                key=f"profile_leverage_{isin}",
            )
            profitability = second_row[0].selectbox(
                "Profitability",
                PROFITABILITY_OPTIONS,
                index=PROFITABILITY_OPTIONS.index("normal"),
                key=f"profile_profitability_{isin}",
            )
            valuation = second_row[1].selectbox(
                "Valuation",
                VALUATION_OPTIONS,
                index=VALUATION_OPTIONS.index("fair"),
                key=f"profile_valuation_{isin}",
            )
            trade_exposure = second_row[2].selectbox(
                "Trade exposure",
                TRADE_EXPOSURE_OPTIONS,
                index=TRADE_EXPOSURE_OPTIONS.index("medium"),
                key=f"profile_trade_{isin}",
            )
            funding_dependence = second_row[3].selectbox(
                "Funding dependence",
                FUNDING_DEPENDENCE_OPTIONS,
                index=FUNDING_DEPENDENCE_OPTIONS.index("normal"),
                key=f"profile_funding_{isin}",
            )
            bankruptcy_enabled = st.checkbox(
                "Allow default/bankruptcy events for this holding",
                value=False,
                key=f"profile_bankruptcy_{isin}",
            )
            profiles[isin] = AssetProfile(
                asset_class=asset_class,
                sector=sector,
                risk_profile=risk_profile,
                leverage=leverage,
                profitability=profitability,
                valuation=valuation,
                trade_exposure=trade_exposure,
                funding_dependence=funding_dependence,
                bankruptcy_enabled=bankruptcy_enabled,
            )
    return profiles


def _profiles_by_ticker(resolved, isin_profiles: dict[str, AssetProfile]) -> dict[str, AssetProfile]:
    profiles: dict[str, AssetProfile] = {}
    for instrument in resolved:
        profile = isin_profiles.get(instrument.isin)
        if profile is not None:
            profiles[instrument.ticker] = profile
    return profiles


def _money(value: float) -> str:
    return f"{value:,.2f}"


def _percent(value: float) -> str:
    return f"{value * 100:,.2f}%"


if __name__ == "__main__":
    main()

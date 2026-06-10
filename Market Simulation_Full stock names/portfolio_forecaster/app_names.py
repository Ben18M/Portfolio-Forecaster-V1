"""Streamlit dashboard with Yahoo Finance search by ordinary instrument name."""

from __future__ import annotations

import json
from dataclasses import asdict

import pandas as pd
import streamlit as st

from portfolio_forecaster.config import PortfolioInput
from portfolio_forecaster.data import MarketDataError, download_adjusted_close
from portfolio_forecaster.instrument_search import (
    InstrumentSearchError,
    InstrumentSearchResult,
    instrument_table_rows,
    lookup_isin,
    parse_instrument_queries,
    search_instruments,
    suggest_asset_profile,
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


@st.cache_data(ttl=3_600, show_spinner=False)
def _cached_search(query: str) -> tuple[InstrumentSearchResult, ...]:
    return search_instruments(query)


@st.cache_data(ttl=86_400, show_spinner=False)
def _cached_isin(symbol: str) -> str:
    return lookup_isin(symbol)


def main() -> None:
    st.set_page_config(page_title="Portfolio Forecaster - Search by Name", layout="wide")
    st.title("Alternative Portfolio Forecaster - Search by Name")

    with st.sidebar:
        names_text = st.text_area(
            "Stocks, ETFs, bonds, or funds",
            "Apple\nAmazon\nVanguard S&P 500 ETF",
            height=110,
            help="Enter one ordinary name per line. Ticker symbols also work.",
        )
        input_mode = st.radio("Portfolio input", ["weights", "values"], horizontal=True)
        initial_capital = st.number_input(
            "Initial capital",
            min_value=0.0,
            value=10_000.0,
            step=500.0,
        )
        monthly_contribution = st.number_input(
            "Monthly contribution",
            min_value=0.0,
            value=500.0,
            step=50.0,
        )
        forecast_years = st.slider("Forecast horizon (years)", 1, 40, 10)
        simulations = st.slider("Simulations", 100, 20_000, 2_000, step=100)
        rebalance = st.selectbox("Rebalance", ["monthly", "quarterly", "yearly", "never"])
        scenarios = built_in_scenarios()
        scenario_options = sorted(scenarios)
        scenario_name = st.selectbox(
            "Scenario",
            scenario_options,
            index=scenario_options.index("normal_market"),
        )
        st.caption(scenarios[scenario_name].description)
        target_value = st.number_input(
            "Target value",
            min_value=0.0,
            value=250_000.0,
            step=5_000.0,
        )
        start_date = st.date_input("History start date", pd.Timestamp("2010-01-01"))
        end_date = st.date_input("History end date", value=None)
        benchmark = st.text_input("Benchmark ticker", "SPY").strip().upper() or "SPY"
        use_inflation = st.toggle("Inflation adjustment", value=True)
        inflation_rate = st.number_input(
            "Inflation rate",
            min_value=0.0,
            value=0.02,
            step=0.005,
            format="%.3f",
        )
        apply_tax = st.toggle("German tax adjustment", value=False)
        church_tax_rate = st.number_input(
            "Church tax rate",
            min_value=0.0,
            max_value=0.09,
            value=0.0,
            step=0.01,
        )
        custom_scenario_text = st.text_area("Custom scenario JSON", height=120)
        run_button = st.button("Run forecast", type="primary")

    try:
        queries = parse_instrument_queries(names_text)
    except InstrumentSearchError as exc:
        st.warning(str(exc))
        return

    st.subheader("Choose the matching investments")
    st.caption(
        "Yahoo may list the same investment on several exchanges. "
        "Choose the listing you actually own."
    )
    selected: list[InstrumentSearchResult] = []
    search_columns = st.columns(min(len(queries), 3))
    for index, query in enumerate(queries):
        with search_columns[index % len(search_columns)]:
            try:
                with st.spinner(f"Searching for {query}..."):
                    results = _cached_search(query)
            except (InstrumentSearchError, MarketDataError) as exc:
                st.error(str(exc))
                continue
            selected_index = st.selectbox(
                f"Match for {query}",
                options=range(len(results)),
                format_func=lambda option, matches=results: matches[option].display_label,
                key=f"search_match_{index}_{query.casefold()}",
            )
            selected.append(results[selected_index])

    if len(selected) != len(queries):
        return

    instruments = _unique_instruments(selected)
    if len(instruments) < len(selected):
        st.info("Duplicate Yahoo tickers were combined into one portfolio holding.")

    with st.spinner("Looking up ISINs for the selected investments..."):
        isins = {instrument.symbol: _cached_isin(instrument.symbol) for instrument in instruments}
    st.dataframe(
        pd.DataFrame(instrument_table_rows(instruments, isins)),
        use_container_width=True,
        hide_index=True,
    )

    default_position_value = (
        1 / len(instruments)
        if input_mode == "weights"
        else initial_capital / len(instruments)
    )
    position_rows: list[tuple[str, float]] = []
    st.subheader("Portfolio positions")
    position_columns = st.columns(min(len(instruments), 4))
    for index, instrument in enumerate(instruments):
        with position_columns[index % len(position_columns)]:
            value = st.number_input(
                f"{instrument.name} ({instrument.symbol})",
                min_value=0.0,
                value=float(default_position_value),
                step=0.01 if input_mode == "weights" else 100.0,
                key=f"position_{instrument.symbol}",
            )
            position_rows.append((instrument.symbol, value))

    asset_profiles = _profile_inputs(instruments)

    allocation_mode = st.radio(
        "Contribution allocation",
        ["portfolio weights", "per asset amounts"],
        horizontal=True,
    )
    contribution_allocation = None
    if allocation_mode == "per asset amounts":
        contribution_allocation = {}
        st.subheader("Monthly contributions by asset")
        contribution_columns = st.columns(min(len(instruments), 4))
        for index, instrument in enumerate(instruments):
            with contribution_columns[index % len(contribution_columns)]:
                contribution_allocation[instrument.symbol] = st.number_input(
                    f"{instrument.name} contribution",
                    min_value=0.0,
                    value=monthly_contribution / len(instruments),
                    step=25.0,
                    key=f"contribution_{instrument.symbol}",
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
        asset_profiles=asset_profiles,
        apply_taxes=apply_tax,
    )
    tax_config = TaxConfig(enabled=apply_tax, church_tax_rate=church_tax_rate)

    with st.spinner("Downloading market data and running simulations..."):
        try:
            tickers_to_download = sorted(set(config.positions) | {benchmark})
            prices = download_adjusted_close(
                tickers_to_download,
                str(start_date),
                str(end_date) if end_date else None,
            )
            result = run_forecast(config, prices, tax_config=tax_config)
        except (MarketDataError, ValueError) as exc:
            st.error(str(exc))
            st.info(
                "Try selecting a different Yahoo match above, choosing the primary "
                "exchange listing, or moving the history start date later for a "
                "newer ETF or fund."
            )
            return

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
        tax_cols[2].metric(
            "Median after tax",
            _money(result.tax_summary.median_after_tax_final_value),
        )
        tax_cols[3].metric(
            "Mean after tax",
            _money(result.tax_summary.mean_after_tax_final_value),
        )

    st.subheader("Charts")
    st.plotly_chart(
        percentile_bands_figure(result.paths.portfolio_values),
        use_container_width=True,
    )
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
        nominal_vs_real_figure(
            result.paths.portfolio_values,
            result.paths.real_portfolio_values,
        ),
        use_container_width=True,
    )
    st.plotly_chart(
        correlation_heatmap(result.analytics.correlation_matrix),
        use_container_width=True,
    )

    st.subheader("Historical analytics")
    st.dataframe(
        result.analytics.asset_metrics.style.format("{:.4f}"),
        use_container_width=True,
    )
    st.dataframe(
        result.analytics.correlation_matrix.style.format("{:.2f}"),
        use_container_width=True,
    )


def _unique_instruments(
    instruments: list[InstrumentSearchResult],
) -> list[InstrumentSearchResult]:
    seen: set[str] = set()
    unique: list[InstrumentSearchResult] = []
    for instrument in instruments:
        if instrument.symbol not in seen:
            unique.append(instrument)
            seen.add(instrument.symbol)
    return unique


def _profile_inputs(
    instruments: list[InstrumentSearchResult],
) -> dict[str, AssetProfile]:
    st.subheader("Asset scenario profiles")
    st.caption(
        "The search result suggests a starting classification. These profiles "
        "matter most in factor-aware stress scenarios such as "
        "great_depression_1929_style."
    )
    profiles: dict[str, AssetProfile] = {}
    with st.expander("Advanced per-asset classifications", expanded=False):
        for instrument in instruments:
            suggestion = suggest_asset_profile(instrument)
            st.markdown(f"**{instrument.name} ({instrument.symbol})**")
            first_row = st.columns(4)
            second_row = st.columns(4)
            asset_class = first_row[0].selectbox(
                "Asset class",
                ASSET_CLASS_OPTIONS,
                index=ASSET_CLASS_OPTIONS.index(suggestion.asset_class),
                key=f"profile_asset_class_{instrument.symbol}",
            )
            sector = first_row[1].selectbox(
                "Sector",
                SECTOR_OPTIONS,
                index=SECTOR_OPTIONS.index(suggestion.sector),
                key=f"profile_sector_{instrument.symbol}",
            )
            risk_profile = first_row[2].selectbox(
                "Risk profile",
                RISK_PROFILE_OPTIONS,
                index=RISK_PROFILE_OPTIONS.index(suggestion.risk_profile),
                key=f"profile_risk_{instrument.symbol}",
            )
            leverage = first_row[3].selectbox(
                "Leverage",
                LEVERAGE_OPTIONS,
                index=LEVERAGE_OPTIONS.index(suggestion.leverage),
                key=f"profile_leverage_{instrument.symbol}",
            )
            profitability = second_row[0].selectbox(
                "Profitability",
                PROFITABILITY_OPTIONS,
                index=PROFITABILITY_OPTIONS.index(suggestion.profitability),
                key=f"profile_profitability_{instrument.symbol}",
            )
            valuation = second_row[1].selectbox(
                "Valuation",
                VALUATION_OPTIONS,
                index=VALUATION_OPTIONS.index(suggestion.valuation),
                key=f"profile_valuation_{instrument.symbol}",
            )
            trade_exposure = second_row[2].selectbox(
                "Trade exposure",
                TRADE_EXPOSURE_OPTIONS,
                index=TRADE_EXPOSURE_OPTIONS.index(suggestion.trade_exposure),
                key=f"profile_trade_{instrument.symbol}",
            )
            funding_dependence = second_row[3].selectbox(
                "Funding dependence",
                FUNDING_DEPENDENCE_OPTIONS,
                index=FUNDING_DEPENDENCE_OPTIONS.index(suggestion.funding_dependence),
                key=f"profile_funding_{instrument.symbol}",
            )
            bankruptcy_enabled = st.checkbox(
                "Allow default/bankruptcy events for this holding",
                value=suggestion.bankruptcy_enabled,
                key=f"profile_bankruptcy_{instrument.symbol}",
            )
            profiles[instrument.symbol] = AssetProfile(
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


def _money(value: float) -> str:
    return f"{value:,.2f}"


def _percent(value: float) -> str:
    return f"{value * 100:,.2f}%"


if __name__ == "__main__":
    main()

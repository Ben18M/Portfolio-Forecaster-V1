"""ISIN-based command-line interface for portfolio forecasts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from portfolio_forecaster.cli import (
    _load_json_arg,
    _print_result,
    _result_to_jsonable,
    _save_charts,
)
from portfolio_forecaster.config import PortfolioInput
from portfolio_forecaster.data import MarketDataError, download_adjusted_close
from portfolio_forecaster.isin import (
    ISINResolutionError,
    parse_isin_list,
    resolve_isin_positions,
    resolved_table_rows,
)
from portfolio_forecaster.profiles import asset_profiles_from_dict
from portfolio_forecaster.scenarios import built_in_scenarios
from portfolio_forecaster.simulation import run_forecast
from portfolio_forecaster.taxes import TaxConfig


def main() -> None:
    """CLI entry point for the ISIN version."""

    args = parse_args()
    overrides = _load_json_arg(args.isin_map, "ISIN map")

    isin_positions = _load_json_arg(args.isin_positions, "ISIN positions")
    if isin_positions is None:
        if not args.isins:
            raise SystemExit("Provide --isin-positions JSON or --isins for equal weights.")
        isins = parse_isin_list(args.isins)
        isin_positions = {isin: 1 / len(isins) for isin in isins}
        input_mode = "weights"
    else:
        input_mode = args.input_mode

    isin_contribution_allocation = _load_json_arg(
        args.contribution_allocation,
        "contribution allocation",
    )
    raw_asset_profiles = _load_json_arg(args.asset_profiles, "asset profiles")
    custom_scenario = _load_json_arg(args.custom_scenario, "custom scenario")

    try:
        positions, resolved = resolve_isin_positions(isin_positions, overrides)
        asset_profiles = _resolve_profile_keys(raw_asset_profiles, resolved)
        contribution_allocation = None
        if isin_contribution_allocation is not None:
            contribution_allocation, contribution_resolved = resolve_isin_positions(
                isin_contribution_allocation,
                overrides,
            )
            resolved.extend(contribution_resolved)

        config = PortfolioInput(
            positions=positions,
            initial_capital=args.initial_capital,
            input_mode=input_mode,
            monthly_contribution=args.monthly_contribution,
            contribution_allocation=contribution_allocation,
            forecast_years=args.forecast_years,
            simulations=args.simulations,
            rebalance_frequency=args.rebalance_frequency,
            target_value=args.target_value,
            benchmark=args.benchmark.upper(),
            risk_free_rate=args.risk_free_rate,
            inflation_rate=args.inflation_rate if args.use_inflation else 0.0,
            random_seed=args.seed,
            scenario_name=args.scenario,
            custom_scenario=custom_scenario,
            asset_profiles=asset_profiles,
            apply_taxes=args.tax,
        )
        tax_config = TaxConfig(
            enabled=args.tax,
            church_tax_rate=args.church_tax_rate,
            annual_savers_allowance=args.annual_savers_allowance,
        )
        tickers_to_download = sorted(set(config.positions) | {config.benchmark})
        prices = download_adjusted_close(tickers_to_download, args.start_date, args.end_date)
        result = run_forecast(config, prices, tax_config=tax_config)
    except (ISINResolutionError, MarketDataError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print()
    print("ISIN resolution")
    print(pd.DataFrame(resolved_table_rows(_unique_resolved(resolved))).to_string(index=False))
    _print_result(result)

    if args.output_json:
        import json

        payload = _result_to_jsonable(result)
        payload["isin_resolution"] = resolved_table_rows(_unique_resolved(resolved))
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.charts_dir:
        _save_charts(result, args.charts_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ISIN-based Monte Carlo portfolio forecasting tool.")
    parser.add_argument("--isin-positions", help="JSON dict or @file. ISIN weights or current values.")
    parser.add_argument("--isins", help="Comma/newline/semicolon separated ISINs for equal weights.")
    parser.add_argument("--isin-map", help="Optional JSON dict or @file mapping ISIN to Yahoo ticker.")
    parser.add_argument("--input-mode", choices=["auto", "weights", "values"], default="auto")
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--monthly-contribution", type=float, default=0.0)
    parser.add_argument("--contribution-allocation", help="JSON dict or @file. ISIN weights or monthly amounts.")
    parser.add_argument("--asset-profiles", help="Optional JSON dict or @file keyed by ISIN or Yahoo ticker.")
    parser.add_argument("--forecast-years", type=int, default=10)
    parser.add_argument("--simulations", type=int, default=1_000)
    parser.add_argument(
        "--rebalance-frequency",
        choices=["monthly", "quarterly", "yearly", "never"],
        default="monthly",
    )
    parser.add_argument("--target-value", type=float)
    parser.add_argument("--start-date", default="2010-01-01")
    parser.add_argument("--end-date")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--risk-free-rate", type=float, default=0.02)
    parser.add_argument("--inflation-rate", type=float, default=0.02)
    parser.add_argument("--no-inflation", dest="use_inflation", action="store_false")
    parser.set_defaults(use_inflation=True)
    parser.add_argument("--scenario", choices=sorted(built_in_scenarios()), default="normal_market")
    parser.add_argument("--custom-scenario", help="JSON dict or @file. Overrides --scenario when provided.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tax", action="store_true", help="Apply simplified German capital gains tax.")
    parser.add_argument("--church-tax-rate", type=float, default=0.0)
    parser.add_argument("--annual-savers-allowance", type=float, default=1_000.0)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--charts-dir", type=Path, help="Save Plotly charts as HTML files.")
    return parser.parse_args()


def _unique_resolved(items):
    seen = set()
    unique = []
    for item in items:
        key = (item.isin, item.ticker)
        if key not in seen:
            unique.append(item)
            seen.add(key)
    return unique


def _resolve_profile_keys(raw_profiles, resolved):
    profiles = asset_profiles_from_dict(raw_profiles)
    if not profiles:
        return {}

    by_ticker = {}
    for instrument in resolved:
        profile = profiles.get(instrument.ticker) or profiles.get(instrument.isin)
        if profile is not None:
            by_ticker[instrument.ticker] = profile
    for key, profile in profiles.items():
        by_ticker.setdefault(key, profile)
    return by_ticker


if __name__ == "__main__":
    main()

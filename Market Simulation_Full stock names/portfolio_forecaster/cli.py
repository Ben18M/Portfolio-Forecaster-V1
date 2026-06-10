"""Command-line interface for portfolio forecasts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from portfolio_forecaster.config import PortfolioInput
from portfolio_forecaster.data import MarketDataError, download_adjusted_close
from portfolio_forecaster.scenarios import built_in_scenarios
from portfolio_forecaster.simulation import ForecastResult, run_forecast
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
    """CLI entry point."""

    args = parse_args()
    positions = _load_json_arg(args.positions, "positions")
    if positions is None:
        if not args.tickers:
            raise SystemExit("Provide --positions JSON or --tickers for equal weights.")
        tickers = [ticker.strip().upper() for ticker in args.tickers.split(",") if ticker.strip()]
        positions = {ticker: 1 / len(tickers) for ticker in tickers}
        input_mode = "weights"
    else:
        input_mode = args.input_mode

    contribution_allocation = _load_json_arg(
        args.contribution_allocation,
        "contribution allocation",
    )
    custom_scenario = _load_json_arg(args.custom_scenario, "custom scenario")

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
        apply_taxes=args.tax,
    )
    tax_config = TaxConfig(
        enabled=args.tax,
        church_tax_rate=args.church_tax_rate,
        annual_savers_allowance=args.annual_savers_allowance,
    )

    tickers_to_download = sorted(set(config.positions) | {config.benchmark})
    try:
        prices = download_adjusted_close(tickers_to_download, args.start_date, args.end_date)
        result = run_forecast(config, prices, tax_config=tax_config)
    except (MarketDataError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    _print_result(result)
    if args.output_json:
        args.output_json.write_text(json.dumps(_result_to_jsonable(result), indent=2), encoding="utf-8")
    if args.charts_dir:
        _save_charts(result, args.charts_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monte Carlo portfolio forecasting tool.")
    parser.add_argument("--positions", help="JSON dict or @file. Weights or current values by ticker.")
    parser.add_argument("--tickers", help="Comma-separated tickers for equal-weight input.")
    parser.add_argument("--input-mode", choices=["auto", "weights", "values"], default="auto")
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--monthly-contribution", type=float, default=0.0)
    parser.add_argument("--contribution-allocation", help="JSON dict or @file. Weights or monthly amounts.")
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


def _load_json_arg(value: str | None, label: str) -> dict[str, Any] | None:
    if value is None:
        return None
    raw = value
    if value.startswith("@"):
        raw = Path(value[1:]).read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid {label} JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SystemExit(f"{label} must be a JSON object.")
    return parsed


def _print_result(result: ForecastResult) -> None:
    metrics = asdict(result.metrics)
    rows = [
        ("Total invested", _money(metrics["total_invested"])),
        ("Median final value", _money(metrics["median_final_value"])),
        ("Mean final value", _money(metrics["mean_final_value"])),
        ("5th percentile", _money(metrics["percentile_5"])),
        ("10th percentile", _money(metrics["percentile_10"])),
        ("25th percentile", _money(metrics["percentile_25"])),
        ("75th percentile", _money(metrics["percentile_75"])),
        ("90th percentile", _money(metrics["percentile_90"])),
        ("95th percentile", _money(metrics["percentile_95"])),
        ("Probability of loss", _percent(metrics["probability_of_loss"])),
        ("Expected ROI", _percent(metrics["expected_roi"])),
        ("Real ROI", _percent(metrics["real_roi"])),
        ("Median max drawdown", _percent(metrics["median_max_drawdown"])),
        ("Worst max drawdown", _percent(metrics["worst_max_drawdown"])),
    ]
    if metrics["probability_of_reaching_target"] is not None:
        rows.append(("Probability of target", _percent(metrics["probability_of_reaching_target"])))
    if metrics["median_after_tax_final_value"] is not None:
        rows.append(("Median after-tax final value", _money(metrics["median_after_tax_final_value"])))

    print()
    print("Portfolio forecast")
    print(f"Tickers: {', '.join(result.portfolio.tickers)}")
    print(f"Scenario: {result.scenario.name}")
    print(f"Starting value: {_money(result.portfolio.starting_value)}")
    print(f"Monthly contribution: {_money(result.portfolio.total_monthly_contribution)}")
    print()
    print(pd.DataFrame(rows, columns=["Metric", "Value"]).to_string(index=False))
    print()
    print("Historical portfolio metrics")
    historical = {
        key: _percent(value) if "ratio" not in key else f"{value:.2f}"
        for key, value in result.analytics.portfolio_metrics.items()
    }
    print(pd.DataFrame(historical.items(), columns=["Metric", "Value"]).to_string(index=False))


def _result_to_jsonable(result: ForecastResult) -> dict[str, Any]:
    return {
        "portfolio": {
            "tickers": result.portfolio.tickers,
            "weights": dict(zip(result.portfolio.tickers, result.portfolio.weights.tolist(), strict=True)),
            "starting_value": result.portfolio.starting_value,
            "monthly_contributions": dict(
                zip(result.portfolio.tickers, result.portfolio.monthly_contributions.tolist(), strict=True)
            ),
        },
        "scenario": result.scenario.name,
        "metrics": asdict(result.metrics),
        "tax_summary": asdict(result.tax_summary) if result.tax_summary else None,
        "historical_portfolio_metrics": result.analytics.portfolio_metrics,
        "beta_vs_benchmark": result.analytics.beta_vs_benchmark.to_dict(),
    }


def _save_charts(result: ForecastResult, charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "simulated_paths.html": simulated_paths_figure(result.paths.portfolio_values),
        "percentile_bands.html": percentile_bands_figure(result.paths.portfolio_values),
        "final_value_histogram.html": final_value_histogram(result.paths.portfolio_values[:, -1]),
        "drawdown.html": drawdown_chart(result.paths.portfolio_values, result.metrics.worst_path_index),
        "correlation_heatmap.html": correlation_heatmap(result.analytics.correlation_matrix),
        "nominal_vs_real.html": nominal_vs_real_figure(
            result.paths.portfolio_values,
            result.paths.real_portfolio_values,
        ),
    }
    for filename, figure in figures.items():
        figure.write_html(charts_dir / filename)


def _money(value: float) -> str:
    return f"{value:,.2f}"


def _percent(value: float) -> str:
    return f"{value * 100:,.2f}%"


if __name__ == "__main__":
    main()

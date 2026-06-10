from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


RiskLabel = Literal["sehr niedrig", "niedrig", "mittel", "hoch", "sehr hoch"]


@dataclass(frozen=True)
class Scenario:
    name: str
    invested: float
    final_value: float
    roi_pct: float
    annualized_return_pct: float
    volatility_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    risk: RiskLabel


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit(
            "Fehlende Abhaengigkeit: pandas. Installiere die Pakete mit "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    return pd


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "Fehlende Abhaengigkeit: numpy. Installiere die Pakete mit "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    return np


def load_prices(
    ticker: str | None,
    start: str,
    end: str | None,
    csv_path: Path | None,
    interval: str,
    save_prices: Path | None,
):
    pd = _require_pandas()

    if csv_path:
        data = pd.read_csv(csv_path)
        date_col = _find_column(data, ["date", "datetime", "time"])
        close_col = _find_column(data, ["adj close", "adjusted close", "close"])
        if not date_col or not close_col:
            raise SystemExit(
                "CSV braucht eine Datumsspalte (Date/Datetime/Time) und "
                "eine Kursspalte (Close/Adj Close)."
            )
        prices = data[[date_col, close_col]].rename(
            columns={date_col: "Date", close_col: "Close"}
        )
        prices["Date"] = pd.to_datetime(prices["Date"])
        prices = prices.set_index("Date").sort_index()
    else:
        prices = download_yahoo_prices(ticker, start, end, interval)

    prices = prices.dropna()
    prices = prices.loc[prices.index >= pd.Timestamp(start)]
    if end:
        prices = prices.loc[prices.index <= pd.Timestamp(end)]
    if len(prices) < 2:
        raise SystemExit("Zu wenige Kursdaten fuer eine Simulation.")
    if save_prices:
        prices.to_csv(save_prices, index_label="Date")
    return prices


def download_yahoo_prices(
    ticker: str | None,
    start: str,
    end: str | None,
    interval: str,
):
    pd = _require_pandas()

    if not ticker:
        raise SystemExit("Bitte entweder --ticker fuer echte Marktdaten oder --csv angeben.")
    try:
        import yfinance as yf
    except ImportError as exc:
        raise SystemExit(
            "Fehlende Abhaengigkeit: yfinance. Installiere die Pakete mit "
            "`python -m pip install -r requirements.txt` oder nutze --csv."
        ) from exc

    print(f"Lade echte historische Marktdaten fuer {ticker} von Yahoo Finance...")
    prices = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,
        progress=False,
    )
    if prices.empty:
        raise SystemExit(
            f"Keine Marktdaten fuer {ticker!r} gefunden. Pruefe Ticker, Zeitraum "
            "oder Internetverbindung."
        )
    if isinstance(prices.columns, pd.MultiIndex):
        close_candidates = [
            column for column in prices.columns if str(column[0]).lower() == "close"
        ]
        if not close_candidates:
            raise SystemExit("Yahoo-Daten enthalten keine Close-Spalte.")
        prices = prices[[close_candidates[0]]]
        prices.columns = ["Close"]
    else:
        close_col = _find_column(prices.reset_index(), ["close"])
        if not close_col:
            raise SystemExit("Yahoo-Daten enthalten keine Close-Spalte.")
        prices = prices[[close_col]].rename(columns={close_col: "Close"})
    return prices


def _find_column(data, candidates: list[str]) -> str | None:
    lookup = {str(column).strip().lower(): column for column in data.columns}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    return None


def buy_and_hold(prices, amount: float) -> Scenario:
    first = float(prices["Close"].iloc[0])
    shares = amount / first
    portfolio = prices["Close"] * shares
    return summarize("Buy and Hold", prices, portfolio, amount)


def dollar_cost_average(prices, monthly_amount: float) -> Scenario:
    pd = _require_pandas()

    monthly_prices = prices.resample("MS").first().dropna()
    if monthly_prices.empty:
        raise SystemExit("Zu wenige Daten fuer DCA.")

    shares = 0.0
    invested = 0.0
    monthly_shares = pd.Series(0.0, index=prices.index)

    for date, row in monthly_prices.iterrows():
        price = float(row["Close"])
        shares += monthly_amount / price
        invested += monthly_amount
        first_trading_day = prices.index[prices.index >= date][0]
        monthly_shares.loc[first_trading_day] += monthly_amount / price

    held_shares = monthly_shares.cumsum()
    portfolio = prices["Close"] * held_shares
    portfolio = portfolio[portfolio > 0]
    return summarize("Dollar Cost Average", prices.loc[portfolio.index], portfolio, invested)


def threshold_strategy(
    prices,
    initial_cash: float,
    buy_drop_pct: float,
    sell_gain_pct: float,
) -> Scenario:
    cash = initial_cash
    shares = 0.0
    last_trade_price = float(prices["Close"].iloc[0])
    values = []

    for price in prices["Close"]:
        price = float(price)
        drop_trigger = last_trade_price * (1 - buy_drop_pct / 100)
        gain_trigger = last_trade_price * (1 + sell_gain_pct / 100)

        if cash > 0 and price <= drop_trigger:
            shares = cash / price
            cash = 0.0
            last_trade_price = price
        elif shares > 0 and price >= gain_trigger:
            cash = shares * price
            shares = 0.0
            last_trade_price = price

        values.append(cash + shares * price)

    pd = _require_pandas()
    portfolio = pd.Series(values, index=prices.index)
    return summarize(
        f"Schwellenwert ({buy_drop_pct:g}% Kauf / {sell_gain_pct:g}% Verkauf)",
        prices,
        portfolio,
        initial_cash,
    )


def summarize(name: str, prices, portfolio, invested: float) -> Scenario:
    np = _require_numpy()

    final_value = float(portfolio.iloc[-1])
    roi_pct = pct_change(final_value, invested)
    days = max((portfolio.index[-1] - portfolio.index[0]).days, 1)
    annualized_return_pct = ((final_value / invested) ** (365 / days) - 1) * 100

    returns = portfolio.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    volatility_pct = float(returns.std() * math.sqrt(252) * 100) if len(returns) else 0.0
    sharpe_ratio = (
        float((returns.mean() / returns.std()) * math.sqrt(252))
        if len(returns) and returns.std() != 0
        else 0.0
    )

    peak = portfolio.cummax()
    drawdown = (portfolio / peak - 1) * 100
    max_drawdown_pct = float(drawdown.min())
    risk = classify_risk(volatility_pct, max_drawdown_pct)

    return Scenario(
        name=name,
        invested=invested,
        final_value=final_value,
        roi_pct=roi_pct,
        annualized_return_pct=annualized_return_pct,
        volatility_pct=volatility_pct,
        max_drawdown_pct=max_drawdown_pct,
        sharpe_ratio=sharpe_ratio,
        risk=risk,
    )


def pct_change(value: float, base: float) -> float:
    return (value / base - 1) * 100


def classify_risk(volatility_pct: float, max_drawdown_pct: float) -> RiskLabel:
    drawdown = abs(max_drawdown_pct)
    score = 0

    if volatility_pct >= 50:
        score += 4
    elif volatility_pct >= 30:
        score += 3
    elif volatility_pct >= 18:
        score += 2
    elif volatility_pct >= 8:
        score += 1

    if drawdown >= 60:
        score += 4
    elif drawdown >= 40:
        score += 3
    elif drawdown >= 25:
        score += 2
    elif drawdown >= 10:
        score += 1

    if score <= 1:
        return "sehr niedrig"
    if score <= 2:
        return "niedrig"
    if score <= 4:
        return "mittel"
    if score <= 6:
        return "hoch"
    return "sehr hoch"


def print_report(symbol: str, prices, scenarios: list[Scenario]) -> None:
    pd = _require_pandas()

    print()
    print(f"Marktsimulation: {symbol}")
    print(f"Zeitraum: {prices.index[0].date()} bis {prices.index[-1].date()}")
    print(f"Startkurs: {float(prices['Close'].iloc[0]):,.2f}")
    print(f"Endkurs:   {float(prices['Close'].iloc[-1]):,.2f}")
    print()

    table = pd.DataFrame(
        [
            {
                "Szenario": s.name,
                "Investiert": money(s.invested),
                "Endwert": money(s.final_value),
                "Gewinn/Verlust": money(s.final_value - s.invested),
                "ROI": percent(s.roi_pct),
                "p.a.": percent(s.annualized_return_pct),
                "Volatilitaet": percent(s.volatility_pct),
                "Max Drawdown": percent(s.max_drawdown_pct),
                "Sharpe": f"{s.sharpe_ratio:.2f}",
                "Risiko": s.risk,
            }
            for s in scenarios
        ]
    )
    print(table.to_string(index=False))
    print()
    print("Hinweis: Das ist eine Rueckrechnung, keine Anlageberatung.")


def money(value: float) -> str:
    return f"{value:,.2f} EUR"


def percent(value: float) -> str:
    return f"{value:,.2f}%"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simuliert historische Trading-Szenarien mit ROI- und Risikokennzahlen."
    )
    parser.add_argument("--ticker", help="Yahoo-Finance-Ticker, z.B. AAPL, MSFT, BTC-USD")
    parser.add_argument("--csv", type=Path, help="CSV mit Date/Close oder Date/Adj Close")
    parser.add_argument("--start", default="2020-01-01", help="Startdatum, z.B. 2020-01-01")
    parser.add_argument("--end", help="Enddatum, z.B. 2025-12-31")
    parser.add_argument("--interval", default="1d", help="Datenintervall fuer Yahoo Finance, z.B. 1d, 1wk, 1mo")
    parser.add_argument("--save-prices", type=Path, help="Speichert die geladenen Kursdaten als CSV")
    parser.add_argument("--amount", type=float, default=10_000, help="Einmalanlage in EUR")
    parser.add_argument("--monthly", type=float, default=500, help="Monatlicher DCA-Betrag")
    parser.add_argument("--buy-drop", type=float, default=10, help="Kaufsignal nach Kursrueckgang in Prozent")
    parser.add_argument("--sell-gain", type=float, default=15, help="Verkaufssignal nach Kursanstieg in Prozent")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.amount <= 0:
        raise SystemExit("--amount muss groesser als 0 sein.")
    if args.monthly <= 0:
        raise SystemExit("--monthly muss groesser als 0 sein.")
    if args.buy_drop <= 0 or args.sell_gain <= 0:
        raise SystemExit("--buy-drop und --sell-gain muessen groesser als 0 sein.")

    prices = load_prices(
        args.ticker,
        args.start,
        args.end,
        args.csv,
        args.interval,
        args.save_prices,
    )
    scenarios = [
        buy_and_hold(prices, args.amount),
        dollar_cost_average(prices, args.monthly),
        threshold_strategy(prices, args.amount, args.buy_drop, args.sell_gain),
    ]
    print_report(args.ticker or str(args.csv), prices, scenarios)


if __name__ == "__main__":
    main()

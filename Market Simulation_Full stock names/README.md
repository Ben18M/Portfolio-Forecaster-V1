# Portfolio Forecaster - Full Stock Name Search

A clean, modular Python tool for historical portfolio analytics and Monte Carlo
portfolio forecasting. Users can enter tickers, current positions, an initial
investment amount, monthly contributions, a forecast horizon, and optional
economic scenarios.

This copy is the **Full Stock Name Search** version of the Alternative
Factor-Aware Engine. Instead of copying ticker symbols or ISINs, users can type
ordinary names such as `Apple`, `Amazon`, `Vanguard S&P 500 ETF`, or `Germany
government bond`. The dashboard searches Yahoo Finance, lets the user choose
the correct exchange listing, displays the Yahoo ticker and ISIN when
available, and sends the selected ticker into the same forecasting engine.

The factor-aware workflow remains available, so stress scenarios can treat
cash, bonds, gold, crypto, banks, semiconductors, defensive equities, and
speculative or highly leveraged assets differently.

This project is for scenario analysis and education. It is not investment,
tax, or legal advice.

## What It Does

- Downloads historical adjusted close prices with `yfinance`
- Cleans missing data and calculates daily and monthly returns
- Accepts weight-based portfolios such as `{"AAPL": 0.25, "MSFT": 0.25, "SPY": 0.50}`
- Accepts value-based portfolios such as `{"AAPL": 3000, "MSFT": 2000, "SPY": 5000}`
- Supports total monthly contributions or per-asset monthly contributions
- Calculates historical CAGR, volatility, drawdown, Sharpe, Sortino, beta, VaR, Expected Shortfall, correlations, and covariance
- Runs single-asset and multi-asset Geometric Brownian Motion simulations
- Supports monthly, quarterly, yearly, or no rebalancing
- Applies inflation adjustments for real portfolio values
- Includes an optional simplified German capital gains tax model
- Generates Plotly charts for paths, percentile bands, final value distribution, drawdowns, correlations, and nominal vs real values
- Provides both a CLI and a Streamlit dashboard
- Searches stocks, ETFs, funds, bond ETFs, listed bonds, commodities, and
  cryptocurrencies by ordinary English name
- Displays the selected ticker, exchange, instrument type, and available ISIN
- Suggests an initial factor profile from the selected instrument metadata

## Limitations

The model is not a guaranteed market predictor. It assumes returns can be
approximated by GBM using historical return and covariance estimates. Real
markets have fat tails, structural breaks, liquidity shocks, changing regimes,
tax complexity, fees, bid/ask spreads, currency effects, and investor behavior
that this simplified model does not fully capture.

Use the output as a way to reason about ranges of possible outcomes, not as a
promise that any percentile or path will happen.

## How GBM Works

For one asset, the simulated price follows:

```text
S[t+1] = S[t] * exp((mu - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z)
```

`mu` is expected annual return, `sigma` is annual volatility, `dt` is one month
as a fraction of a year, and `Z` is a standard normal random shock.

For multiple assets, the tool estimates an annual expected return vector and an
annual covariance matrix from historical returns. It then uses Cholesky
decomposition to generate correlated random shocks so asset paths move with
historically informed relationships.

## How Monte Carlo Simulation Works

Monte Carlo simulation runs many possible future paths. Each path applies
monthly contributions before the monthly return is applied, optionally
rebalances to target weights, tracks nominal and real values, and stores
individual asset values. The final distribution is used to estimate median
value, percentiles, probability of loss, probability of reaching a target,
ROI, drawdowns, and best/worst paths.

## Built-In Scenarios

- `normal_market`
- `financial_crisis`
- `recession`
- `economic_boom`
- `stagflation`
- `high_inflation`
- `lost_decade`
- `great_depression_1929_style`

Scenarios can modify expected returns, volatility, correlations, inflation, and
optional crash returns for specific forecast months.

### `great_depression_1929_style`

Label: **1929-Style Great Depression Crisis**

This scenario models a historically inspired 1929-1933-style depression as a
multi-year deleveraging and deflationary crisis, not as one instant crash. It
uses roughly 60 months:

- Months 1-3: fragile bubble peak
- Months 4-5: initial crash
- Months 6-11: false recovery / bear-market rally
- Months 12-27: banking panic and credit contraction
- Months 28-39: industrial depression and trade collapse
- Months 40-42: capitulation bottom
- Months 43-60: reflation / policy recovery

The base broad-market path is calibrated to reach roughly a 75%-82%
peak-to-trough drawdown before a strong but incomplete recovery. The
factor-aware engine then modifies that path by asset class, sector, leverage,
profitability, valuation, trade exposure, and funding dependence. Optional
bankruptcy logic can permanently reduce distressed holdings to zero.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The Windows launcher creates and uses this private environment automatically.
This keeps the predictor working even when the global Python installation or
its packages change. The current project environment uses Python 3.12.

`yfinance` cache files are written to `.cache/yfinance` by default. Set
`PORTFOLIO_FORECASTER_YF_CACHE_DIR` to use a different writable cache directory.

## Run The CLI

Weight-based example:

```powershell
python -m portfolio_forecaster.cli `
  --positions '{"AAPL": 0.25, "MSFT": 0.25, "SPY": 0.50}' `
  --input-mode weights `
  --initial-capital 10000 `
  --monthly-contribution 500 `
  --forecast-years 10 `
  --simulations 2000 `
  --target-value 150000 `
  --scenario financial_crisis
```

Value-based example:

```powershell
python -m portfolio_forecaster.cli `
  --positions '{"AAPL": 3000, "MSFT": 2000, "SPY": 5000}' `
  --input-mode values `
  --monthly-contribution 500 `
  --contribution-allocation '{"AAPL": 150, "MSFT": 150, "SPY": 200}' `
  --forecast-years 15 `
  --scenario normal_market
```

Save charts:

```powershell
python -m portfolio_forecaster.cli `
  --positions '{"AAPL": 0.25, "MSFT": 0.25, "SPY": 0.50}' `
  --input-mode weights `
  --initial-capital 10000 `
  --charts-dir charts
```

## Run The Streamlit Dashboard

```powershell
streamlit run portfolio_forecaster/app_names.py
```

The easiest option on Windows is to double-click:

```text
open_market_predictor.bat
```

Enter one investment name per line. For each search, choose the correct Yahoo
Finance result. This matters when the same stock or fund is listed on several
exchanges or in several currencies.

The engine uses Yahoo's ticker to download price history. It also tries to look
up the corresponding ISIN for display, but some instruments and exchange
listings do not expose an ISIN through Yahoo. A missing ISIN does not prevent a
simulation when historical ticker data is available.

Yahoo has much better coverage for bond ETFs and listed bond funds than for
individual over-the-counter bonds. If an individual bond has no usable price
history, choose a suitable listed bond ETF or another Yahoo-supported listing.

## Run The ISIN Dashboard

The original ticker dashboard is still available. A second dashboard accepts
ISINs and resolves them to Yahoo Finance tickers before running the same
forecast engine.

On Windows, the easiest option is to double-click:

```text
open_market_predictor.bat
```

```powershell
streamlit run portfolio_forecaster/app_isin.py
```

Example ISINs:

```text
US0378331005, US5949181045, US78462F1030
```

If Yahoo resolves an ISIN to the wrong exchange listing, use the optional
override box:

```json
{
  "IE00B4L5Y983": "EUNL.DE"
}
```

The ISIN dashboard also shows **Total invested**, which is the starting
portfolio value plus all planned monthly contributions over the forecast
horizon.

### Alternative Factor-Aware Engine

The alternative ISIN dashboard includes **Asset scenario profiles** under the
portfolio position inputs. Open the advanced section to classify each ISIN by:

- asset class
- sector
- risk profile
- leverage
- profitability
- valuation
- trade exposure
- funding dependence
- whether default/bankruptcy events are allowed

The `great_depression_1929_style` scenario uses these profiles to apply
different stress behavior:

- cash stays nominally stable
- high-quality government bonds can help during deflationary panic
- gold can act as a modern fiat panic hedge
- crypto behaves like speculative liquidity beta
- banks, REITs, semiconductors, autos, travel, industrials, and high-yield debt receive larger stress
- defensive staples, healthcare, utilities, low-debt, profitable, cheap assets receive smaller stress
- distressed, unprofitable, expensive, refinancing-dependent assets can default if bankruptcy is enabled
- once an asset defaults, it stays at zero and does not participate in recovery

## Run The ISIN CLI

Equal-weight ISIN example:

```powershell
python -m portfolio_forecaster.cli_isin `
  --isins US0378331005,US5949181045,US78462F1030 `
  --initial-capital 10000 `
  --monthly-contribution 500 `
  --forecast-years 10
```

ISIN value-based example:

```powershell
python -m portfolio_forecaster.cli_isin `
  --isin-positions @isin_positions.json `
  --input-mode values `
  --monthly-contribution 500
```

Where `isin_positions.json` contains:

```json
{
  "US0378331005": 3000,
  "US5949181045": 2000,
  "US78462F1030": 5000
}
```

## Custom Scenario Example

Pass a JSON object with `--custom-scenario` or place it in a file and use
`--custom-scenario @scenario.json`.

```json
{
  "name": "AI crash",
  "periods": [
    {
      "start_month": 1,
      "end_month": 12,
      "return_shift": -0.30,
      "volatility_multiplier": 1.8,
      "inflation": 0.04
    }
  ]
}
```

## Project Structure

```text
portfolio_forecaster/
  __init__.py
  data.py
  analytics.py
  gbm.py
  instrument_search.py
  scenarios.py
  taxes.py
  simulation.py
  visualization.py
  cli.py
  cli_isin.py
  app.py
  app_isin.py
  app_names.py
  config.py
  isin.py
  profiles.py
tests/
  test_analytics.py
  test_factor_engine.py
  test_gbm.py
  test_instrument_search.py
  test_isin.py
  test_simulation.py
requirements.txt
README.md
```

## Test

```powershell
pytest
```

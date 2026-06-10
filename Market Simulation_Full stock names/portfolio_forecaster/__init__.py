"""Portfolio forecasting package."""

from portfolio_forecaster.config import PortfolioInput
from portfolio_forecaster.instrument_search import InstrumentSearchResult
from portfolio_forecaster.profiles import AssetProfile
from portfolio_forecaster.simulation import ForecastResult, run_forecast

__all__ = [
    "AssetProfile",
    "ForecastResult",
    "InstrumentSearchResult",
    "PortfolioInput",
    "run_forecast",
]

__version__ = "0.1.0"

"""Yahoo Finance instrument search for user-friendly portfolio entry."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

from portfolio_forecaster.data import MarketDataError, configure_yfinance_cache
from portfolio_forecaster.isin import is_valid_isin
from portfolio_forecaster.profiles import AssetProfile


class InstrumentSearchError(ValueError):
    """Raised when Yahoo Finance cannot return usable instrument matches."""


@dataclass(frozen=True)
class InstrumentSearchResult:
    """One searchable Yahoo Finance instrument."""

    query: str
    symbol: str
    name: str
    exchange: str = ""
    exchange_display: str = ""
    quote_type: str = ""
    type_display: str = ""

    @property
    def display_label(self) -> str:
        """Return a compact label suitable for a search-result selector."""

        details = [self.symbol]
        if self.type_display or self.quote_type:
            details.append(self.type_display or self.quote_type.title())
        if self.exchange_display or self.exchange:
            details.append(self.exchange_display or self.exchange)
        return f"{self.name or self.symbol} | {' | '.join(details)}"


def parse_instrument_queries(value: str | Iterable[str]) -> list[str]:
    """Parse one instrument name per line, also accepting semicolons."""

    if isinstance(value, str):
        raw_items = re.split(r"[\n;]+", value)
    else:
        raw_items = list(value)

    queries: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        query = re.sub(r"\s+", " ", str(item)).strip()
        normalized = query.casefold()
        if query and normalized not in seen:
            queries.append(query)
            seen.add(normalized)
    if not queries:
        raise InstrumentSearchError("Enter at least one stock, ETF, bond, or fund name.")
    return queries


def search_instruments(query: str, max_results: int = 8) -> tuple[InstrumentSearchResult, ...]:
    """Search Yahoo Finance by ordinary name or ticker symbol."""

    normalized_query = re.sub(r"\s+", " ", str(query)).strip()
    if not normalized_query:
        raise InstrumentSearchError("The search text cannot be empty.")
    if max_results < 1:
        raise InstrumentSearchError("max_results must be at least 1.")

    try:
        import yfinance as yf
    except ImportError as exc:
        raise MarketDataError(
            "yfinance is required for name search. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    configure_yfinance_cache(yf)
    try:
        quotes = yf.Search(
            normalized_query,
            max_results=max_results,
            news_count=0,
            lists_count=0,
            include_cb=False,
            enable_fuzzy_query=True,
            recommended=0,
            raise_errors=True,
        ).quotes
    except Exception as exc:
        raise InstrumentSearchError(
            f"Could not search Yahoo Finance for {normalized_query!r}. "
            "Check the internet connection and try again."
        ) from exc

    results: list[InstrumentSearchResult] = []
    seen_symbols: set[str] = set()
    for quote in quotes:
        symbol = str(quote.get("symbol") or "").strip().upper()
        if not symbol or symbol in seen_symbols:
            continue
        name = str(
            quote.get("longname")
            or quote.get("shortname")
            or quote.get("name")
            or symbol
        ).strip()
        results.append(
            InstrumentSearchResult(
                query=normalized_query,
                symbol=symbol,
                name=name,
                exchange=str(quote.get("exchange") or "").strip(),
                exchange_display=str(quote.get("exchDisp") or "").strip(),
                quote_type=str(quote.get("quoteType") or "").strip().upper(),
                type_display=str(quote.get("typeDisp") or "").strip(),
            )
        )
        seen_symbols.add(symbol)

    if not results and _looks_like_ticker(normalized_query):
        results.append(
            InstrumentSearchResult(
                query=normalized_query,
                symbol=normalized_query.upper(),
                name=normalized_query.upper(),
                type_display="Direct ticker",
            )
        )
    if not results:
        raise InstrumentSearchError(
            f"No Yahoo Finance instruments matched {normalized_query!r}. "
            "Try a more specific company, fund, or bond name."
        )
    return tuple(results)


def lookup_isin(symbol: str) -> str:
    """Return a symbol's ISIN when Yahoo can provide one, otherwise an empty string."""

    normalized_symbol = str(symbol).strip().upper()
    if not normalized_symbol:
        return ""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise MarketDataError(
            "yfinance is required for ISIN lookup. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    configure_yfinance_cache(yf)
    try:
        isin = str(yf.Ticker(normalized_symbol).isin or "").strip().upper()
    except Exception:
        return ""
    return isin if is_valid_isin(isin) else ""


def suggest_asset_profile(instrument: InstrumentSearchResult) -> AssetProfile:
    """Suggest a neutral factor profile from Yahoo type and name metadata."""

    text = f"{instrument.name} {instrument.quote_type} {instrument.type_display}".lower()
    asset_class = "equity"
    sector = _suggest_sector(text)
    risk_profile = "normal"
    leverage = "moderate"
    profitability = "normal"
    valuation = "fair"
    trade_exposure = "medium"
    funding_dependence = "normal"

    if any(term in text for term in ("crypto", "bitcoin", "ethereum")):
        asset_class = "crypto"
        risk_profile = "speculative"
        leverage = "high"
        valuation = "expensive"
        funding_dependence = "needs_capital_markets"
    elif "gold miner" in text or "gold mining" in text:
        asset_class = "gold_miner"
        risk_profile = "cyclical"
    elif "gold" in text:
        asset_class = "gold"
        risk_profile = "defensive"
        leverage = "low_debt_net_cash"
        trade_exposure = "low"
        funding_dependence = "self_funding"
    elif any(term in text for term in ("high yield bond", "high-yield bond", "junk bond")):
        asset_class = "high_yield_bond"
        risk_profile = "cyclical"
        leverage = "high"
        funding_dependence = "needs_capital_markets"
    elif any(term in text for term in ("government bond", "treasury", "bund", "sovereign bond")):
        asset_class = (
            "government_bond_short"
            if any(term in text for term in ("0-1", "0-3", "short", "bill"))
            else "government_bond_long"
        )
        risk_profile = "defensive"
        leverage = "low_debt_net_cash"
        funding_dependence = "self_funding"
    elif "bond" in text:
        asset_class = "corporate_bond_ig"
        risk_profile = "defensive"
        leverage = "low_debt_net_cash"
    elif any(term in text for term in ("money market", "cash fund")):
        asset_class = "cash"
        risk_profile = "defensive"
        leverage = "low_debt_net_cash"
        funding_dependence = "self_funding"
    elif any(term in text for term in ("reit", "real estate")):
        asset_class = "reit"
        sector = "reits_real_estate_homebuilders"
        risk_profile = "cyclical"
        leverage = "high"
        funding_dependence = "needs_capital_markets"
    elif any(term in text for term in ("commodity", "commodities", "crude oil", "copper")):
        asset_class = "commodity"
        risk_profile = "cyclical"
    elif "small cap" in text or "small-cap" in text:
        asset_class = "small_cap_equity"
        risk_profile = "cyclical"
    elif "emerging market" in text:
        asset_class = "emerging_market_equity"
        risk_profile = "cyclical"
        trade_exposure = "high"
    elif instrument.quote_type in {"ETF", "MUTUALFUND"}:
        asset_class = "developed_equity"

    return AssetProfile(
        asset_class=asset_class,
        sector=sector,
        risk_profile=risk_profile,
        leverage=leverage,
        profitability=profitability,
        valuation=valuation,
        trade_exposure=trade_exposure,
        funding_dependence=funding_dependence,
        bankruptcy_enabled=False,
    )


def instrument_table_rows(
    instruments: Iterable[InstrumentSearchResult],
    isins: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Return display-friendly rows for selected search results."""

    known_isins = isins or {}
    return [
        {
            "Search": item.query,
            "Name": item.name,
            "Yahoo ticker": item.symbol,
            "ISIN": known_isins.get(item.symbol, "") or "Not available",
            "Type": item.type_display or item.quote_type.title(),
            "Exchange": item.exchange_display or item.exchange,
        }
        for item in instruments
    ]


def _looks_like_ticker(value: str) -> bool:
    return (
        value == value.upper()
        and " " not in value
        and len(value) <= 20
        and re.fullmatch(r"[A-Z0-9.^=-]+", value) is not None
    )


def _suggest_sector(text: str) -> str:
    sector_terms = (
        ("banks_brokers_lending", ("bank", "financial services", "broker", "lending")),
        ("insurance", ("insurance",)),
        ("reits_real_estate_homebuilders", ("reit", "real estate", "homebuilder")),
        ("autos_durable_goods", ("automotive", "automobile", "car maker")),
        ("consumer_discretionary_luxury", ("luxury", "consumer discretionary", "retail")),
        ("travel_airlines_leisure", ("airline", "travel", "hotel", "leisure")),
        (
            "industrials_machinery_manufacturing",
            ("industrial", "machinery", "manufacturing"),
        ),
        ("materials_chemicals_steel", ("materials", "chemical", "steel")),
        ("energy", ("energy", "oil", "gas")),
        ("semiconductors", ("semiconductor", "chip")),
        ("software_cloud_ai", ("software", "cloud", "artificial intelligence", " ai ")),
        ("consumer_staples", ("consumer staples", "food", "beverage")),
        ("healthcare", ("healthcare", "health care", "pharma", "biotech")),
        ("utilities", ("utilities", "utility")),
        ("telecom", ("telecom", "communication services")),
        ("defense", ("defense", "aerospace")),
    )
    padded = f" {text} "
    for sector, terms in sector_terms:
        if any(term in padded for term in terms):
            return sector
    return "broad_market"

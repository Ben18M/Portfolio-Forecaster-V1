from __future__ import annotations

import yfinance as yf

from portfolio_forecaster import instrument_search as search_module
from portfolio_forecaster.instrument_search import (
    InstrumentSearchResult,
    instrument_table_rows,
    lookup_isin,
    parse_instrument_queries,
    search_instruments,
    suggest_asset_profile,
)


def test_parse_instrument_queries_accepts_plain_names_and_commas_inside_names() -> None:
    assert parse_instrument_queries("Apple, Inc.\nAmazon; Vanguard S&P 500 ETF") == [
        "Apple, Inc.",
        "Amazon",
        "Vanguard S&P 500 ETF",
    ]


def test_search_instruments_maps_and_deduplicates_yahoo_quotes(monkeypatch) -> None:
    class FakeSearch:
        def __init__(self, query, **kwargs):
            self.quotes = [
                {
                    "symbol": "AAPL",
                    "longname": "Apple Inc.",
                    "exchange": "NMS",
                    "exchDisp": "NASDAQ",
                    "quoteType": "EQUITY",
                    "typeDisp": "Equity",
                },
                {
                    "symbol": "AAPL",
                    "shortname": "Duplicate Apple",
                    "quoteType": "EQUITY",
                },
            ]

    monkeypatch.setattr(search_module, "configure_yfinance_cache", lambda module: None)
    monkeypatch.setattr(yf, "Search", FakeSearch)

    results = search_instruments("Apple")

    assert len(results) == 1
    assert results[0].symbol == "AAPL"
    assert results[0].name == "Apple Inc."
    assert results[0].display_label == "Apple Inc. | AAPL | Equity | NASDAQ"


def test_lookup_isin_returns_empty_for_unavailable_value(monkeypatch) -> None:
    class FakeTicker:
        def __init__(self, symbol):
            self.isin = "-"

    monkeypatch.setattr(search_module, "configure_yfinance_cache", lambda module: None)
    monkeypatch.setattr(yf, "Ticker", FakeTicker)

    assert lookup_isin("D5BB.DE") == ""


def test_profile_suggestion_recognizes_government_bond_etf() -> None:
    instrument = InstrumentSearchResult(
        query="Germany government bond",
        symbol="D5BB.DE",
        name="Xtrackers II Germany Government Bond UCITS ETF",
        quote_type="ETF",
        type_display="ETF",
    )

    profile = suggest_asset_profile(instrument)

    assert profile.asset_class == "government_bond_long"
    assert profile.risk_profile == "defensive"


def test_profile_suggestion_recognizes_crypto() -> None:
    instrument = InstrumentSearchResult(
        query="Bitcoin",
        symbol="BTC-USD",
        name="Bitcoin USD",
        quote_type="CRYPTOCURRENCY",
        type_display="Cryptocurrency",
    )

    profile = suggest_asset_profile(instrument)

    assert profile.asset_class == "crypto"
    assert profile.risk_profile == "speculative"


def test_instrument_table_shows_missing_isin_clearly() -> None:
    rows = instrument_table_rows(
        [
            InstrumentSearchResult(
                query="Apple",
                symbol="AAPL",
                name="Apple Inc.",
                quote_type="EQUITY",
                type_display="Equity",
            )
        ]
    )

    assert rows[0]["Yahoo ticker"] == "AAPL"
    assert rows[0]["ISIN"] == "Not available"

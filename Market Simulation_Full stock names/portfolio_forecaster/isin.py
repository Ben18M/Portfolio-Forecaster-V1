"""ISIN helpers for the ISIN-friendly app and CLI."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

from portfolio_forecaster.data import MarketDataError, configure_yfinance_cache


ISIN_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


class ISINResolutionError(ValueError):
    """Raised when an ISIN cannot be resolved to a Yahoo Finance ticker."""


@dataclass(frozen=True)
class ResolvedInstrument:
    """An ISIN mapped to the Yahoo Finance ticker used by the forecast engine."""

    isin: str
    ticker: str
    name: str = ""
    exchange: str = ""
    quote_type: str = ""
    source: str = "yfinance"


def normalize_isin(value: str) -> str:
    """Normalize spaces, hyphens, and casing in a user-entered ISIN."""

    isin = re.sub(r"[\s-]+", "", str(value).upper())
    if not is_valid_isin(isin):
        raise ISINResolutionError(f"Invalid ISIN: {value!r}")
    return isin


def is_valid_isin(value: str) -> bool:
    """Validate an ISIN with its standard Luhn checksum."""

    isin = str(value).strip().upper()
    if not ISIN_PATTERN.match(isin):
        return False

    expanded = ""
    for character in isin:
        if character.isdigit():
            expanded += character
        else:
            expanded += str(ord(character) - 55)

    total = 0
    reverse_digits = expanded[::-1]
    for index, digit in enumerate(reverse_digits):
        number = int(digit)
        if index % 2 == 1:
            number *= 2
        total += number // 10 + number % 10
    return total % 10 == 0


def parse_isin_list(value: str | Iterable[str]) -> list[str]:
    """Parse comma/newline separated ISIN input into normalized ISINs."""

    if isinstance(value, str):
        raw_items = re.split(r"[\n,;]+", value)
    else:
        raw_items = list(value)
    isins = [normalize_isin(item) for item in raw_items if str(item).strip()]
    if not isins:
        raise ISINResolutionError("At least one ISIN is required.")
    return list(dict.fromkeys(isins))


def resolve_isin_to_ticker(
    isin: str,
    overrides: dict[str, str] | None = None,
) -> ResolvedInstrument:
    """Resolve one ISIN to a Yahoo Finance ticker.

    Yahoo's ISIN search usually chooses a usable listing automatically. If it
    picks the wrong exchange, pass an override such as
    ``{"IE00B4L5Y983": "EUNL.DE"}``.
    """

    normalized = normalize_isin(isin)
    normalized_overrides = _normalize_overrides(overrides)
    if normalized in normalized_overrides:
        return ResolvedInstrument(
            isin=normalized,
            ticker=normalized_overrides[normalized],
            source="manual",
        )

    try:
        import yfinance as yf
        from yfinance import utils as yf_utils
    except ImportError as exc:
        raise MarketDataError(
            "yfinance is required for ISIN lookup. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    configure_yfinance_cache(yf)
    try:
        info = yf_utils.get_info_by_isin(normalized)
    except Exception as exc:
        raise ISINResolutionError(
            f"Could not resolve {normalized}. Check the ISIN and internet access."
        ) from exc
    ticker = str(info.get("symbol", "")).strip().upper()
    if not ticker:
        raise ISINResolutionError(
            f"Could not resolve {normalized} to a Yahoo Finance ticker."
        )
    return ResolvedInstrument(
        isin=normalized,
        ticker=ticker,
        name=str(info.get("longname") or info.get("shortname") or ""),
        exchange=str(info.get("exchange") or ""),
        quote_type=str(info.get("type") or ""),
    )


def resolve_isin_positions(
    positions: dict[str, float],
    overrides: dict[str, str] | None = None,
) -> tuple[dict[str, float], list[ResolvedInstrument]]:
    """Resolve an ISIN-keyed value/weight dictionary to ticker-keyed positions."""

    if not positions:
        raise ISINResolutionError("positions cannot be empty.")

    resolved_positions: dict[str, float] = {}
    resolved_instruments: list[ResolvedInstrument] = []
    for raw_isin, value in positions.items():
        instrument = resolve_isin_to_ticker(raw_isin, overrides)
        resolved_instruments.append(instrument)
        resolved_positions[instrument.ticker] = (
            resolved_positions.get(instrument.ticker, 0.0) + float(value)
        )
    return resolved_positions, resolved_instruments


def resolved_table_rows(resolved: Iterable[ResolvedInstrument]) -> list[dict[str, str]]:
    """Return display-friendly rows for CLI and Streamlit outputs."""

    return [
        {
            "ISIN": item.isin,
            "Yahoo ticker": item.ticker,
            "Name": item.name,
            "Exchange": item.exchange,
            "Source": item.source,
        }
        for item in resolved
    ]


def _normalize_overrides(overrides: dict[str, str] | None) -> dict[str, str]:
    if not overrides:
        return {}
    return {
        normalize_isin(isin): str(ticker).strip().upper()
        for isin, ticker in overrides.items()
        if str(ticker).strip()
    }

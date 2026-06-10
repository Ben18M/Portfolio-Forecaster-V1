from __future__ import annotations

import pytest

from portfolio_forecaster import isin as isin_module
from portfolio_forecaster.isin import (
    ISINResolutionError,
    ResolvedInstrument,
    is_valid_isin,
    parse_isin_list,
    resolve_isin_positions,
)


def test_isin_checksum_validation() -> None:
    assert is_valid_isin("US0378331005")
    assert is_valid_isin("US5949181045")
    assert not is_valid_isin("US0378331004")


def test_parse_isin_list_normalizes_separators() -> None:
    assert parse_isin_list("us0378331005; US5949181045\nUS78462F1030") == [
        "US0378331005",
        "US5949181045",
        "US78462F1030",
    ]


def test_invalid_isin_raises() -> None:
    with pytest.raises(ISINResolutionError):
        parse_isin_list("not-an-isin")


def test_resolve_isin_positions_aggregates_duplicate_tickers(monkeypatch) -> None:
    def fake_resolve(isin: str, overrides=None) -> ResolvedInstrument:
        return ResolvedInstrument(isin=isin, ticker="AAA")

    monkeypatch.setattr(isin_module, "resolve_isin_to_ticker", fake_resolve)

    positions, resolved = resolve_isin_positions(
        {"US0378331005": 0.4, "US5949181045": 0.6}
    )

    assert positions == {"AAA": 1.0}
    assert len(resolved) == 2

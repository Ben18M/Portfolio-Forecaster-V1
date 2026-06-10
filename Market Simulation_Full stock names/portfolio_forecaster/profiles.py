"""Asset profile metadata used by the alternative factor-aware scenario engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


AssetClass = Literal[
    "equity",
    "developed_equity",
    "emerging_market_equity",
    "small_cap_equity",
    "mega_cap_quality_tech",
    "government_bond_short",
    "government_bond_long",
    "corporate_bond_ig",
    "high_yield_bond",
    "cash",
    "gold",
    "gold_miner",
    "real_estate",
    "reit",
    "crypto",
    "commodity",
    "other",
]

Sector = Literal[
    "broad_market",
    "banks_brokers_lending",
    "insurance",
    "reits_real_estate_homebuilders",
    "autos_durable_goods",
    "consumer_discretionary_luxury",
    "travel_airlines_leisure",
    "industrials_machinery_manufacturing",
    "materials_chemicals_steel",
    "energy",
    "semiconductors",
    "software_cloud_ai",
    "mega_cap_quality_tech",
    "consumer_staples",
    "healthcare",
    "utilities",
    "telecom",
    "defense",
    "other",
]

RiskProfile = Literal["defensive", "normal", "cyclical", "extremely_cyclical", "speculative"]
LeverageProfile = Literal["low_debt_net_cash", "moderate", "high", "distressed"]
ProfitabilityProfile = Literal["high", "normal", "weak", "unprofitable"]
ValuationProfile = Literal["cheap", "fair", "expensive", "bubble"]
TradeExposureProfile = Literal["low", "medium", "high", "extreme"]
FundingDependenceProfile = Literal[
    "self_funding",
    "normal",
    "needs_capital_markets",
    "constant_refinancing",
]


ASSET_CLASS_OPTIONS: tuple[str, ...] = (
    "equity",
    "developed_equity",
    "emerging_market_equity",
    "small_cap_equity",
    "mega_cap_quality_tech",
    "government_bond_short",
    "government_bond_long",
    "corporate_bond_ig",
    "high_yield_bond",
    "cash",
    "gold",
    "gold_miner",
    "real_estate",
    "reit",
    "crypto",
    "commodity",
    "other",
)

SECTOR_OPTIONS: tuple[str, ...] = (
    "broad_market",
    "banks_brokers_lending",
    "insurance",
    "reits_real_estate_homebuilders",
    "autos_durable_goods",
    "consumer_discretionary_luxury",
    "travel_airlines_leisure",
    "industrials_machinery_manufacturing",
    "materials_chemicals_steel",
    "energy",
    "semiconductors",
    "software_cloud_ai",
    "mega_cap_quality_tech",
    "consumer_staples",
    "healthcare",
    "utilities",
    "telecom",
    "defense",
    "other",
)

RISK_PROFILE_OPTIONS: tuple[str, ...] = (
    "defensive",
    "normal",
    "cyclical",
    "extremely_cyclical",
    "speculative",
)

LEVERAGE_OPTIONS: tuple[str, ...] = (
    "low_debt_net_cash",
    "moderate",
    "high",
    "distressed",
)

PROFITABILITY_OPTIONS: tuple[str, ...] = ("high", "normal", "weak", "unprofitable")
VALUATION_OPTIONS: tuple[str, ...] = ("cheap", "fair", "expensive", "bubble")
TRADE_EXPOSURE_OPTIONS: tuple[str, ...] = ("low", "medium", "high", "extreme")
FUNDING_DEPENDENCE_OPTIONS: tuple[str, ...] = (
    "self_funding",
    "normal",
    "needs_capital_markets",
    "constant_refinancing",
)


@dataclass(frozen=True)
class AssetProfile:
    """Manual asset metadata for factor-aware stress scenarios."""

    asset_class: AssetClass = "equity"
    sector: Sector = "broad_market"
    risk_profile: RiskProfile = "normal"
    leverage: LeverageProfile = "moderate"
    profitability: ProfitabilityProfile = "normal"
    valuation: ValuationProfile = "fair"
    trade_exposure: TradeExposureProfile = "medium"
    funding_dependence: FundingDependenceProfile = "normal"
    bankruptcy_enabled: bool = False


def default_asset_profile() -> AssetProfile:
    """Return a neutral broad-market equity profile."""

    return AssetProfile()


def asset_profile_from_dict(data: dict[str, Any] | None) -> AssetProfile:
    """Build an asset profile from a dictionary, filling missing defaults."""

    if not data:
        return default_asset_profile()
    return AssetProfile(
        asset_class=_option(data.get("asset_class"), ASSET_CLASS_OPTIONS, "equity"),
        sector=_option(data.get("sector"), SECTOR_OPTIONS, "broad_market"),
        risk_profile=_option(data.get("risk_profile"), RISK_PROFILE_OPTIONS, "normal"),
        leverage=_option(data.get("leverage"), LEVERAGE_OPTIONS, "moderate"),
        profitability=_option(data.get("profitability"), PROFITABILITY_OPTIONS, "normal"),
        valuation=_option(data.get("valuation"), VALUATION_OPTIONS, "fair"),
        trade_exposure=_option(data.get("trade_exposure"), TRADE_EXPOSURE_OPTIONS, "medium"),
        funding_dependence=_option(
            data.get("funding_dependence"),
            FUNDING_DEPENDENCE_OPTIONS,
            "normal",
        ),
        bankruptcy_enabled=bool(data.get("bankruptcy_enabled", True)),
    )


def asset_profiles_from_dict(raw: dict[str, Any] | None) -> dict[str, AssetProfile]:
    """Create profile objects keyed by ticker, ISIN, or any user key."""

    if not raw:
        return {}
    return {
        str(key).strip().upper(): asset_profile_from_dict(value)
        for key, value in raw.items()
        if str(key).strip()
    }


def _option(value: Any, options: tuple[str, ...], default: str) -> Any:
    if value is None:
        return default
    normalized = str(value).strip().lower()
    if normalized not in options:
        raise ValueError(f"Unsupported option {value!r}. Expected one of: {', '.join(options)}")
    return normalized

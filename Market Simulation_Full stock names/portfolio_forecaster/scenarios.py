"""Economic scenario definitions and assumption adjustments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from portfolio_forecaster.profiles import AssetProfile, default_asset_profile


@dataclass(frozen=True)
class ScenarioPeriod:
    """Assumption modifications for an inclusive month range."""

    start_month: int
    end_month: int
    return_shift: float = 0.0
    return_override: float | None = None
    volatility_multiplier: float = 1.0
    volatility_override: float | None = None
    correlation_multiplier: float = 1.0
    inflation: float | None = None
    crash_return: float | None = None


@dataclass(frozen=True)
class MarketScenario:
    """A named set of forecast assumption modifications."""

    name: str
    description: str = ""
    periods: tuple[ScenarioPeriod, ...] = field(default_factory=tuple)
    inflation: float | None = None

    def period_for_month(self, month: int) -> ScenarioPeriod | None:
        """Return the first matching period for a 1-based forecast month."""

        for period in self.periods:
            if period.start_month <= month <= period.end_month:
                return period
        return None


@dataclass(frozen=True)
class ScenarioMonthAssumptions:
    """Scenario assumptions after broad and asset-profile adjustments."""

    expected_returns: np.ndarray
    covariance: np.ndarray
    inflation: float
    crash_returns: float | np.ndarray | None
    default_probabilities: np.ndarray


def built_in_scenarios() -> dict[str, MarketScenario]:
    """Return built-in scenario templates."""

    return {
        "normal_market": MarketScenario(
            name="normal_market",
            description="Historical return, volatility, and correlation assumptions.",
        ),
        "financial_crisis": MarketScenario(
            name="financial_crisis",
            description="Severe first-year drawdown, weak second year, then normal assumptions.",
            periods=(
                ScenarioPeriod(1, 12, return_override=-0.35, volatility_override=0.35, inflation=0.025),
                ScenarioPeriod(13, 24, return_override=-0.10, volatility_override=0.25, inflation=0.02),
            ),
        ),
        "recession": MarketScenario(
            name="recession",
            description="Two years of lower returns and higher volatility.",
            periods=(
                ScenarioPeriod(1, 24, return_shift=-0.08, volatility_multiplier=1.4, inflation=0.025),
            ),
        ),
        "economic_boom": MarketScenario(
            name="economic_boom",
            description="First three years of strong nominal growth.",
            periods=(
                ScenarioPeriod(1, 36, return_override=0.15, volatility_override=0.18, inflation=0.025),
            ),
        ),
        "stagflation": MarketScenario(
            name="stagflation",
            description="Five years of low nominal returns, high inflation, and elevated volatility.",
            periods=(
                ScenarioPeriod(
                    1,
                    60,
                    return_override=0.02,
                    volatility_override=0.28,
                    correlation_multiplier=1.1,
                    inflation=0.06,
                ),
            ),
        ),
        "high_inflation": MarketScenario(
            name="high_inflation",
            description="High inflation with mildly impaired nominal returns.",
            periods=(
                ScenarioPeriod(1, 36, return_shift=-0.04, volatility_multiplier=1.25, inflation=0.08),
            ),
        ),
        "lost_decade": MarketScenario(
            name="lost_decade",
            description="Ten years of flat real progress and persistent volatility.",
            periods=(
                ScenarioPeriod(1, 120, return_override=0.01, volatility_override=0.20, inflation=0.03),
            ),
        ),
        "great_depression_1929_style": great_depression_1929_style_scenario(),
    }


def great_depression_1929_style_scenario() -> MarketScenario:
    """Return a 1929-1933 inspired multi-year depression scenario.

    The existing scenario engine applies assumptions at the portfolio asset
    level and does not know sector, balance-sheet, cash, bond, gold, crypto, or
    bankruptcy attributes. This scenario therefore implements the supported
    macro path: bubble peak, initial crash, false recovery, credit contraction,
    industrial depression, capitulation, deflation, and reflation recovery.
    """

    return MarketScenario(
        name="great_depression_1929_style",
        description=(
            "1929-Style Great Depression Crisis. Models a multi-year "
            "deleveraging and deflationary crisis rather than one instant "
            "crash: fragile bubble peak, sharp initial crash, false recovery, "
            "banking/credit contraction, industrial and trade collapse, "
            "capitulation, then a strong but incomplete reflation recovery. "
            "The current engine applies this as broad market stress; it does "
            "not yet apply separate sector, leverage, bankruptcy, cash, bond, "
            "gold, or crypto rules."
        ),
        periods=(
            # Phase 0: fragile bubble peak, risk rising before the break.
            ScenarioPeriod(
                1,
                3,
                return_override=0.12,
                volatility_override=0.28,
                correlation_multiplier=1.2,
                inflation=0.01,
            ),
            # Phase 1: initial crash. Sharp, but not the final bottom.
            ScenarioPeriod(
                4,
                5,
                return_override=-0.65,
                volatility_override=0.65,
                correlation_multiplier=1.8,
                inflation=-0.02,
                crash_return=-0.14,
            ),
            # Phase 2: false recovery / bear-market rally.
            ScenarioPeriod(
                6,
                11,
                return_override=0.55,
                volatility_override=0.40,
                correlation_multiplier=1.5,
                inflation=-0.04,
            ),
            # Phase 3: banking panic and credit contraction.
            ScenarioPeriod(
                12,
                27,
                return_override=-0.18,
                volatility_override=0.48,
                correlation_multiplier=1.8,
                inflation=-0.09,
                crash_return=-0.015,
            ),
            # Phase 4: industrial depression and global trade collapse.
            ScenarioPeriod(
                28,
                39,
                return_override=-0.18,
                volatility_override=0.50,
                correlation_multiplier=1.9,
                inflation=-0.11,
                crash_return=-0.008,
            ),
            # Phase 5: capitulation bottom and final forced-selling wave.
            ScenarioPeriod(
                40,
                42,
                return_override=-0.50,
                volatility_override=0.75,
                correlation_multiplier=2.2,
                inflation=-0.14,
                crash_return=-0.08,
            ),
            # Phase 6: reflation / policy recovery from depressed levels.
            ScenarioPeriod(
                43,
                60,
                return_override=0.30,
                volatility_override=0.32,
                correlation_multiplier=1.3,
                inflation=0.035,
            ),
        ),
    )


def get_scenario(name: str = "normal_market") -> MarketScenario:
    """Look up a built-in scenario by name."""

    scenarios = built_in_scenarios()
    key = name.strip().lower()
    if key not in scenarios:
        raise ValueError(
            f"Unknown scenario {name!r}. Available scenarios: {', '.join(scenarios)}"
        )
    return scenarios[key]


def scenario_from_dict(data: dict[str, Any]) -> MarketScenario:
    """Create a custom scenario from a dictionary."""

    if not data:
        raise ValueError("Custom scenario data cannot be empty.")
    periods = []
    for raw_period in data.get("periods", []):
        periods.append(
            ScenarioPeriod(
                start_month=int(raw_period["start_month"]),
                end_month=int(raw_period["end_month"]),
                return_shift=float(raw_period.get("return_shift", 0.0)),
                return_override=_optional_float(raw_period.get("return_override")),
                volatility_multiplier=float(raw_period.get("volatility_multiplier", 1.0)),
                volatility_override=_optional_float(raw_period.get("volatility_override")),
                correlation_multiplier=float(raw_period.get("correlation_multiplier", 1.0)),
                inflation=_optional_float(raw_period.get("inflation")),
                crash_return=_optional_float(raw_period.get("crash_return")),
            )
        )
    return MarketScenario(
        name=str(data.get("name", "custom_scenario")),
        description=str(data.get("description", "Custom scenario")),
        periods=tuple(periods),
        inflation=_optional_float(data.get("inflation")),
    )


def adjust_assumptions_for_month(
    base_mu: np.ndarray,
    base_cov: np.ndarray,
    scenario: MarketScenario,
    month: int,
    default_inflation: float,
) -> tuple[np.ndarray, np.ndarray, float, float | None]:
    """Apply scenario assumptions for one forecast month.

    Returns annualized expected returns, annualized covariance, annual
    inflation, and an optional monthly crash return.
    """

    period = scenario.period_for_month(month)
    inflation = scenario.inflation if scenario.inflation is not None else default_inflation
    if period is None:
        return base_mu, base_cov, inflation, None

    adjusted_mu = np.array(base_mu, dtype=float, copy=True)
    if period.return_override is not None:
        adjusted_mu = np.full_like(adjusted_mu, period.return_override, dtype=float)
    else:
        adjusted_mu = adjusted_mu + period.return_shift

    adjusted_cov = _adjust_covariance(
        base_cov,
        volatility_multiplier=period.volatility_multiplier,
        volatility_override=period.volatility_override,
        correlation_multiplier=period.correlation_multiplier,
    )
    inflation = period.inflation if period.inflation is not None else inflation
    return adjusted_mu, adjusted_cov, inflation, period.crash_return


def scenario_assumptions_for_month(
    base_mu: np.ndarray,
    base_cov: np.ndarray,
    scenario: MarketScenario,
    month: int,
    default_inflation: float,
    tickers: tuple[str, ...] | None = None,
    asset_profiles: dict[str, AssetProfile] | None = None,
) -> ScenarioMonthAssumptions:
    """Return factor-aware scenario assumptions for one forecast month."""

    mu, covariance, inflation, crash_return = adjust_assumptions_for_month(
        base_mu,
        base_cov,
        scenario,
        month,
        default_inflation,
    )
    default_probabilities = np.zeros_like(mu, dtype=float)

    if scenario.name == "great_depression_1929_style" and tickers:
        mu, covariance, crash_return, default_probabilities = (
            _apply_great_depression_profile_adjustments(
                mu,
                covariance,
                crash_return,
                month,
                tickers,
                asset_profiles or {},
            )
        )

    return ScenarioMonthAssumptions(
        expected_returns=mu,
        covariance=covariance,
        inflation=inflation,
        crash_returns=crash_return,
        default_probabilities=default_probabilities,
    )


def _apply_great_depression_profile_adjustments(
    mu: np.ndarray,
    covariance: np.ndarray,
    crash_return: float | None,
    month: int,
    tickers: tuple[str, ...],
    asset_profiles: dict[str, AssetProfile],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    adjusted_mu = np.array(mu, dtype=float, copy=True)
    crash_returns = (
        None
        if crash_return is None
        else np.full(len(tickers), float(crash_return), dtype=float)
    )
    volatility_multipliers = np.ones(len(tickers), dtype=float)
    default_probabilities = np.zeros(len(tickers), dtype=float)

    phase = _great_depression_phase(month)
    for index, ticker in enumerate(tickers):
        profile = asset_profiles.get(ticker, default_asset_profile())
        defensive_override = _defensive_asset_override(profile, phase)
        if defensive_override is not None:
            asset_mu, vol_multiplier, asset_crash, default_probability = defensive_override
            adjusted_mu[index] = asset_mu
            volatility_multipliers[index] = vol_multiplier
            if crash_returns is not None:
                crash_returns[index] = asset_crash
            default_probabilities[index] = default_probability
            continue

        damage = _great_depression_damage_multiplier(profile)
        volatility_multipliers[index] = _profile_volatility_multiplier(profile, damage)

        if phase == "false_recovery":
            adjusted_mu[index] = max(adjusted_mu[index], 0.0) / max(damage, 1.0)
        elif phase == "reflation_recovery":
            adjusted_mu[index] = max(adjusted_mu[index], 0.0) * _recovery_multiplier(profile, damage)
        elif adjusted_mu[index] < 0:
            adjusted_mu[index] *= damage

        if crash_returns is not None and crash_returns[index] < 0:
            crash_returns[index] = np.clip(crash_returns[index] * damage, -0.98, 0.50)

        default_probabilities[index] = _default_probability(profile, phase, damage)

    return (
        adjusted_mu,
        _scale_covariance_by_volatility_multipliers(covariance, volatility_multipliers),
        crash_returns,
        default_probabilities,
    )


def _great_depression_phase(month: int) -> str:
    if 1 <= month <= 3:
        return "bubble_peak"
    if 4 <= month <= 5:
        return "initial_crash"
    if 6 <= month <= 11:
        return "false_recovery"
    if 12 <= month <= 27:
        return "credit_contraction"
    if 28 <= month <= 39:
        return "industrial_depression"
    if 40 <= month <= 42:
        return "capitulation"
    if 43 <= month <= 60:
        return "reflation_recovery"
    return "normal"


def _defensive_asset_override(
    profile: AssetProfile,
    phase: str,
) -> tuple[float, float, float, float] | None:
    if profile.asset_class == "cash":
        return 0.01, 0.0, 0.0, 0.0
    if profile.asset_class == "government_bond_short":
        return 0.025, 0.05, 0.0, 0.0
    if profile.asset_class == "government_bond_long":
        if phase in {"credit_contraction", "industrial_depression", "capitulation"}:
            return 0.14, 0.12, 0.0, 0.0
        if phase == "reflation_recovery":
            return -0.04, 0.20, -0.01, 0.0
        return 0.04, 0.10, 0.0, 0.0
    if profile.asset_class == "corporate_bond_ig":
        if phase in {"initial_crash", "credit_contraction", "industrial_depression", "capitulation"}:
            return -0.04, 0.18, -0.01, 0.0
        return 0.05, 0.15, 0.0, 0.0
    if profile.asset_class == "gold":
        if phase in {"credit_contraction", "industrial_depression", "capitulation"}:
            return 0.18, 0.80, 0.015, 0.0
        if phase == "reflation_recovery":
            return -0.02, 0.70, 0.0, 0.0
        return 0.06, 0.70, 0.0, 0.0
    return None


def _great_depression_damage_multiplier(profile: AssetProfile) -> float:
    multiplier = 1.0
    multiplier *= {
        "developed_equity": 0.95,
        "emerging_market_equity": 1.25,
        "small_cap_equity": 1.30,
        "mega_cap_quality_tech": 0.85,
        "high_yield_bond": 1.20,
        "gold_miner": 0.95,
        "real_estate": 0.85,
        "reit": 1.25,
        "crypto": 1.65,
        "commodity": 1.10,
    }.get(profile.asset_class, 1.0)
    multiplier *= {
        "banks_brokers_lending": 1.45,
        "insurance": 1.10,
        "reits_real_estate_homebuilders": 1.30,
        "autos_durable_goods": 1.40,
        "consumer_discretionary_luxury": 1.25,
        "travel_airlines_leisure": 1.45,
        "industrials_machinery_manufacturing": 1.25,
        "materials_chemicals_steel": 1.25,
        "energy": 1.05,
        "semiconductors": 1.35,
        "software_cloud_ai": 1.15,
        "mega_cap_quality_tech": 0.85,
        "consumer_staples": 0.65,
        "healthcare": 0.70,
        "utilities": 0.70,
        "telecom": 0.90,
        "defense": 0.80,
    }.get(profile.sector, 1.0)
    multiplier *= {
        "defensive": 0.75,
        "cyclical": 1.15,
        "extremely_cyclical": 1.40,
        "speculative": 1.55,
    }.get(profile.risk_profile, 1.0)
    multiplier *= {
        "low_debt_net_cash": 0.82,
        "high": 1.25,
        "distressed": 1.70,
    }.get(profile.leverage, 1.0)
    multiplier *= {
        "high": 0.88,
        "weak": 1.15,
        "unprofitable": 1.40,
    }.get(profile.profitability, 1.0)
    multiplier *= {
        "cheap": 0.90,
        "expensive": 1.15,
        "bubble": 1.40,
    }.get(profile.valuation, 1.0)
    multiplier *= {
        "low": 0.95,
        "high": 1.15,
        "extreme": 1.35,
    }.get(profile.trade_exposure, 1.0)
    multiplier *= {
        "self_funding": 0.85,
        "needs_capital_markets": 1.25,
        "constant_refinancing": 1.55,
    }.get(profile.funding_dependence, 1.0)
    return float(np.clip(multiplier, 0.25, 2.75))


def _profile_volatility_multiplier(profile: AssetProfile, damage: float) -> float:
    multiplier = 0.75 + damage * 0.45
    if profile.asset_class in {"crypto", "small_cap_equity", "high_yield_bond"}:
        multiplier *= 1.25
    if profile.risk_profile in {"speculative", "extremely_cyclical"}:
        multiplier *= 1.20
    if profile.risk_profile == "defensive":
        multiplier *= 0.75
    return float(np.clip(multiplier, 0.30, 2.30))


def _recovery_multiplier(profile: AssetProfile, damage: float) -> float:
    multiplier = 1.0
    if profile.asset_class in {"small_cap_equity", "emerging_market_equity"}:
        multiplier += 0.35
    if profile.sector in {
        "autos_durable_goods",
        "industrials_machinery_manufacturing",
        "materials_chemicals_steel",
        "semiconductors",
        "travel_airlines_leisure",
    }:
        multiplier += 0.20
    if profile.risk_profile in {"cyclical", "extremely_cyclical"}:
        multiplier += 0.15
    if profile.leverage in {"high", "distressed"} or profile.profitability == "unprofitable":
        multiplier *= 0.65
    if profile.risk_profile == "defensive":
        multiplier *= 0.80
    return float(np.clip(multiplier, 0.30, 1.75 + max(damage - 1, 0) * 0.15))


def _default_probability(profile: AssetProfile, phase: str, damage: float) -> float:
    if not profile.bankruptcy_enabled:
        return 0.0
    if profile.asset_class in {
        "cash",
        "government_bond_short",
        "government_bond_long",
        "gold",
        "corporate_bond_ig",
    }:
        return 0.0

    base_probability = {
        "credit_contraction": 0.0015,
        "industrial_depression": 0.0025,
        "capitulation": 0.0100,
        "reflation_recovery": 0.0008,
    }.get(phase, 0.0)
    if base_probability == 0:
        return 0.0

    multiplier = damage
    if profile.asset_class in {"crypto", "high_yield_bond"}:
        multiplier *= 1.5
    if profile.leverage == "high":
        multiplier *= 1.8
    elif profile.leverage == "distressed":
        multiplier *= 4.0
    if profile.profitability == "unprofitable":
        multiplier *= 2.0
    if profile.funding_dependence == "needs_capital_markets":
        multiplier *= 1.7
    elif profile.funding_dependence == "constant_refinancing":
        multiplier *= 3.0
    return float(np.clip(base_probability * multiplier, 0.0, 0.25))


def _scale_covariance_by_volatility_multipliers(
    covariance: np.ndarray,
    multipliers: np.ndarray,
) -> np.ndarray:
    scaled = np.array(covariance, dtype=float, copy=True)
    return scaled * np.outer(multipliers, multipliers)


def _adjust_covariance(
    covariance: np.ndarray,
    volatility_multiplier: float,
    volatility_override: float | None,
    correlation_multiplier: float,
) -> np.ndarray:
    covariance = np.array(covariance, dtype=float, copy=True)
    vol = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    if volatility_override is not None:
        vol = np.full_like(vol, volatility_override, dtype=float)
    else:
        vol = vol * volatility_multiplier

    with np.errstate(divide="ignore", invalid="ignore"):
        corr = covariance / np.outer(np.sqrt(np.diag(covariance)), np.sqrt(np.diag(covariance)))
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    off_diagonal = ~np.eye(corr.shape[0], dtype=bool)
    corr[off_diagonal] = np.clip(corr[off_diagonal] * correlation_multiplier, -0.99, 0.99)
    return np.outer(vol, vol) * corr


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)

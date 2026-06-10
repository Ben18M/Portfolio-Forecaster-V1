"""Optional tax adjustments, including a simple German capital gains model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TaxConfig:
    """Configuration for the simplified German tax model."""

    enabled: bool = False
    capital_gains_tax_rate: float = 0.25
    solidarity_surcharge_rate: float = 0.055
    church_tax_rate: float = 0.0
    annual_savers_allowance: float = 1_000.0


@dataclass(frozen=True)
class TaxSummary:
    """Aggregate tax adjustment summary for simulated final values."""

    mean_tax: float
    median_tax: float
    mean_after_tax_final_value: float
    median_after_tax_final_value: float


class GermanTaxModel:
    """Simple German tax model for liquidation at the forecast horizon.

    This model applies the capital gains tax, solidarity surcharge on the
    capital gains tax, optional church tax, and an annual saver's allowance.
    It does not model partial sales, fund-specific rules, loss carryforwards,
    Vorabpauschale, or individual tax circumstances.
    """

    def __init__(self, config: TaxConfig | None = None) -> None:
        self.config = config or TaxConfig()

    def tax_on_gain(self, gain: float, years: float) -> float:
        """Calculate tax due for one gain amount."""

        if not self.config.enabled or gain <= 0:
            return 0.0
        allowance = self.config.annual_savers_allowance * max(years, 0.0)
        taxable_gain = max(gain - allowance, 0.0)
        capital_tax = taxable_gain * self.config.capital_gains_tax_rate
        solidarity = capital_tax * self.config.solidarity_surcharge_rate
        church_tax = capital_tax * self.config.church_tax_rate
        return min(taxable_gain, capital_tax + solidarity + church_tax)

    def apply_to_final_values(
        self,
        final_values: np.ndarray,
        invested_basis: float,
        years: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return after-tax final values and tax amounts for each simulation."""

        if not self.config.enabled:
            taxes = np.zeros_like(final_values, dtype=float)
            return np.array(final_values, dtype=float, copy=True), taxes

        gains = np.maximum(np.array(final_values, dtype=float) - invested_basis, 0.0)
        allowance = self.config.annual_savers_allowance * max(years, 0.0)
        taxable_gains = np.maximum(gains - allowance, 0.0)
        capital_tax = taxable_gains * self.config.capital_gains_tax_rate
        taxes = capital_tax * (
            1 + self.config.solidarity_surcharge_rate + self.config.church_tax_rate
        )
        taxes = np.minimum(taxes, taxable_gains)
        return np.array(final_values, dtype=float) - taxes, taxes

    def summarize(
        self,
        final_values: np.ndarray,
        invested_basis: float,
        years: float,
    ) -> TaxSummary:
        """Summarize tax impact across simulations."""

        after_tax, taxes = self.apply_to_final_values(final_values, invested_basis, years)
        return TaxSummary(
            mean_tax=float(np.mean(taxes)),
            median_tax=float(np.median(taxes)),
            mean_after_tax_final_value=float(np.mean(after_tax)),
            median_after_tax_final_value=float(np.median(after_tax)),
        )

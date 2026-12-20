# src/lconrg/__init__.py
"""Levelised Cost of Energy calculator."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("lconrg-uk")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"

from .case import Case, load_case, load_json_without_duplicates, parse_case
from .cash import CashAccount, CashBalance, CashPosting, reconcile_cash
from .comparison import (
    ComparisonDecision,
    ComparisonMeasure,
    DCFComparisonBasis,
    DCFComparisonDecision,
    compare_results,
)
from .concessions import (
    ConcessionCashLine,
    ConcessionPeriod,
    ConcessionPeriodSettlement,
    ConcessionSettlement,
    ConcessionTerms,
    MonthlyConcessionCash,
    settle_concession,
)
from .contracts import (
    PowerAllocation,
    PowerCashLine,
    PowerContract,
    PowerContractInterval,
    PowerIntervalSettlement,
    PowerPriceIndex,
    PowerSettlement,
    settle_power_contracts,
)
from .curves import (
    DiscountCurve,
    DiscountedPayment,
    InflationCurve,
    PaymentAmount,
    discount_payment,
)
from .dated import (
    CashflowDates,
    InflationAuditRow,
    MonthlyPeriod,
    act_365f,
    monthly_periods,
)
from .dcf import (
    DCFBreakEvenCapacityRates,
    DCFBreakEvenTariffs,
    DCFProject,
    DCFResult,
    calculate_dcf,
    calculate_dcf_break_even_capacity_rates,
    calculate_dcf_break_even_tariffs,
)
from .fx import FxCurrencies, FxQuote, FxRates, FxValuation
from .market import MarketProfile, load_market_profile
from .measures import CapacityQuote, ProjectMeasure, calculate_measure
from .metered import (
    IntervalSettlement,
    MeteredInterval,
    MeteredSettlement,
    MonthlyMeteredCash,
    settle_metered_intervals,
)
from .portfolio import (
    PortfolioEntry,
    PortfolioResult,
    calculate_portfolio,
    load_portfolio,
)
from .project import ProjectCase, load_project
from .refresh import ComparisonOptions, ComparisonResult, compare_measures
from .replay import (
    MeasureRequest,
    ReplayInputs,
    capture_comparison_replay,
    capture_replay,
    load_replay,
)
from .reporting import (
    AnnualisedFixedCostBreakdown,
    FinanceDescription,
    annualised_fixed_cost_breakdown,
    describe_finance,
)
from .returns import IRRResult, ProjectReturns, calculate_returns
from .revenue import calculate_annual_revenue
from .scenario import (
    COST_LABELS,
    LIFECYCLE_COSTS,
    MAX_YEAR,
    MIN_YEAR,
    MONETARY_INPUTS,
    BreakEvenTariffs,
    FinancialAssumptions,
    LCOEResult,
    PlantSpec,
    PricingMetadata,
    Profile,
    Scenario,
    YearMapping,
    calculate_annual_cashflows,
    calculate_lcoe,
    calendar_year,
)
from .schedules import (
    RenewableEnergy,
    RenewableSchedule,
    ScheduleEnergy,
    ScheduleInterval,
    ScheduleSettlement,
    StorageEnergy,
    StorageSchedule,
    StorageSpec,
    ThermalEnergy,
    ThermalSchedule,
    settle_generation_schedule,
)
from .sensitivity import (
    DCFSensitivityAxis,
    DCFSensitivityPoint,
    calculate_dcf_sensitivity,
    calculate_dcf_switching_value,
)
from .shared_costs import SharedAnnualCosts

__all__ = [
    "PortfolioEntry",
    "PortfolioResult",
    "SharedAnnualCosts",
    "calculate_portfolio",
    "CapacityQuote",
    "ProjectMeasure",
    "calculate_measure",
    "load_portfolio",
    "ComparisonDecision",
    "ComparisonMeasure",
    "compare_results",
    "compare_measures",
    "AnnualisedFixedCostBreakdown",
    "FinanceDescription",
    "annualised_fixed_cost_breakdown",
    "describe_finance",
    "COST_LABELS",
    "LIFECYCLE_COSTS",
    "MAX_YEAR",
    "MIN_YEAR",
    "MONETARY_INPUTS",
    "Profile",
    "YearMapping",
    "calendar_year",
    "load_json_without_duplicates",
    "parse_case",
    "Case",
    "MeasureRequest",
    "ReplayInputs",
    "capture_replay",
    "capture_comparison_replay",
    "ComparisonOptions",
    "ComparisonResult",
    "load_replay",
    "ProjectCase",
    "BreakEvenTariffs",
    "FinancialAssumptions",
    "CashflowDates",
    "CashAccount",
    "CashBalance",
    "CashPosting",
    "reconcile_cash",
    "InflationAuditRow",
    "InflationCurve",
    "DiscountCurve",
    "DCFBreakEvenCapacityRates",
    "DCFBreakEvenTariffs",
    "DCFComparisonBasis",
    "DCFComparisonDecision",
    "DCFSensitivityAxis",
    "DCFSensitivityPoint",
    "DCFProject",
    "DCFResult",
    "IRRResult",
    "ProjectReturns",
    "DiscountedPayment",
    "PaymentAmount",
    "discount_payment",
    "MonthlyPeriod",
    "FxCurrencies",
    "FxQuote",
    "FxRates",
    "FxValuation",
    "act_365f",
    "monthly_periods",
    "LCOEResult",
    "MarketProfile",
    "IntervalSettlement",
    "MeteredInterval",
    "MeteredSettlement",
    "MonthlyMeteredCash",
    "settle_metered_intervals",
    "RenewableEnergy",
    "RenewableSchedule",
    "ScheduleEnergy",
    "ScheduleInterval",
    "ScheduleSettlement",
    "StorageEnergy",
    "StorageSchedule",
    "StorageSpec",
    "ThermalEnergy",
    "ThermalSchedule",
    "settle_generation_schedule",
    "ConcessionCashLine",
    "ConcessionPeriod",
    "ConcessionPeriodSettlement",
    "ConcessionSettlement",
    "ConcessionTerms",
    "MonthlyConcessionCash",
    "settle_concession",
    "PowerAllocation",
    "PowerCashLine",
    "PowerContract",
    "PowerContractInterval",
    "PowerIntervalSettlement",
    "PowerPriceIndex",
    "PowerSettlement",
    "settle_power_contracts",
    "PlantSpec",
    "PricingMetadata",
    "Scenario",
    "calculate_annual_cashflows",
    "calculate_annual_revenue",
    "calculate_dcf",
    "calculate_dcf_break_even_capacity_rates",
    "calculate_dcf_break_even_tariffs",
    "calculate_dcf_sensitivity",
    "calculate_dcf_switching_value",
    "calculate_returns",
    "calculate_lcoe",
    "load_case",
    "load_market_profile",
    "load_project",
]

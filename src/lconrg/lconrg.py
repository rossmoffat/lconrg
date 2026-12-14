"""Legacy Plant API for the Levelised Cost of eNeRGy.

.. deprecated::
   ``Plant`` and ``present_value_factor`` are deprecated and will be removed
   in a future major release. Use :func:`lconrg.calculate_lcoe` with
   :class:`lconrg.PlantSpec`, :class:`lconrg.Scenario` and
   :class:`lconrg.FinancialAssumptions` instead.
"""

import warnings
from collections import namedtuple
from datetime import date
from numbers import Real
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from .scenario import (
    FinancialAssumptions,
    LCOEResult,
    PlantSpec,
    Scenario,
    _annualised_fixed_cost,
    _build_ledger,
    calculate_lcoe,
    calendar_year,
)

NDArrayDate = npt.NDArray[np.datetime64]
NDArrayFloat = npt.NDArray[np.float64]
NDArrayInt = npt.NDArray[np.int32]
LegacyProfile = float | tuple[NDArrayDate, NDArrayFloat] | pd.Series


PLANT_DEPRECATION = (
    "Plant is deprecated and will be removed in a future major release; "
    "use lconrg.calculate_lcoe with PlantSpec/Scenario/FinancialAssumptions."
)
PRESENT_VALUE_DEPRECATION = (
    "present_value_factor is deprecated and will be removed in a future major "
    "release; use lconrg.calculate_lcoe, whose annual_cashflows include the "
    "discount factor."
)


class Plant:
    """A class to hold the information about the plant being modelled.

    .. deprecated::
       Use :func:`lconrg.calculate_lcoe` with :class:`lconrg.PlantSpec`,
       :class:`lconrg.Scenario` and :class:`lconrg.FinancialAssumptions`.
       ``Plant`` will be removed in a future major release.

    Inputs are checked when the plant is created. Changing attributes
    afterwards bypasses those checks.
    """

    def __init__(
        self,
        fuel: str,
        hhv_eff: float,
        availability: float | dict[date, float],
        cod_date: date,
        lifetime: int,
        net_capacity_mw: float | int,
        capital_cost: dict[date, float | int],
        fixed_opex_kgbp: float | int | dict[date, float | int],
        variable_opex_gbp_hr: float | int | dict[date, float | int],
        cost_base_date: date,
        discount_rate: float,
        fuel_carbon_intensity: float,
        carbon_capture_rate: float,
    ) -> None:
        """
        Object class for energy production plant.

        Parameters
        ----------
        fuel: str
            The fuel used by the plant.
        hhv_eff: float
            The HHV efficiency, a factor between 0 and 1.
        availability: float or dict of date, float
            The annual availability profile, a factor between 0 and 1.
            Provided either as a single figure to be repeated through
            the plant lifetime, or a profile of costs in a dictionary
            where the key is a date and the value is the availability
            factor.
        cod_date: date
            The Commercial Operations Date.
        lifetime: int
            Lifetime in full years.
        net_capacity_mw: float or int
            Net power output of the plant in HHV MW.
        capital_cost: dict of date, float or int
            A dictionary containing the capital cost profile, where key
            is a date and value is the Capital cost in kGBP.
        fixed_opex_kgbp: float or int or dict of date, float or int
            The fixed opex profile, provided as either an annual figure to be
            repeated through the plant lifetime, or a profile of costs in a
            dictionary where key is the date and value is the fixed cost. Both
            in kGBP.
        variable_opex_gbp_hr: float or int or dict of date, float or int
            The variable opex profile, provided as either an annual figure to
            be repeated through the plant lifetime, or a profile of costs in a
            dictionary where key is the date and value is the fixed cost.
            Both in GBP per hr.
        cost_base_date: date
            The base date for all costs.
        discount_rate: float
            The target discount rate for the investment.
        fuel_carbon_intensity: float
            The carbon intensity of the fuel in te/MWh.
        carbon_capture_rate: float
            The carbon capture rate as a factor between 0 and 1.

        Raises
        ------
        ValueError
            Where the HHV Efficiency or Availability Factor is negative or
            greater than 1
        """
        warnings.warn(PLANT_DEPRECATION, DeprecationWarning, stacklevel=2)
        if not 0 <= hhv_eff <= 1:
            raise ValueError("hhv_eff is out of range!")

        if isinstance(availability, dict):
            factors = list(availability.values())
        elif isinstance(availability, Real) and not isinstance(availability, bool):
            factors = [availability]
        else:
            factors = []  # build_profile raises TypeError for other types.
        if not all(0 <= factor <= 1 for factor in factors):
            raise ValueError("Availability factor is out of range!")

        self.fuel = fuel
        self.hhv_eff = hhv_eff
        self.cod = cod_date
        self.lifetime = lifetime
        self.availability = self.build_profile(availability, self.cod, self.lifetime)
        self.net_capacity_mw = float(net_capacity_mw)
        self.capital_cost = capital_cost
        self.fixed_opex_kgbp = self.build_profile(
            fixed_opex_kgbp, self.cod, self.lifetime
        )
        self.variable_opex_gbp_hr = self.build_profile(
            variable_opex_gbp_hr, self.cod, self.lifetime
        )
        self.cost_base = cost_base_date
        self.discount_rate = discount_rate
        self.fuel_carbon_intensity = fuel_carbon_intensity
        self.carbon_capture_rate = carbon_capture_rate
        self.date_range = np.arange(
            np.datetime64(self.cod, "Y"),
            np.datetime64(self.cod, "Y") + np.timedelta64(self.lifetime, "Y"),
            dtype="datetime64[Y]",
        )

    def calculate_scenario(
        self, scenario: Scenario, financial: FinancialAssumptions | None = None
    ) -> LCOEResult:
        """Run the scenario calculator using this plant's assumptions."""
        return calculate_lcoe(
            self._plant_spec(), scenario, financial or self._finance()
        )

    def _finance(self) -> FinancialAssumptions:
        return FinancialAssumptions(self.cost_base.year, self.discount_rate)

    def _plant_spec(self) -> PlantSpec:
        return PlantSpec(
            capacity_mw=self.net_capacity_mw,
            efficiency=self.hhv_eff,
            start_year=self.cod.year,
            lifetime_years=self.lifetime,
            availability=pd.Series(self.availability[1], index=self.availability[0]),
            capital_cost_gbp={
                key: value * 1000 for key, value in self.capital_cost.items()
            },
            fixed_opex_gbp=pd.Series(
                self.fixed_opex_kgbp[1] * 1000, index=self.fixed_opex_kgbp[0]
            ),
            variable_opex_gbp_per_hour=pd.Series(
                self.variable_opex_gbp_hr[1], index=self.variable_opex_gbp_hr[0]
            ),
            fuel_carbon_intensity_t_per_mwh=self.fuel_carbon_intensity,
            carbon_capture_rate=self.carbon_capture_rate,
        )

    def _legacy_profile(self, value: LegacyProfile) -> float | pd.Series:
        if isinstance(value, tuple):
            dates, amounts = value
            if np.isscalar(amounts):
                self.check_dates_tuple(value)
                return amounts
            value = pd.Series(amounts, index=dates)
        if isinstance(value, pd.Series):
            first = self.cod.year
            values = [(calendar_year(key), amount) for key, amount in value.items()]
            in_window = [
                (year, amount)
                for year, amount in values
                if first <= year < first + self.lifetime
            ]
            return pd.Series(
                [amount for _, amount in in_window],
                index=[year for year, _ in in_window],
                dtype=float,
            )
        return value

    def _legacy_scenario(
        self,
        load: LegacyProfile,
        fuel: LegacyProfile,
        carbon: LegacyProfile,
        storage: float,
        hours: float,
    ) -> Scenario:
        return Scenario(
            self._legacy_profile(load),
            self._legacy_profile(fuel),
            self._legacy_profile(carbon),
            storage,
            hours,
        )

    def _legacy_cashflows(self, ledger: pd.DataFrame, discounted: bool) -> pd.DataFrame:
        columns = {
            "capacity_mw": "capacity_mw",
            "generation_mwh": "production_GWth",
            "capital_gbp": "capital_kgbp",
            "fixed_opex_gbp": "fixed_opex_kgbp",
            "variable_opex_gbp": "variable_opex_kgbp",
            "fuel_gbp": "fuel_kgbp",
            "carbon_emissions_gbp": "carbon_emissions_kgbp",
            "carbon_transport_storage_gbp": "carbon_storage_kgbp",
        }
        result = ledger[list(columns)].rename(columns=columns)
        result.iloc[:, 1:] = result.iloc[:, 1:] / 1000
        if discounted:
            result = result.mul(ledger.discount_factor, axis=0)
        else:
            result.loc[ledger.capacity_mw == 0, result.columns.drop("capital_kgbp")] = (
                np.nan
            )
            result.loc[
                ~ledger.index.isin([calendar_year(key) for key in self.capital_cost]),
                "capital_kgbp",
            ] = np.nan
        result.index = pd.to_datetime(result.index.astype(str), format="%Y")
        result.index.name = None
        return result

    def __str__(self) -> str:
        """
        Print string for plant class.

        Returns
        -------
        str
            Summary of Plant class
        """
        capex = ""

        for key, values in self.capital_cost.items():
            capex += f"        {key:%Y}: {values}\n"

        opex_list = [
            f"        {year}" + f": {self.fixed_opex_kgbp[1][i]}\n"
            for i, year in enumerate(self.fixed_opex_kgbp[0])
        ]
        opex = "".join(opex_list)

        return (
            f"Plant(Fuel: {self.fuel}\n"
            + f"      HHV Efficiency: {self.hhv_eff:.2%}\n"
            + "      Average Availability Factor: "
            + f"{np.mean(self.availability[1]):.2%}\n"
            + f"      COD Date: {self.cod:%d-%b-%Y}\n"
            + f"      Expected Lifetime: {self.lifetime} years\n"
            + f"      Net Capacity: {int(self.net_capacity_mw)} MW\n"
            + "      Capital Cost (£/kW): "
            + f"{(sum(self.capital_cost.values()) / self.net_capacity_mw)}\n"
            + f"      Capital Cost (£k): {sum(self.capital_cost.values())}\n"
            + f"{capex}"
            + "      Fixed Operating Costs (£k):\n"
            + f"{opex}"
            + "      Variable Opex (£ per hour): "
            + f"{np.mean(self.variable_opex_gbp_hr[1])}\n"
            + f"      Cost Base Date: {self.cost_base:%d-%b-%Y}\n"
            + f"      Discount Rate: {self.discount_rate:.2%}\n"
            + f"      Fuel Carbon Intensity: {self.fuel_carbon_intensity}te/MWh\n"
            + f"      Carbon Capture Rate: {self.carbon_capture_rate:.1%}"
        )

    def build_profile(
        self,
        num: float | int | dict[date, float | int],
        start_date: date,
        years: int,
    ) -> tuple[NDArrayDate, NDArrayFloat]:
        """
        Check input and return profile of prices.

        Parameters
        ----------
        num: float or int or dict of date, float or int
            The values to be used for the profile. Can either be a dict
            with keys of date and value, or can be a single float which
            is used to build a flat profile.
        start_date: date
            The first date for the profile.
        years: int
            The number of years to include in the profile.

        Returns
        -------
        Tuple of NDArrayDate, NDArrayFloat
            Two numpy ndarrays, the first containing year in
            numpy.datetime64 and the second values.

        Raises
        ------
        AttributeError
            The dates in the dict don't match the expected lifetime
            of the Plant.
        TypeError
            The input type is neither a float, nor a Tuple.
        """
        date_range = np.arange(
            np.datetime64(start_date, "Y"),
            np.datetime64(start_date, "Y") + np.timedelta64(years, "Y"),
            dtype="datetime64[Y]",
        )
        if type(num) is dict:
            by_year = {key.year: value for key, value in num.items()}
            expected = date_range.astype("int64") + 1970
            if len(by_year) != len(num) or set(by_year) != set(expected):
                raise AttributeError("Input doesn't match plant lifetime!")
            return date_range, np.array(
                [by_year[year] for year in expected], dtype=float
            )

        elif type(num) is float:
            return (date_range, np.full(years, num))

        elif type(num) is int:
            return (date_range, np.full(years, float(num)))

        else:
            raise TypeError(f"Unexpected type: {type(num)}")

    def check_dates_tuple(
        self, data: tuple[date, float] | tuple[NDArrayDate, NDArrayFloat]
    ) -> None:
        """
        Check a tuple of numpy arrays for date alignment.

        Parameters
        ----------
        data: tuple of date, float
            The tuple to be checked.

        Returns
        -------
        None

        Raises
        ------
        AttributeError
            The dates in the Tuple don't match the expected
            lifetime of the Plant.
        """
        if np.all(data[0] != self.date_range):
            raise AttributeError("Input doesn't match plant lifetime!")
        else:
            return None

    def check_dates_series(self, data: pd.Series) -> None:
        """
        Check a pandas series for date alignment.

        Parameters
        ----------
        data : pd.Series
            The pandas series to be checked. Expected to have index of dates.

        Returns
        -------
        None

        Raises
        ------
        AttributeError
            If the dates in the series don't match the expected lifetime of
            the Plant.

        """
        if np.all(data.index != self.date_range):
            raise AttributeError("Input doesn't match plant lifetime!")
        else:
            return None

    def energy_production_profile(
        self,
        load_factors: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        hours_in_year: int = 8760,
    ) -> tuple[NDArrayDate, NDArrayFloat]:
        """
        Calculate the energy production per year in GWh HHV.

        Parameters
        ----------
        load_factors : float or tuple of NDArrayDate, NDArrayFloat
            Factor representing % of running in the year. Can be either a
            single figure which is applied to each year or a profile in
            the form of a Tuple of two numpy arrays, the first containing
            the date, the second the load factors.
        hours_in_year : int
            Number of hours in a year. Defaults to 8760.

        Returns
        -------
        tuple
            Two numpy arrays, first showing dates and the second showing
            generation in GWh.

        Raises
        ------
        TypeError
            If the load_factors is neither a float nor a tuple.
        """
        if isinstance(load_factors, tuple):
            self.check_dates_tuple(load_factors)
            load_factor: Any = load_factors[1]
        elif isinstance(load_factors, float):
            load_factor = load_factors
        elif isinstance(load_factors, pd.Series):
            load_factor = self.pd_series_to_daterange_tuple(load_factors)
            load_factor = load_factor[1]
        else:
            raise TypeError()

        self.check_dates_tuple(self.availability)
        availability = self.availability[1]

        return (
            self.date_range,
            np.full(
                self.lifetime,
                (
                    self.net_capacity_mw
                    * load_factor
                    * availability
                    * hours_in_year
                    / 1000
                ),
            ),
        )

    def fuel_costs_profile(
        self,
        fuel_prices: float | int | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        load_factors: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        hours_in_year: int = 8760,
    ) -> tuple[NDArrayDate, NDArrayFloat]:
        """
        Calculate an annual fuel costs profile in kGBP.

        Parameters
        ----------
        fuel_prices : Union[float, Tuple]
            Factor representing cost of fuel in GBP/HHV MWh. Can be either a single
            figure which is applied to each year or a profile in the form of a Tuple
            of two numpy arrays, the first containing the date, the second the fuel
            prices.
        load_factors : Union[float, Tuple]
            Factor representing % of running in the year. Can be either a single
            figure which is applied to each year or a profile in the form of a Tuple
            of two numpy arrays, the first containing the date, the second the load
            factors.
        hours_in_year : int
            Number of hours in a year. Defaults to 8760.

        Returns
        -------
        Tuple
            Two numpy arrays, first showing dates and the second showing fuel costs
            in kGBP.

        Raises
        ------
        TypeError
            If the fuel_prices or load_factors are neither a float nor a tuple.
        """
        if isinstance(fuel_prices, tuple):
            self.check_dates_tuple(fuel_prices)
            fuel_price: Any = fuel_prices[1]
        elif isinstance(fuel_prices, float):
            fuel_price = fuel_prices
        elif isinstance(fuel_prices, int):
            fuel_price = float(fuel_prices)
        elif isinstance(fuel_prices, pd.Series):
            fuel_price = self.pd_series_to_daterange_tuple(fuel_prices)
            fuel_price = fuel_price[1]
        else:
            raise TypeError()

        if isinstance(load_factors, tuple):
            self.check_dates_tuple(load_factors)
            load_factor: Any = load_factors[1]
        elif isinstance(load_factors, float):
            load_factor = load_factors
        elif isinstance(load_factors, pd.Series):
            load_factor = self.pd_series_to_daterange_tuple(load_factors)
            load_factor = load_factor[1]
        else:
            raise TypeError()

        self.check_dates_tuple(self.availability)
        availability = self.availability[1]

        return (
            self.date_range,
            np.full(
                self.lifetime,
                fuel_price
                * hours_in_year
                * load_factor
                * availability
                * self.net_capacity_mw
                / self.hhv_eff
                / 1000,
            ),
        )

    def carbon_cost_profile(
        self,
        carbon_prices: float | int | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        load_factors: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        co2_transport_storage_cost: float | int,
        hours_in_year: int = 8760,
    ) -> tuple[NDArrayDate, NDArrayFloat, NDArrayFloat]:
        """
        Calculate annual carbon cost profiles for emission and storage in kGBP.

        Parameters
        ----------
        carbon_prices : float or int or tuple of NDArrayDate, NDArrayFloat
            Factor representing cost to emit carbon in GBP/te. Can be either a
            single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the date,
            the second the carbon prices.
        load_factors : float or tuple of NDArrayDate, NDArrayFloat
            Factor representing % of running in the year. Can be either a
            single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the date,
            the second the load factors.
        co2_transport_storage_cost : float
            Cost to transport and store carbon in GBP/te.
        hours_in_year : int
            Number of hours in a year. Defaults to 8760.

        Returns
        -------
        Tuple
            Three numpy arrays, first showing dates, second showing cost of
            emissions in kGBP, third showing cost of storage in kGBP.

        Raises
        ------
        TypeError
            If the carbon_prices or load_factors are neither a float nor a tuple.
        """
        if isinstance(carbon_prices, tuple):
            self.check_dates_tuple(carbon_prices)
            carbon_price: Any = carbon_prices[1]
        elif isinstance(carbon_prices, float):
            carbon_price = carbon_prices
        elif isinstance(carbon_prices, int):
            carbon_price = float(carbon_prices)
        elif isinstance(carbon_prices, pd.Series):
            carbon_price = self.pd_series_to_daterange_tuple(carbon_prices)
            carbon_price = carbon_price[1]
        else:
            raise TypeError()

        if isinstance(load_factors, tuple):
            self.check_dates_tuple(load_factors)
            load_factor: Any = load_factors[1]
        elif isinstance(load_factors, float):
            load_factor = load_factors
        elif isinstance(load_factors, pd.Series):
            load_factor = self.pd_series_to_daterange_tuple(load_factors)
            load_factor = load_factor[1]
        else:
            raise TypeError()

        self.check_dates_tuple(self.availability)
        availability = self.availability[1]

        return (
            self.date_range,
            np.full(
                self.lifetime,
                carbon_price
                * hours_in_year
                * load_factor
                * availability
                * (self.fuel_carbon_intensity / self.hhv_eff)
                * (1 - self.carbon_capture_rate)
                * self.net_capacity_mw
                / 1000,
            ),
            np.full(
                self.lifetime,
                co2_transport_storage_cost
                * hours_in_year
                * load_factor
                * availability
                * (self.fuel_carbon_intensity / self.hhv_eff)
                * self.carbon_capture_rate
                * self.net_capacity_mw
                / 1000,
            ),
        )

    def variable_cost_profile(
        self,
        load_factors: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        hours_in_year: int = 8760,
    ) -> tuple[NDArrayDate, NDArrayFloat]:
        """
        Calculate annual variable cost in kGBP.

        Parameters
        ----------
        load_factors: float or tuple of NDArrayDate, NDArrayFloat
            Factor representing % of running in the year.  Can be either a
            single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the
            date, the second the load factors.
        hours_in_year: int
            Number of hours in a year. Defaults to 8760.

        Returns
        -------
        Tuple
            Two numpy arrays, first showing dates and the second showing
            variable costs in kGBP.

        Raises
        ------
        TypeError
            If the load_factors is neither a float nor a tuple.
        """
        if isinstance(load_factors, tuple):
            self.check_dates_tuple(load_factors)
            load_factor: Any = load_factors[1]
        elif isinstance(load_factors, float):
            load_factor = load_factors
        elif isinstance(load_factors, pd.Series):
            load_factor = self.pd_series_to_daterange_tuple(load_factors)
            load_factor = load_factor[1]
        else:
            raise TypeError()

        self.check_dates_tuple(self.availability)
        availability = self.availability[1]

        self.check_dates_tuple(self.variable_opex_gbp_hr)
        variable_cost = self.variable_opex_gbp_hr[1]

        return (
            self.date_range,
            np.full(
                self.lifetime,
                variable_cost * load_factor * availability * hours_in_year / 1000,
            ),
        )

    def fixed_cost_profile(
        self,
    ) -> tuple[NDArrayDate, NDArrayFloat]:
        """
        Calculate annual fixed cost in kGBP.

        Returns
        -------
        Tuple of NDArrayDate, NDArrayFloat

        """
        self.check_dates_tuple(self.fixed_opex_kgbp)
        fixed_cost = self.fixed_opex_kgbp[1]

        return (
            self.date_range,
            np.full(self.lifetime, fixed_cost),
        )

    def build_cashflows(
        self,
        load_factors: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        fuel_prices: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        carbon_prices: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        co2_transport_storage_cost: float,
        hours_in_year: int = 8760,
    ) -> pd.DataFrame:
        """
        Build a profile of annual cashflows for the Plant class.

        Parameters
        ----------
        load_factors: float or pandas.Series with datetime index
            Factor representing % of running in the year.  Can be either a
            single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the
            date, the second the load factors.
        fuel_prices: float or pandas.Series with datetime index
            Factor representing cost of fuel in GBP/HHV MWh.  Can be either a
            single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the date,
            the second the fuel prices.
        carbon_prices: float or pandas.Series with datetime index
            Factor representing cost to emit carbon in GBP/te.  Can be either
            a single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the date,
            the second the carbon prices.
        co2_transport_storage_cost: float
            Cost to transport and store carbon in GBP/te.
        hours_in_year: int
            Number of hours in a year. Defaults to 8760.

        Returns
        -------
        pd.DataFrame
            A Pandas Dataframe indexed by year including cashflows
            for Capital, Fixed, Variable, Fuel and Carbon costs.
        """
        scenario = self._legacy_scenario(
            load_factors,
            fuel_prices,
            carbon_prices,
            co2_transport_storage_cost,
            hours_in_year,
        )
        ledger = _build_ledger(self._plant_spec(), scenario, self._finance())
        return self._legacy_cashflows(ledger, discounted=False)

    def build_pv_cashflows(
        self,
        load_factors: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        fuel_prices: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        carbon_prices: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        co2_transport_storage_cost: float,
        hours_in_year: int = 8760,
    ) -> pd.DataFrame:
        """
        Build a profile of present value cashflows for the Plant class.

        Parameters
        ----------
        load_factors: float or Tuple of NDArrayDate, NDArrayFloat
            Factor representing % of running in the year.  Can be either a
            single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the
            date, the second the load factors.
        fuel_prices: float or Tuple of NDArrayDate, NDArrayFloat
            Factor representing cost of fuel in GBP/HHV MWh.  Can be either a
            single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the date,
            the second the fuel prices.
        carbon_prices: float or Tuple of NDArrayDate, NDArrayFloat
            Factor representing cost to emit carbon in GBP/te.  Can be either
            a single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the date,
            the second the carbon prices.
        co2_transport_storage_cost: float
            Cost to transport and store carbon in GBP/te.
        hours_in_year: int
            Number of hours in a year. Defaults to 8760.

        Returns
        -------
        pd.DataFrame
            A Pandas Dataframe indexed by year including cashflows
            for Capital, Fixed, Variable, Fuel and Carbon costs.
        """
        scenario = self._legacy_scenario(
            load_factors,
            fuel_prices,
            carbon_prices,
            co2_transport_storage_cost,
            hours_in_year,
        )
        ledger = _build_ledger(self._plant_spec(), scenario, self._finance())
        return self._legacy_cashflows(ledger, discounted=True)

    def calculate_lcoe(
        self,
        load_factors: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        fuel_prices: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        carbon_prices: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        co2_transport_storage_cost: float,
        hours_in_year: int = 8760,
    ) -> tuple:
        """
        Calculate the Levelised Cost of Energy.

        Parameters
        ----------
        load_factors: float or Tuple of NDArrayDate, NDArrayFloat
            Factor representing % of running in the year.  Can be either a
            single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the
            date, the second the load factors.
        fuel_prices: float or Tuple of NDArrayDate, NDArrayFloat
            Factor representing cost of fuel in GBP/HHV MWh.  Can be either a
            single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the date,
            the second the fuel prices.
        carbon_prices: float or Tuple of NDArrayDate, NDArrayFloat
            Factor representing cost to emit carbon in GBP/te.  Can be either
            a single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the date,
            the second the carbon prices.
        co2_transport_storage_cost: float
            Cost to transport and store carbon in GBP/te.
        hours_in_year: int
            Number of hours in a year. Defaults to 8760.

        Returns
        -------
        Tuple
            Calculated Levelised Cost of Energy, as a named tuple with
            fields in GBP/MWh (``*_gbp_mwh``) and GBP/kW-year (``*_gbp_kw``).

        Notes
        -----
        The ``lrmc_*`` fields are capital plus fixed O&M, and the ``srmc_*``
        fields are the variable components: variable O&M, fuel, carbon
        emissions and CO2 storage. This split differs from the usual
        economic meaning of long-run and short-run marginal cost, where the
        long-run figure would include the variable costs too.
        """
        scenario = self._legacy_scenario(
            load_factors,
            fuel_prices,
            carbon_prices,
            co2_transport_storage_cost,
            hours_in_year,
        )
        result = self.calculate_scenario(scenario)
        full = result.cost_breakdown_gbp_per_mwh
        srmc = full.iloc[2:].sum()
        lrmc = full.iloc[:2].sum()
        ledger = result.annual_cashflows
        capacity_years = (ledger.capacity_mw * ledger.discount_factor).sum() * 1000
        full_cap = full * ledger.discounted_generation_mwh.sum() / capacity_years
        srmc_cap = full_cap.iloc[2:].sum()
        lrmc_cap = full_cap.iloc[:2].sum()

        LCONRG = namedtuple(
            "LCONRG",
            [
                "lcoe_gbp_mwh",
                "srmc_gbp_mwh",
                "lrmc_gbp_mwh",
                "capital_gbp_mwh",
                "fixed_opex_gbp_mwh",
                "variable_opex_gbp_mwh",
                "fuel_gbp_mwh",
                "carbon_emissions_gbp_mwh",
                "carbon_storage_gbp_mwh",
                "lcoe_gbp_kw",
                "srmc_gbp_kw",
                "lrmc_gbp_kw",
                "capital_gbp_kw",
                "fixed_opex_gbp_kw",
                "variable_opex_gbp_kw",
                "fuel_gbp_kw",
                "carbon_emissions_gbp_kw",
                "carbon_storage_gbp_kw",
            ],
        )
        return LCONRG(
            result.lcoe_gbp_per_mwh,
            srmc,
            lrmc,
            full.capital_gbp,
            full.fixed_opex_gbp,
            full.variable_opex_gbp,
            full.fuel_gbp,
            full.carbon_emissions_gbp,
            full.carbon_transport_storage_gbp,
            srmc_cap + lrmc_cap,
            srmc_cap,
            lrmc_cap,
            full_cap.capital_gbp,
            full_cap.fixed_opex_gbp,
            full_cap.variable_opex_gbp,
            full_cap.fuel_gbp,
            full_cap.carbon_emissions_gbp,
            full_cap.carbon_transport_storage_gbp,
        )

    def calculate_annual_lcoe(
        self,
        load_factors: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        fuel_prices: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        carbon_prices: float | tuple[NDArrayDate, NDArrayFloat] | pd.Series,
        co2_transport_storage_cost: float,
        hours_in_year: int = 8760,
    ) -> pd.Series:
        """
        Calculate an annual profile of Levelised Cost of Energy.

        Parameters
        ----------
        load_factors: float or Tuple of NDArrayDate, NDArrayFloat
            Factor representing % of running in the year.  Can be either a
            single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the
            date, the second the load factors.
        fuel_prices: float or Tuple of NDArrayDate, NDArrayFloat
            Factor representing cost of fuel in GBP/HHV MWh.  Can be either a
            single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the date,
            the second the fuel prices.
        carbon_prices: float or Tuple of NDArrayDate, NDArrayFloat
            Factor representing cost to emit carbon in GBP/te.  Can be either
            a single figure which is applied to each year or a profile in the
            form of a Tuple of two numpy arrays, the first containing the date,
            the second the carbon prices.
        co2_transport_storage_cost: float
            Cost to transport and store carbon in GBP/te.
        hours_in_year: int
            Number of hours in a year. Defaults to 8760.

        Returns
        -------
        pd.DataFrame
            A profile of annual Levelised Cost of Energy.
        """
        scenario = self._legacy_scenario(
            load_factors,
            fuel_prices,
            carbon_prices,
            co2_transport_storage_cost,
            hours_in_year,
        )
        annual = self.calculate_scenario(scenario).annual_lcoe_gbp_per_mwh.copy()
        annual.index = pd.to_datetime(annual.index.astype(str), format="%Y")
        annual.index.name = None
        return annual.rename(None)

    def calculate_kw_cost(self) -> float:
        """Return annualised capital and fixed operating cost in GBP/kW-year."""
        ledger = _build_ledger(self._plant_spec(), Scenario(0), self._finance())
        return _annualised_fixed_cost(ledger)

    def pd_series_to_daterange_tuple(
        self, series: pd.Series
    ) -> tuple[NDArrayDate, NDArrayFloat]:
        """
        Convert a pandas series to a tuple of numpy arrays.

        Parameters
        ----------
        series: pd.Series
            The pandas series to be converted.

        Returns
        -------
        Tuple
            A tuple of numpy arrays, the first containing the date and the
            second the values.
        """
        series = series[series.index.isin(self.date_range)]
        return (
            (series.index.to_numpy().astype("datetime64[Y]")),
            np.array(series.values),
        )


def present_value_factor(
    base_date: date,
    discount_rate: float,
    no_of_years: int = 50,
) -> tuple[NDArrayDate, NDArrayFloat]:
    """
    Create an annual discount factor profile.

    .. deprecated::
       Use :func:`lconrg.calculate_lcoe`; its ``annual_cashflows`` include
       the discount factor for every year.

    Parameters
    ----------
    base_date: date
        The base date for the calculation of Present Value factors.
    discount_rate: float
        The annual discount rate to use.
    no_of_years: int
        The number of years to be included. Defaults to 50.

    Returns
    -------
    Tuple
        A pair of numpy arrays, the first representing the date and the second
        the corresponding discount factor.
    """
    warnings.warn(PRESENT_VALUE_DEPRECATION, DeprecationWarning, stacklevel=2)
    date_range: NDArrayDate = np.arange(
        np.datetime64(base_date, "Y"),
        np.datetime64(base_date, "Y") + np.timedelta64(no_of_years, "Y"),
        dtype="datetime64[Y]",
    )

    data: NDArrayFloat = np.full(
        no_of_years,
        1
        / ((1 + discount_rate) ** np.int32(date_range - np.datetime64(base_date, "Y"))),
    )

    return (date_range, data)

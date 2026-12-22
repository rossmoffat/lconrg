"""Reconcile an annual coverage and gearing case using the installed public API."""

from math import isclose

from lconrg import size_debt


def main() -> None:
    """Check the funded debt, annual service, and balances against fractions."""
    result = size_debt(
        (66, 66),
        annual_rate=0.10,
        target_dscr=1.20,
        minimum_dscr=1.20,
        eligible_cost=150,
        gearing_cap=0.60,
        tenor=2,
    )
    if not (
        result.status == "converged"
        and result.limiting_constraints == ("gearing",)
        and result.debt == result.gearing_limit == 90
        and isclose(result.unconstrained_pv, 1050 / 11, rel_tol=0, abs_tol=1e-8)
    ):
        raise RuntimeError("Debt capacity does not match the independent control.")

    expected = ((90, 9, 300 / 7, 330 / 7), (330 / 7, 33 / 7, 330 / 7, 0))
    for row, balance in zip(result.periods, expected, strict=True):
        cash = (row.opening_debt, row.interest, row.principal, row.closing_debt)
        if (
            any(
                not isclose(a, b, rel_tol=0, abs_tol=1e-8)
                for a, b in zip(cash, balance, strict=True)
            )
            or not isclose(row.service, 363 / 7, rel_tol=0, abs_tol=1e-8)
            or row.service_limit != 55
            or row.dscr is None
            or not isclose(row.dscr, 14 / 11, rel_tol=0, abs_tol=1e-12)
        ):
            raise RuntimeError(f"Period {row.year} does not match the control.")

    print(
        f"Unconstrained PV £{result.unconstrained_pv:.8f}m. "
        f"Gearing limit and funded debt £{result.debt:.2f}m."
    )
    for row in result.periods:
        print(
            f"Year {row.year} pays £{row.service:.8f}m, "
            f"closes at £{row.closing_debt:.8f}m and covers service {row.dscr:.8f}x."
        )


if __name__ == "__main__":
    main()

"""Optional local HiGHS adapter for the dispatch solver boundary."""

from .dispatch import DispatchProblem, DispatchSolve, DispatchTermination, _number

_STATUS: dict[int, DispatchTermination] = {
    0: "optimal",
    1: "limit",
    2: "infeasible",
    3: "unbounded",
}


def solve(
    problem: DispatchProblem, time_limit: float | None, node_limit: int | None
) -> DispatchSolve:
    """Encode the sparse profit maximization problem for scipy.optimize.milp."""
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp  # type: ignore[import-untyped]
        from scipy.sparse import coo_array  # type: ignore[import-untyped]
    except ModuleNotFoundError as exc:
        if exc.name != "scipy":
            raise
        raise ImportError(
            "Install lconrg-uk[dispatch] to use the HiGHS solver"
        ) from exc

    options = _options(time_limit, node_limit)
    options["presolve"] = problem.presolve
    data = []
    rows = []
    columns = []
    for row, constraint in enumerate(problem.constraints):
        for column, coefficient in constraint.terms:
            rows.append(row)
            columns.append(column)
            data.append(coefficient)
    matrix = coo_array(
        (data, (rows, columns)),
        shape=(len(problem.constraints), len(problem.variables)),
        dtype=float,
    ).tocsc()
    constraint_matrix = LinearConstraint(
        matrix,
        [row.lower for row in problem.constraints],
        [row.upper for row in problem.constraints],
    )
    try:
        result = milp(
            c=[-variable.profit for variable in problem.variables],
            integrality=[int(variable.integer) for variable in problem.variables],
            bounds=Bounds(
                [variable.lower for variable in problem.variables],
                [variable.upper for variable in problem.variables],
            ),
            constraints=constraint_matrix,
            options=options,
        )
        code = int(result.status)
        values = (
            tuple(map(float, result.x)) if code == 0 and result.x is not None else None
        )
        if code == 0 and values is None:
            return DispatchSolve(
                "solver_error", "HiGHS supplied no solution", status_code=code
            )
        message = str(result.message)
        termination = _STATUS.get(code, "solver_error")
        # SciPy uses status 2 for both native infeasibility and model errors.
        if code == 2 and "(HiGHS Status 8:" not in message:
            termination = "solver_error"
        # A native solution limit can surface as SciPy's generic status 4.
        if code == 4 and "(HiGHS Status 16:" in message:
            termination = "limit"
        return DispatchSolve(termination, message, values, code)
    except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
        return DispatchSolve("solver_error", str(exc))


def _options(
    time_limit: float | None, node_limit: int | None
) -> dict[str, float | bool]:
    options: dict[str, float | bool] = {"mip_rel_gap": 0.0}
    if time_limit is not None:
        time_limit = _number(time_limit)
        if time_limit <= 0:
            raise ValueError("Dispatch time_limit must be positive")
        options["time_limit"] = time_limit
    if node_limit is not None:
        if type(node_limit) is not int or not 0 <= node_limit <= 2**31 - 1:
            raise ValueError(
                "Dispatch node_limit must be a non-negative 32-bit integer"
            )
        options["node_limit"] = node_limit
    return options

import sympy as sp  # Don't import anymore libraries


def Unconstrained_Optimizer(fn, n_vars=1, minimize=True):
    """
    **Don't change any of the returns or parameters or variable names**

    Optimizes a univariate/multivariate function (given as a string) symbolically using gradient and Hessian.

    Parameters:
        function (str): Objective function that can have 1+ variables, variables must start from x_0, x_1 and so on, e.g. "(x_0 - 2)**2 + (x_1 - 3)**2"
        n_vars (int): Number of variables, default is 1
        minimize (bool): True for minimization, False for maximization, default is True

    Returns:
        tuple: (best_point, best_value) of type float rounded to 4 decimal points
    """
    # Define symbols
    variables = sp.symbols([f"x_{i}" for i in range(n_vars)])
    fn_expr = sp.sympify(fn)

    # Compute gradient and Hessian
    gradient = [sp.diff(fn_expr, var) for var in variables]
    hessian = sp.Matrix([[sp.diff(g, var) for var in variables] for g in gradient])
    critical_points = sp.solve(gradient, variables)
    best_point = None
    best_value = None
    # check if critical points is a dict
    if isinstance(critical_points, dict):
        critical_points = [tuple(critical_points[var] for var in variables)]

    for point in critical_points:
        subs = {variables[i]: point[i] for i in range(n_vars)}
        hessian_at_point = hessian.subs(subs)
        # eigenvals = hessian_at_point.eigenvals()
        # is_min = all(ev > 0 for ev in eigenvals)
        # is_max = all(ev < 0 for ev in eigenvals)
        # alternative way to check definiteness
        # using leading principal minors
        leading_minors = [hessian_at_point[:i, :i].det() for i in range(1, n_vars + 1)]
        is_min = all(minor > 0 for minor in leading_minors)
        is_max = all(((-1) ** (i + 1)) * leading_minors[i] > 0 for i in range(n_vars))

        if (minimize and is_min) or (not minimize and is_max):
            value_at_point = fn_expr.subs(subs)
            if (
                best_value is None
                or (minimize and value_at_point < best_value)
                or (not minimize and value_at_point > best_value)
            ):
                best_value = value_at_point
                # evaluate point to float
                best_value = float(best_value.evalf())
                best_point = list(float(point[i].evalf()) for i in range(n_vars))

    return best_point, best_value

    """personal nots 
    - when the eq has one solution and more than one variable 
      the function returns a dict else it returns a list of tuples    
    """


# Example usage:
if __name__ == "__main__":
    fn1 = "x_0**3 - x_0"
    best_point, best_value = Unconstrained_Optimizer(fn1, n_vars=1, minimize=True)
    print(f"Best Point: {best_point}, Best Value: {best_value}")
    fn2 = "20 * x_0 + 26 * x_1 + 4 * x_0 * x_1 - 4 * x_0**2 - 3 * x_1**2"
    best_point, best_value = Unconstrained_Optimizer(fn2, n_vars=2, minimize=False)
    print(f"Best Point: {best_point}, Best Value: {best_value}")

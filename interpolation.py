"""
interpolation.py  --  M2: Interpolation Engine
All four algorithms are written from scratch (only basic NumPy arrays are used).
SciPy is used ONLY in test_interpolation.py to cross-check the results.

Every method has the same signature:
    method(x_pts, y_pts, x_query) -> float (or array if x_query is an array)
The inputs are checked here too: x must be finite, unique and increasing, and the query
must lie inside the calibration range (interpolation only, no extrapolation) for ALL methods.
"""
import numpy as np


def _validate_nodes(x, y):
    """Direct input checks, so the maths never silently returns inf/nan."""
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1-D lists of numbers")
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) < 2:
        raise ValueError("At least 2 points are needed")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must contain only finite numbers (no NaN or inf)")
    dx = np.diff(x)
    if np.any(dx == 0):
        raise ValueError("Duplicate x-values found: every x must be unique")
    if np.any(dx < 0):
        raise ValueError("x-values must be sorted in increasing order")


def _prepare(x_pts, y_pts, x_query):
    x = np.asarray(x_pts, dtype=float)
    y = np.asarray(y_pts, dtype=float)
    _validate_nodes(x, y)
    q = np.asarray(x_query, dtype=float)
    if not np.all(np.isfinite(q)):
        raise ValueError("The query value must be a finite number")
    q1 = np.atleast_1d(q)
    _check_range(x, q1)  # all four methods are interpolation only
    return x, y, q1, q.ndim == 0


def _check_range(x, q):
    eps = 1e-12 * max(1.0, abs(x[-1] - x[0]))
    if np.any(q < x[0] - eps) or np.any(q > x[-1] + eps):
        raise ValueError(
            f"Query is outside the calibration range [{x[0]}, {x[-1]}] "
            "(interpolation only, no extrapolation)"
        )


def _return(result, scalar):
    return float(result[0]) if scalar else result


# ---------------------------------------------------------------- Lagrange
def lagrange(x_pts, y_pts, x_query):
    """P(x) = sum_i y_i * L_i(x),  L_i(x) = prod_{j!=i} (x - x_j)/(x_i - x_j)"""
    x, y, q, scalar = _prepare(x_pts, y_pts, x_query)
    n = len(x)
    result = np.zeros_like(q)
    for i in range(n):
        basis = np.ones_like(q)
        for j in range(n):
            if j != i:
                basis *= (q - x[j]) / (x[i] - x[j])
        result += y[i] * basis
    return _return(result, scalar)


# ------------------------------------------------- Newton divided difference
def newton_table(x_pts, y_pts):
    """
    Divided-difference table (n x n).
    Column 0 = y, column k = k-th divided differences.
    The Newton coefficients are the first row: table[0, :].
    """
    x = np.asarray(x_pts, dtype=float)
    y = np.asarray(y_pts, dtype=float)
    _validate_nodes(x, y)
    n = len(x)
    table = np.zeros((n, n))
    table[:, 0] = y
    for k in range(1, n):
        for i in range(n - k):
            table[i, k] = (table[i + 1, k - 1] - table[i, k - 1]) / (x[i + k] - x[i])
    return table


def newton(x_pts, y_pts, x_query):
    """P(x) = a0 + a1(x-x0) + a2(x-x0)(x-x1) + ...   (nested form)"""
    x, y, q, scalar = _prepare(x_pts, y_pts, x_query)
    coeffs = newton_table(x, y)[0, :]
    n = len(x)
    result = np.full_like(q, coeffs[n - 1])
    for k in range(n - 2, -1, -1):
        result = result * (q - x[k]) + coeffs[k]
    return _return(result, scalar)


# ---------------------------------------------------------- Linear piecewise
def linear_piecewise(x_pts, y_pts, x_query):
    """Straight line between each pair of neighbouring points."""
    x, y, q, scalar = _prepare(x_pts, y_pts, x_query)
    idx = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
    x0, x1 = x[idx], x[idx + 1]
    y0, y1 = y[idx], y[idx + 1]
    result = y0 + (y1 - y0) * (q - x0) / (x1 - x0)
    return _return(result, scalar)


# --------------------------------------------------------------- Cubic spline
def _solve_tridiagonal(a, b, c, d):
    """Thomas algorithm. a = lower, b = main, c = upper diagonal, d = RHS."""
    n = len(d)
    cp = np.zeros(n)
    dp = np.zeros(n)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    sol = np.zeros(n)
    sol[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        sol[i] = dp[i] - cp[i] * sol[i + 1]
    return sol


def spline_second_derivatives(x_pts, y_pts):
    """Natural spline: second derivative M = 0 at both ends."""
    x = np.asarray(x_pts, dtype=float)
    y = np.asarray(y_pts, dtype=float)
    n = len(x)
    M = np.zeros(n)
    if n <= 2:
        return M
    h = np.diff(x)
    slope = np.diff(y) / h
    m = n - 2  # interior unknowns M_1 .. M_{n-2}
    a = np.zeros(m)
    b = np.zeros(m)
    c = np.zeros(m)
    d = np.zeros(m)
    for i in range(m):
        a[i] = h[i]
        b[i] = 2 * (h[i] + h[i + 1])
        c[i] = h[i + 1]
        d[i] = 6 * (slope[i + 1] - slope[i])
    M[1:-1] = _solve_tridiagonal(a, b, c, d)
    return M


def cubic_spline(x_pts, y_pts, x_query):
    """Natural cubic spline."""
    x, y, q, scalar = _prepare(x_pts, y_pts, x_query)
    M = spline_second_derivatives(x, y)
    idx = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
    x0, x1 = x[idx], x[idx + 1]
    h = x1 - x0
    result = (
        M[idx] * (x1 - q) ** 3 / (6 * h)
        + M[idx + 1] * (q - x0) ** 3 / (6 * h)
        + (y[idx] / h - M[idx] * h / 6) * (x1 - q)
        + (y[idx + 1] / h - M[idx + 1] * h / 6) * (q - x0)
    )
    return _return(result, scalar)


METHODS = {
    "Lagrange": lagrange,
    "Newton": newton,
    "Linear Piecewise": linear_piecewise,
    "Cubic Spline": cubic_spline,
}

if __name__ == "__main__":
    xs = [0, 10, 20, 30]
    ys = [0.2, 10.5, 19.8, 30.4]
    for name, fn in METHODS.items():
        print(f"{name:18s} f(15) = {fn(xs, ys, 15):.6f}")
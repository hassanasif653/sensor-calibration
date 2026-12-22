"""
errors.py  --  M3: Error Analysis & Comparison

INTERIOR-POINT leave-one-out validation (not full leave-one-out).
An interpolating curve passes exactly through every known point, so the error AT the
known points is always 0. To judge a method honestly we remove one known point, predict
it from the rest, and compare with the real value.
Only the INNER points are tested (n - 2 of n points): if the first or last point is removed,
predicting it would need extrapolation, which is a different problem and is outside the
scope of an interpolation project. The app and the report say "interior-point leave-one-out".
"""
import numpy as np
import pandas as pd


def absolute_error(true, estimated):
    return np.abs(np.asarray(true, dtype=float) - np.asarray(estimated, dtype=float))


def relative_error_percent(true, estimated):
    """|true - est| / |true| * 100.  NaN where true == 0."""
    true = np.asarray(true, dtype=float)
    abs_err = absolute_error(true, estimated)
    out = np.full_like(abs_err, np.nan, dtype=float)
    nonzero = true != 0
    out[nonzero] = abs_err[nonzero] / np.abs(true[nonzero]) * 100
    return out


def rmse(errors):
    errors = np.asarray(errors, dtype=float)
    return float(np.sqrt(np.mean(errors ** 2)))


def mae(errors):
    return float(np.mean(np.abs(errors)))


def max_error(errors):
    return float(np.max(np.abs(errors)))


def loocv(method_fn, x_pts, y_pts):
    """
    Interior-point leave-one-out validation (tests n - 2 of the n points).
    Returns a DataFrame: x, actual, predicted, abs_error, rel_error_%.
    """
    x = np.asarray(x_pts, dtype=float)
    y = np.asarray(y_pts, dtype=float)
    if len(x) < 3:
        raise ValueError("Leave-one-out needs at least 3 points")
    rows = []
    for i in range(1, len(x) - 1):
        xs = np.delete(x, i)
        ys = np.delete(y, i)
        pred = float(method_fn(xs, ys, x[i]))
        rows.append((x[i], y[i], pred))
    df = pd.DataFrame(rows, columns=["x", "actual", "predicted"])
    df["abs_error"] = absolute_error(df["actual"], df["predicted"])
    df["rel_error_%"] = relative_error_percent(df["actual"], df["predicted"])
    return df


def method_metrics(method_fn, x_pts, y_pts):
    """RMSE / MAE / max error of one method from its LOOCV errors."""
    cv = loocv(method_fn, x_pts, y_pts)
    err = cv["abs_error"].to_numpy()
    return {"rmse": rmse(err), "mae": mae(err), "max_error": max_error(err)}, cv


def compare_methods(methods, x_pts, y_pts):
    """
    methods: dict name -> function.
    Returns (ranking DataFrame sorted by RMSE, dict name -> LOOCV DataFrame).
    """
    rows, cv_tables = [], {}
    for name, fn in methods.items():
        try:
            m, cv = method_metrics(fn, x_pts, y_pts)
        except Exception as exc:  # e.g. numerical blow-up
            rows.append({"Method": name, "RMSE": np.nan, "MAE": np.nan, "Max Error": np.nan})
            continue
        rows.append({"Method": name, "RMSE": m["rmse"], "MAE": m["mae"], "Max Error": m["max_error"]})
        cv_tables[name] = cv
    df = pd.DataFrame(rows).sort_values("RMSE", na_position="last").reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df, cv_tables
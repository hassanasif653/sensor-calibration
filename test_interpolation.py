"""
test_interpolation.py  --  M5: testing against SciPy
Run with:  python -m pytest -v      (or just: python test_interpolation.py)
"""
import os
import tempfile

import numpy as np
from scipy.interpolate import CubicSpline, interp1d
from scipy.interpolate import BarycentricInterpolator


def scipy_lagrange(x, y):
    return BarycentricInterpolator(x, y)

import data_input
import database
import errors
from interpolation import lagrange, newton, linear_piecewise, cubic_spline, newton_table

TOL = 1e-8
X = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
Y = np.array([0.4, 10.9, 20.1, 31.2, 39.5, 51.3])
Q = np.linspace(0, 50, 37)


def test_lagrange_matches_scipy():
    assert np.allclose(lagrange(X, Y, Q), scipy_lagrange(X, Y)(Q), atol=1e-6)


def test_newton_matches_lagrange_and_scipy():
    assert np.allclose(newton(X, Y, Q), lagrange(X, Y, Q), atol=TOL)
    assert np.allclose(newton(X, Y, Q), scipy_lagrange(X, Y)(Q), atol=1e-6)


def test_linear_matches_scipy():
    assert np.allclose(linear_piecewise(X, Y, Q), interp1d(X, Y)(Q), atol=TOL)


def test_cubic_spline_matches_scipy_natural():
    ref = CubicSpline(X, Y, bc_type="natural")(Q)
    assert np.allclose(cubic_spline(X, Y, Q), ref, atol=TOL)


def test_methods_pass_through_data_points():
    for fn in (lagrange, newton, linear_piecewise, cubic_spline):
        assert np.allclose(fn(X, Y, X), Y, atol=1e-8)


def test_scalar_in_scalar_out():
    assert isinstance(lagrange(X, Y, 15.0), float)
    assert abs(linear_piecewise([0, 10, 20, 30], [0.2, 10.5, 19.8, 30.4], 15) - 15.15) < 1e-12


def test_out_of_range_raises():
    for fn in (lagrange, newton, linear_piecewise, cubic_spline):
        try:
            fn(X, Y, 100)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_newton_table_first_column_is_y():
    t = newton_table(X, Y)
    assert np.allclose(t[:, 0], Y)


def test_random_datasets_against_scipy():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = int(rng.integers(4, 9))
        x = np.sort(rng.choice(np.arange(0, 100), n, replace=False)).astype(float)
        y = rng.normal(size=n) * 10
        q = np.linspace(x[0], x[-1], 25)
        assert np.allclose(cubic_spline(x, y, q), CubicSpline(x, y, bc_type="natural")(q), atol=1e-7)
        assert np.allclose(linear_piecewise(x, y, q), interp1d(x, y)(q), atol=1e-9)


def test_errors_basic():
    assert errors.absolute_error(10, 9.5) == 0.5
    assert np.isclose(errors.relative_error_percent([10.0], [9.5])[0], 5.0)
    e = np.array([1.0, -2.0, 2.0])
    assert np.isclose(errors.rmse(e), np.sqrt(3.0))
    assert np.isclose(errors.mae(e), 5 / 3)
    assert errors.max_error(e) == 2.0


def test_loocv_linear_data_has_zero_error():
    x = np.arange(0, 6, dtype=float)
    y = 2 * x + 1  # perfectly linear
    cv = errors.loocv(linear_piecewise, x, y)
    assert np.allclose(cv["abs_error"], 0, atol=1e-9)


def test_compare_methods_ranking():
    from interpolation import METHODS
    ranking, cv = errors.compare_methods(METHODS, X, Y)
    assert list(ranking["Rank"]) == [1, 2, 3, 4]
    assert ranking["RMSE"].is_monotonic_increasing


def test_data_cleaning():
    x, y, w = data_input.clean_pairs([3, 1, 2, 2, None], [30, 10, 20, 22, 5])
    assert list(x) == [1, 2, 3]
    assert np.allclose(y, [10, 21, 30])  # duplicate x=2 averaged
    assert len(w) >= 2
    try:
        data_input.clean_pairs([1, 2], [1, 2])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for < 3 points")


def test_database_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "t.db")
        database.init_db(path)
        ds = database.save_dataset("s1", "Temp", zip(X, Y), db_path=path)
        run = database.save_model_run(ds, "Lagrange", 0.1, 0.08, 0.2, [(15.0, 15.4)], db_path=path)
        assert len(database.get_points(ds, path)) == len(X)
        assert database.get_runs(ds, path)[0]["method"] == "Lagrange"
        assert database.get_estimations(run, path)[0]["estimated_value"] == 15.4
        database.delete_dataset(ds, path)  # cascade
        assert database.get_points(ds, path) == []
        assert database.get_estimations(run, path) == []


def test_invalid_nodes_rejected_by_every_method():
    bad_sets = {
        "duplicate x": ([0.0, 10.0, 10.0, 30.0], [1.0, 2.0, 3.0, 4.0]),
        "unsorted x": ([0.0, 20.0, 10.0, 30.0], [1.0, 2.0, 3.0, 4.0]),
        "nan in y": ([0.0, 10.0, 20.0, 30.0], [1.0, float("nan"), 3.0, 4.0]),
        "inf in x": ([0.0, 10.0, float("inf"), 30.0], [1.0, 2.0, 3.0, 4.0]),
    }
    for label, (x, y) in bad_sets.items():
        for fn in (lagrange, newton, linear_piecewise, cubic_spline):
            try:
                fn(x, y, 5.0)
            except ValueError:
                continue
            raise AssertionError(f"{fn.__name__} accepted bad input: {label}")
        try:
            newton_table(x, y)
        except ValueError:
            continue
        raise AssertionError(f"newton_table accepted bad input: {label}")


def test_non_finite_query_rejected():
    for fn in (lagrange, newton, linear_piecewise, cubic_spline):
        try:
            fn(X, Y, float("nan"))
        except ValueError:
            continue
        raise AssertionError("expected ValueError for a NaN query")


def test_csv_header_handling():
    headless = "0,0.4\n10,10.9\n20,20.1\n30,31.2\n"
    df = data_input.load_csv(headless)  # auto-detect: no header, no data lost
    assert len(df) == 4 and df.iloc[0].tolist() == [0.0, 0.4]
    with_header = "reference_value,sensor_reading\n0,0.4\n10,10.9\n20,20.1\n"
    df = data_input.load_csv(with_header)
    assert len(df) == 3 and df.iloc[0].tolist() == [0.0, 0.4]
    other_names = "ref,reading\n0,0.4\n10,10.9\n20,20.1\n"
    assert len(data_input.load_csv(other_names)) == 3
    assert len(data_input.load_csv(headless, header=False)) == 4
    assert len(data_input.load_csv(with_header, header=True)) == 3
    # forcing "no header" on a file that has one keeps the text row as NaN (cleaned later)
    forced = data_input.load_csv(with_header, header=False)
    assert len(forced) == 4 and forced.iloc[0].isna().all()
    import io
    assert len(data_input.load_csv(io.BytesIO(headless.encode()))) == 4  # file-like (Streamlit upload)


def test_database_direction_and_cross_validation():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "d.db")
        database.init_db(path)
        ds = database.save_dataset("s", "Temp", zip(X, Y), db_path=path)
        cv = errors.loocv(cubic_spline, X, Y)
        rows = list(zip(cv["x"], cv["actual"], cv["predicted"], cv["abs_error"]))
        run = database.save_model_run(ds, "Cubic Spline", 0.1, 0.1, 0.2, [(15.0, 15.0)],
                                      direction="reading_to_reference", cv_rows=rows, db_path=path)
        assert database.get_runs(ds, path)[0]["direction"] == "reading_to_reference"
        saved = database.get_cross_validation(run, path)
        assert len(saved) == len(X) - 2
        assert np.isclose(saved[0]["abs_error"], cv["abs_error"].iloc[0])
        database.delete_dataset(ds, path)
        assert database.get_cross_validation(run, path) == []


def test_old_database_is_migrated():
    import sqlite3
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "old.db")
        conn = sqlite3.connect(path)
        conn.executescript(
            "CREATE TABLE Dataset (dataset_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, "
            "sensor_type TEXT, created_at DATETIME);"
            "CREATE TABLE ModelRun (run_id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id INTEGER, "
            "method TEXT, rmse REAL, mae REAL, max_error REAL, run_at DATETIME);"
            "INSERT INTO Dataset (name) VALUES ('old');"
            "INSERT INTO ModelRun (dataset_id, method) VALUES (1, 'Lagrange');"
        )
        conn.commit()
        conn.close()
        database.init_db(path)  # must add the new column without losing data
        run = database.get_runs(1, path)[0]
        assert run["method"] == "Lagrange" and run["direction"] is None


def test_loocv_tests_only_interior_points():
    for n in (3, 5, 8):
        x = np.arange(n, dtype=float)
        y = x ** 2
        assert len(errors.loocv(linear_piecewise, x, y)) == n - 2


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nAll {len(tests)} tests passed.")
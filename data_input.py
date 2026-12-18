"""
data_input.py  --  M1: Data Input & Management
Manual entry / CSV import, validation (missing data, duplicate x, sorting).
"""
import numpy as np
import pandas as pd

REF_COL = "reference_value"
READ_COL = "sensor_reading"


def clean_pairs(x, y):
    """
    Validate and preprocess (x, y) pairs.
    Returns (x_array, y_array, warnings_list). Raises ValueError if unusable.
    - rows with missing / non-numeric values are dropped
    - duplicate x values are averaged
    - points are sorted by x
    """
    warnings = []
    df = pd.DataFrame({"x": pd.to_numeric(pd.Series(list(x)), errors="coerce"),
                       "y": pd.to_numeric(pd.Series(list(y)), errors="coerce")})
    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < before:
        warnings.append(f"{before - len(df)} row(s) with missing/invalid values were removed.")

    if df["x"].duplicated().any():
        n_dup = int(df["x"].duplicated().sum())
        df = df.groupby("x", as_index=False)["y"].mean()
        warnings.append(f"{n_dup} duplicate x-value(s) found; their readings were averaged.")

    if not df["x"].is_monotonic_increasing:
        warnings.append("Points were not sorted; they have been sorted by x.")
    df = df.sort_values("x").reset_index(drop=True)

    if len(df) < 3:
        raise ValueError("At least 3 valid calibration points are required.")
    return df["x"].to_numpy(float), df["y"].to_numpy(float), warnings


def load_csv(file_like):
    """
    Read a CSV with the reference value in the first column and the sensor reading
    in the second (header names are optional).
    Returns a DataFrame with columns reference_value, sensor_reading.
    """
    df = pd.read_csv(file_like)
    cols = {c.strip().lower(): c for c in df.columns}
    if REF_COL in cols and READ_COL in cols:
        df = df[[cols[REF_COL], cols[READ_COL]]]
    elif df.shape[1] >= 2:
        df = df.iloc[:, :2]
    else:
        raise ValueError("CSV needs two columns: reference value and sensor reading.")
    df.columns = [REF_COL, READ_COL]
    return df


def prepare(df, inverse=False):
    """
    DataFrame -> clean sorted arrays.
    inverse=False : input = reference value, output = sensor reading
                    (estimate what the sensor would read)
    inverse=True  : input = sensor reading, output = reference value
                    (find the corrected true value from a raw reading)
    """
    a, b = df[REF_COL], df[READ_COL]
    x, y = (b, a) if inverse else (a, b)
    return clean_pairs(x, y)
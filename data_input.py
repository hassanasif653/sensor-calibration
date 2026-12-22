"""
data_input.py  --  M1: Data Input & Management
Manual entry / CSV import, validation (missing data, duplicate x, sorting).
"""
import io

import numpy as np
import pandas as pd

REF_COL = "reference_value"
READ_COL = "sensor_reading"

# direction of a model run (also stored in the database)
DIRECTIONS = {
    "reference_to_reading": "Sensor reading from a reference value",
    "reading_to_reference": "Corrected value from a raw reading",
}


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


def _read_text(file_like):
    if isinstance(file_like, (str, bytes)) and not (isinstance(file_like, str) and "\n" in file_like):
        if isinstance(file_like, str):
            with open(file_like, "rb") as f:
                raw = f.read()
        else:
            raw = file_like
    elif hasattr(file_like, "getvalue"):
        raw = file_like.getvalue()
    elif hasattr(file_like, "read"):
        raw = file_like.read()
    else:
        raw = file_like
    return raw.decode("utf-8-sig") if isinstance(raw, bytes) else str(raw)


def load_csv(file_like, header="auto"):
    """
    Read a CSV with the reference value in the first column and the sensor reading
    in the second.

    header = "auto" : the first row is a header only if it is NOT all numbers
    header = True   : the first row is a header (names reference_value / sensor_reading
                      are used if present, otherwise the first two columns)
    header = False  : there is no header, the first row is data

    Returns a DataFrame with columns reference_value, sensor_reading.
    """
    text = _read_text(file_like)
    try:
        raw = pd.read_csv(io.StringIO(text), header=None, sep=None, engine="python",
                          dtype=str, skip_blank_lines=True)
    except Exception as exc:
        raise ValueError(f"The file is not a readable CSV ({exc}).")
    if raw.shape[0] == 0 or raw.shape[1] < 2:
        raise ValueError("CSV needs two columns: reference value and sensor reading.")
    raw = raw.apply(lambda col: col.str.strip())

    first_is_numbers = pd.to_numeric(raw.iloc[0], errors="coerce").notna().all()
    has_header = (not first_is_numbers) if header == "auto" else bool(header)

    if has_header:
        names = [str(n).lower() for n in raw.iloc[0]]
        body = raw.iloc[1:].reset_index(drop=True)
        if REF_COL in names and READ_COL in names:
            body = body[[names.index(REF_COL), names.index(READ_COL)]]
        else:
            body = body.iloc[:, :2]
    else:
        body = raw.iloc[:, :2]

    body.columns = [REF_COL, READ_COL]
    return body.apply(pd.to_numeric, errors="coerce").reset_index(drop=True)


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
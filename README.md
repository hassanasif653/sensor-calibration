# Sensor Calibration using Interpolation

Numerical Analysis (GSC 321), BSE-7/B, Bahria University Karachi.

A Streamlit web app that calibrates a sensor from experimental data. It takes pairs of
known reference values and raw sensor readings, builds interpolation models, estimates
readings between the measured points, and compares the accuracy of each method.

## Features

- Data input: manual table entry or CSV upload (with or without a header row)
- Data validation: missing values removed, duplicate x-values averaged, points sorted, at least 3 points
- Four interpolation methods written from scratch: Lagrange, Newton's Divided Difference
  (with the divided-difference table), Linear Piecewise, Natural Cubic Spline
- Two directions: sensor reading from a reference value, or corrected value from a raw reading
- Error analysis: absolute error, relative error (%), RMSE, MAE, max error
- Interior-point leave-one-out validation and a ranking of the methods (see the note below)
- Graphs: fitted curves, error plot, residual plot, Runge phenomenon demo
- Save and load sessions in SQLite, export tables as CSV
- Automatic tests that compare every method with SciPy

## Install

Python 3.10 or newer is needed.

```
pip install -r requirements.txt
```

Dependencies: numpy, scipy, pandas, plotly, streamlit (>= 1.50), pytest (tests only).
SciPy is used only to check our own algorithms in the tests.

## Run the app

```
streamlit run app.py
```

The app opens in the browser at http://localhost:8501. The theme is in `.streamlit/config.toml`,
so keep that folder next to `app.py`.

## CSV format

Two columns: the reference value first, the sensor reading second. A header row is optional.
The app can detect it automatically, or you can choose it in the Data tab.

With a header:

```
reference_value,sensor_reading
0,0.4
10,10.9
20,20.1
```

Without a header (the first row is data):

```
0,0.4
10,10.9
20,20.1
```

Examples: `sample_data.csv` (with header) and `sample_data_no_header.csv` (without header).

## Run the tests

```
python -m pytest -v
```

or without pytest: `python test_interpolation.py`

## Important notes

- **Interior-point leave-one-out validation.** The error comparison removes each INNER
  calibration point, predicts it from the others and measures the error. The first and last points
  are not tested, because predicting them would be extrapolation. So with n points, n - 2 are tested.
  This is not full leave-one-out; the app and the report call it interior-point leave-one-out.
- **Interpolation only.** All four methods reject query values outside the calibration range,
  and reject duplicate, unsorted or non-finite x-values.
- **Saved sessions.** Each model run stores its direction (reference to reading, or reading to
  reference) and its leave-one-out results. This is a small extension of the 4-table design in
  the proposal (a `direction` column in ModelRun and a `CrossValidation` table).
- **Online demo.** On Streamlit Community Cloud the SQLite file can be reset when the app restarts.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit interface that connects all modules |
| `interpolation.py` | Lagrange, Newton, Linear Piecewise, Natural Cubic Spline (from scratch) |
| `errors.py` | Error measures, interior-point leave-one-out, method ranking |
| `data_input.py` | CSV import, validation, preprocessing |
| `database.py` | SQLite storage (Dataset, CalibrationPoint, ModelRun, Estimation, CrossValidation) |
| `plots.py` | Plotly graphs |
| `test_interpolation.py` | Tests against SciPy and for validation, CSV and database |
| `sample_data.csv`, `sample_data_no_header.csv` | Example calibration data |
| `.streamlit/config.toml` | Theme settings |

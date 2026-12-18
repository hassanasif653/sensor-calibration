"""
database.py  --  SQLite storage (4 tables, same as the ER diagram in the proposal)
Dataset 1--N CalibrationPoint,  Dataset 1--N ModelRun,  ModelRun 1--N Estimation
"""
import sqlite3
from contextlib import contextmanager
from datetime import datetime

DB_PATH = "sensor_calibration.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS Dataset (
    dataset_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT,
    sensor_type TEXT,
    created_at  DATETIME
);
CREATE TABLE IF NOT EXISTS CalibrationPoint (
    point_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id      INTEGER NOT NULL REFERENCES Dataset(dataset_id) ON DELETE CASCADE,
    reference_value REAL,
    sensor_reading  REAL
);
CREATE TABLE IF NOT EXISTS ModelRun (
    run_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL REFERENCES Dataset(dataset_id) ON DELETE CASCADE,
    method     TEXT,
    rmse       REAL,
    mae        REAL,
    max_error  REAL,
    run_at     DATETIME
);
CREATE TABLE IF NOT EXISTS Estimation (
    est_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES ModelRun(run_id) ON DELETE CASCADE,
    query_value     REAL,
    estimated_value REAL
);
"""


@contextmanager
def _connect(db_path=None):
    """Open a connection, commit on success, and ALWAYS close it
    (sqlite3's own `with` does not close; on Windows that keeps the file locked)."""
    conn = sqlite3.connect(db_path or DB_PATH)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.row_factory = sqlite3.Row
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def init_db(db_path=None):
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA)


def save_dataset(name, sensor_type, points, db_path=None):
    """points: iterable of (reference_value, sensor_reading). Returns dataset_id."""
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO Dataset (name, sensor_type, created_at) VALUES (?, ?, ?)",
            (name, sensor_type, _now()),
        )
        ds_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO CalibrationPoint (dataset_id, reference_value, sensor_reading) VALUES (?, ?, ?)",
            [(ds_id, float(r), float(s)) for r, s in points],
        )
    return ds_id


def save_model_run(dataset_id, method, rmse, mae, max_error, estimations=(), db_path=None):
    """estimations: iterable of (query_value, estimated_value). Returns run_id."""
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO ModelRun (dataset_id, method, rmse, mae, max_error, run_at) VALUES (?, ?, ?, ?, ?, ?)",
            (dataset_id, method, rmse, mae, max_error, _now()),
        )
        run_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO Estimation (run_id, query_value, estimated_value) VALUES (?, ?, ?)",
            [(run_id, float(q), float(e)) for q, e in estimations],
        )
    return run_id


def list_datasets(db_path=None):
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT d.dataset_id, d.name, d.sensor_type, d.created_at, "
            "(SELECT COUNT(*) FROM CalibrationPoint p WHERE p.dataset_id = d.dataset_id) AS n_points "
            "FROM Dataset d ORDER BY d.dataset_id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_points(dataset_id, db_path=None):
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT reference_value, sensor_reading FROM CalibrationPoint "
            "WHERE dataset_id = ? ORDER BY reference_value",
            (dataset_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_runs(dataset_id, db_path=None):
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT run_id, method, rmse, mae, max_error, run_at FROM ModelRun "
            "WHERE dataset_id = ? ORDER BY run_id",
            (dataset_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_estimations(run_id, db_path=None):
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT query_value, estimated_value FROM Estimation WHERE run_id = ? ORDER BY est_id",
            (run_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_dataset(dataset_id, db_path=None):
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM Dataset WHERE dataset_id = ?", (dataset_id,))
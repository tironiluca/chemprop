"""SQLite persistence. One connection per call keeps it thread-safe with the job workers."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    filename    TEXT NOT NULL,
    path        TEXT NOT NULL,
    n_rows      INTEGER NOT NULL,
    columns     TEXT NOT NULL,          -- JSON array of column names
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attachments (
    id          TEXT PRIMARY KEY,
    dataset_id  TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL CHECK (kind IN (
                    'descriptors', 'atom_features', 'atom_descriptors',
                    'bond_features', 'bond_descriptors')),
    filename    TEXT NOT NULL,
    path        TEXT NOT NULL,
    n_rows      INTEGER NOT NULL,       -- datapoints the file covers; must match the dataset
    n_features  INTEGER,                -- columns per datapoint, where that is well defined
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_attachments_dataset ON attachments (dataset_id);

CREATE TABLE IF NOT EXISTS jobs (
    id           TEXT PRIMARY KEY,
    kind         TEXT NOT NULL CHECK (kind IN ('train', 'predict', 'hpopt')),
    name         TEXT NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    params       TEXT NOT NULL,         -- JSON: the options chosen in the UI
    argv         TEXT NOT NULL,         -- JSON: the exact chemprop command line
    work_dir     TEXT NOT NULL,
    dataset_id   TEXT REFERENCES datasets(id) ON DELETE SET NULL,
    model_id     TEXT REFERENCES models(id) ON DELETE SET NULL,
    error        TEXT,
    created_at   TEXT NOT NULL,
    started_at   TEXT,
    finished_at  TEXT
);
CREATE INDEX IF NOT EXISTS ix_jobs_status_created ON jobs (status, created_at);

CREATE TABLE IF NOT EXISTS models (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    path            TEXT NOT NULL,      -- file or folder passed to --model-paths
    source          TEXT NOT NULL CHECK (source IN ('trained', 'uploaded', 'hpopt')),
    task_type       TEXT,
    smiles_columns  TEXT NOT NULL,      -- JSON array
    target_columns  TEXT NOT NULL,      -- JSON array
    -- How the model was featurized. Predictions must repeat this exactly, so it travels with
    -- the model rather than being re-chosen at predict time.
    featurization   TEXT,               -- JSON object
    n_models        INTEGER NOT NULL DEFAULT 1,
    test_metrics    TEXT,               -- JSON object, e.g. {"test/rmse": 0.81}
    train_job_id    TEXT,
    created_at      TEXT NOT NULL
);
"""

JSON_FIELDS = {
    "columns",
    "params",
    "argv",
    "smiles_columns",
    "target_columns",
    "test_metrics",
    "featurization",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class Database:
    def __init__(self, path: Path):
        self.path = path
        with self.connect() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")
        try:
            yield con
            con.commit()
        finally:
            con.close()

    @staticmethod
    def _decode(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        for k in JSON_FIELDS & out.keys():
            if out[k] is not None:
                out[k] = json.loads(out[k])
        return out

    @staticmethod
    def _encode(values: dict[str, Any]) -> dict[str, Any]:
        return {k: json.dumps(v) if k in JSON_FIELDS and v is not None else v for k, v in values.items()}

    # generic helpers -------------------------------------------------------------------------
    def insert(self, table: str, values: dict[str, Any]) -> dict[str, Any]:
        values = self._encode(values)
        cols = ", ".join(values)
        marks = ", ".join(f":{k}" for k in values)
        with self.connect() as con:
            con.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", values)
        return self.get(table, values["id"])  # type: ignore[return-value]

    def update(self, table: str, id_: str, **values: Any) -> None:
        values = self._encode(values)
        sets = ", ".join(f"{k} = :{k}" for k in values)
        with self.connect() as con:
            con.execute(f"UPDATE {table} SET {sets} WHERE id = :id", {**values, "id": id_})

    def get(self, table: str, id_: str) -> dict[str, Any] | None:
        with self.connect() as con:
            return self._decode(con.execute(f"SELECT * FROM {table} WHERE id = ?", (id_,)).fetchone())

    def list(self, table: str, where: str = "", params: tuple = ()) -> list[dict[str, Any]]:
        sql = f"SELECT * FROM {table} {('WHERE ' + where) if where else ''} ORDER BY created_at DESC"
        with self.connect() as con:
            return [self._decode(r) for r in con.execute(sql, params).fetchall()]  # type: ignore[misc]

    def delete(self, table: str, id_: str) -> None:
        with self.connect() as con:
            con.execute(f"DELETE FROM {table} WHERE id = ?", (id_,))

    # job queue -------------------------------------------------------------------------------
    def claim_next_job(self) -> dict[str, Any] | None:
        """Atomically move the oldest queued job to 'running'."""
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                "SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            con.execute(
                "UPDATE jobs SET status = 'running', started_at = ? WHERE id = ?", (now(), row["id"])
            )
        return self.get("jobs", row["id"])

    def fail_interrupted_jobs(self) -> None:
        """Jobs left 'running' by a previous server process can never finish."""
        with self.connect() as con:
            con.execute(
                "UPDATE jobs SET status = 'failed', error = 'Server restarted while the job was running', "
                "finished_at = ? WHERE status = 'running'",
                (now(),),
            )

    def stats(self) -> dict[str, int]:
        with self.connect() as con:
            row = con.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM datasets)                          AS datasets,
                    (SELECT COUNT(*) FROM models)                            AS models,
                    (SELECT COUNT(*) FROM jobs WHERE status = 'running')     AS running,
                    (SELECT COUNT(*) FROM jobs WHERE status = 'queued')      AS queued,
                    (SELECT COUNT(*) FROM jobs WHERE status = 'failed')      AS failed,
                    (SELECT COUNT(*) FROM jobs WHERE status = 'succeeded')   AS succeeded
                """
            ).fetchone()
        return dict(row)

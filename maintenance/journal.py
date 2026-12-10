import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DB = Path(os.getenv("APS_ROUTER_DB", "/store/router/events.sqlite3"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    version_a TEXT NOT NULL,
    version_b TEXT,
    share_b INTEGER NOT NULL CHECK(share_b BETWEEN 0 AND 100),
    closed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS assignments (
    experiment_id TEXT NOT NULL REFERENCES experiments(id),
    subject_id TEXT NOT NULL,
    arm TEXT NOT NULL CHECK(arm IN ('A', 'B')),
    PRIMARY KEY (experiment_id, subject_id)
);
CREATE TABLE IF NOT EXISTS predictions (
    request_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id),
    subject_id TEXT NOT NULL,
    arm TEXT NOT NULL CHECK(arm IN ('A', 'B')),
    version TEXT NOT NULL,
    share_b INTEGER NOT NULL,
    features TEXT NOT NULL,
    probability REAL NOT NULL,
    prediction INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS predictions_experiment ON predictions(experiment_id);
CREATE TABLE IF NOT EXISTS outcomes (
    request_id TEXT PRIMARY KEY REFERENCES predictions(request_id),
    actual INTEGER NOT NULL CHECK(actual IN (0, 1)),
    received_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
"""


@contextmanager
def connection(write=False):
    db = sqlite3.connect(DB, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        if write:
            db.execute("BEGIN IMMEDIATE")
        with db:
            yield db
    finally:
        db.close()


def initialize():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with connection() as db:
        db.execute("PRAGMA journal_mode = WAL")
        db.executescript(SCHEMA)


def experiment(db, experiment_id):
    return db.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()


def counts(db, experiment_id):
    rows = db.execute(
        """SELECT arm, COUNT(*) AS predictions, COUNT(o.actual) AS labeled
        FROM predictions p LEFT JOIN outcomes o USING (request_id)
        WHERE experiment_id = ? GROUP BY arm""",
        (experiment_id,),
    )
    return {row["arm"]: {"predictions": row["predictions"], "labeled": row["labeled"]}
            for row in rows}

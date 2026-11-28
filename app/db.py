"""SQLite storage for the beverage workshop release service."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from typing import Iterator

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS qc_profiles (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    temperature_threshold_c REAL NOT NULL,
    required_duration_seconds INTEGER NOT NULL CHECK (required_duration_seconds > 0),
    max_sample_gap_seconds REAL NOT NULL CHECK (max_sample_gap_seconds > 0),
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS devices (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tank_runs (
    id TEXT PRIMARY KEY,
    material_lot TEXT NOT NULL,
    temperature_device_id TEXT NOT NULL REFERENCES devices(id),
    qc_profile_id TEXT NOT NULL REFERENCES qc_profiles(id),
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tank_events (
    id TEXT PRIMARY KEY,
    tank_run_id TEXT NOT NULL REFERENCES tank_runs(id),
    event_type TEXT NOT NULL CHECK (event_type IN ('open', 'refill', 'lid_open')),
    occurred_at TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK (revision >= 1),
    root_event_id TEXT NOT NULL,
    superseded_by TEXT REFERENCES tank_events(id),
    reason TEXT,
    actor TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tank_events_run ON tank_events(tank_run_id, occurred_at);
CREATE UNIQUE INDEX IF NOT EXISTS uq_tank_event_revision
    ON tank_events(root_event_id, revision);
CREATE UNIQUE INDEX IF NOT EXISTS uq_tank_open_root
    ON tank_events(tank_run_id)
    WHERE event_type = 'open' AND root_event_id = id;

CREATE TABLE IF NOT EXISTS temperature_records (
    id TEXT PRIMARY KEY,
    device_id TEXT NOT NULL REFERENCES devices(id),
    observed_at TEXT NOT NULL,
    celsius REAL NOT NULL,
    revision INTEGER NOT NULL CHECK (revision >= 1),
    reason TEXT,
    actor TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (device_id, observed_at, revision)
);
CREATE INDEX IF NOT EXISTS idx_temperature_device_time
    ON temperature_records(device_id, observed_at, revision);

CREATE TABLE IF NOT EXISTS segments (
    id TEXT PRIMARY KEY,
    tank_run_id TEXT NOT NULL REFERENCES tank_runs(id),
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    bottle_prefix TEXT NOT NULL DEFAULT '',
    bottle_start INTEGER NOT NULL CHECK (bottle_start >= 0),
    bottle_end INTEGER NOT NULL CHECK (bottle_end >= bottle_start),
    bottle_pad_width INTEGER NOT NULL DEFAULT 0 CHECK (bottle_pad_width >= 0),
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    CHECK (started_at < ended_at)
);
CREATE INDEX IF NOT EXISTS idx_segments_run_time
    ON segments(tank_run_id, started_at, ended_at);

CREATE TABLE IF NOT EXISTS certificates (
    id TEXT PRIMARY KEY,
    segment_id TEXT NOT NULL REFERENCES segments(id),
    status TEXT NOT NULL CHECK (
        status IN ('active', 'revoked', 'delivered', 'quarantined')
    ),
    issued_by TEXT NOT NULL,
    issued_at TEXT NOT NULL,
    note TEXT,
    idempotency_key TEXT UNIQUE,
    request_fingerprint TEXT,
    qc_snapshot_json TEXT NOT NULL,
    issued_evaluation_json TEXT NOT NULL,
    latest_evaluation_json TEXT NOT NULL,
    last_evaluated_at TEXT NOT NULL,
    status_changed_at TEXT NOT NULL,
    revoked_reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_certificates_segment
    ON certificates(segment_id, issued_at);
CREATE UNIQUE INDEX IF NOT EXISTS uq_active_certificate_per_segment
    ON certificates(segment_id)
    WHERE status = 'active';

CREATE TABLE IF NOT EXISTS deliveries (
    id TEXT PRIMARY KEY,
    segment_id TEXT NOT NULL UNIQUE REFERENCES segments(id),
    certificate_id TEXT NOT NULL REFERENCES certificates(id),
    claimed_by TEXT NOT NULL,
    claimed_at TEXT NOT NULL,
    idempotency_key TEXT UNIQUE,
    request_fingerprint TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quarantine_notices (
    id TEXT PRIMARY KEY,
    certificate_id TEXT NOT NULL REFERENCES certificates(id),
    segment_id TEXT NOT NULL REFERENCES segments(id),
    delivery_id TEXT NOT NULL UNIQUE REFERENCES deliveries(id),
    bottle_numbers_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    evaluation_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS certificate_revalidations (
    id TEXT PRIMARY KEY,
    certificate_id TEXT NOT NULL REFERENCES certificates(id),
    trigger TEXT NOT NULL,
    evaluated_at TEXT NOT NULL,
    qualified INTEGER NOT NULL,
    reason TEXT NOT NULL,
    detail_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_revalidations_certificate
    ON certificate_revalidations(certificate_id, evaluated_at);
"""


class Database:
    """Small connection factory. One connection per request/transaction."""

    def __init__(self, path: str) -> None:
        self.path = path

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 15000")
        return conn

    def initialize(self) -> None:
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = self.connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(SCHEMA)
        finally:
            conn.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """Serialized write transaction.

        BEGIN IMMEDIATE takes the SQLite write lock before any read, so
        read-check-write sequences (claim, issue, correction) cannot
        interleave with another writer.
        """

        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

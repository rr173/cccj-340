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

-- ---------------------------------------------------------------------------
-- Cross-location custody and transfer hand-off
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS locations (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL
);

-- A delivery is received into its first holding location exactly once.  The
-- delivery record (not the certificate) is the intake basis; its bottle
-- serials are the stock-keeping keys.
CREATE TABLE IF NOT EXISTS delivery_intakes (
    id TEXT PRIMARY KEY,
    delivery_id TEXT NOT NULL UNIQUE REFERENCES deliveries(id),
    location_id TEXT NOT NULL REFERENCES locations(id),
    quarantined INTEGER NOT NULL CHECK (quarantined IN (0, 1)),
    actor TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transfer_orders (
    id TEXT PRIMARY KEY,
    origin_location_id TEXT NOT NULL REFERENCES locations(id),
    destination_location_id TEXT NOT NULL REFERENCES locations(id),
    status TEXT NOT NULL CHECK (
        status IN ('reserved', 'dispatched', 'closed', 'cancelled')
    ),
    note TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    dispatched_at TEXT,
    dispatched_by TEXT,
    closed_at TEXT,
    cancelled_at TEXT,
    cancelled_by TEXT,
    cancel_reason TEXT,
    CHECK (origin_location_id <> destination_location_id)
);
CREATE INDEX IF NOT EXISTS idx_transfer_orders_origin
    ON transfer_orders(origin_location_id, created_at);
CREATE INDEX IF NOT EXISTS idx_transfer_orders_destination
    ON transfer_orders(destination_location_id, created_at);

-- Ranges requested when the order was opened.  They are an audit record of
-- the reservation; the live pending manifest is derived from
-- bottle_holdings so that a later quarantine removal is visible.
CREATE TABLE IF NOT EXISTS transfer_order_items (
    id TEXT PRIMARY KEY,
    transfer_id TEXT NOT NULL REFERENCES transfer_orders(id),
    delivery_id TEXT NOT NULL REFERENCES deliveries(id),
    serial_start INTEGER NOT NULL CHECK (serial_start >= 0),
    serial_end INTEGER NOT NULL CHECK (serial_end >= serial_start),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_transfer_items_order
    ON transfer_order_items(transfer_id, delivery_id, serial_start);

-- One row per contiguous bottle serial range of one delivery.  Holdings
-- always partition a delivery's serial range without overlap; operations
-- carve sub-ranges out of an existing row (splitting it) and then change the
-- carved row's state, so every bottle is in exactly one place and state.
CREATE TABLE IF NOT EXISTS bottle_holdings (
    id TEXT PRIMARY KEY,
    delivery_id TEXT NOT NULL REFERENCES deliveries(id),
    location_id TEXT NOT NULL REFERENCES locations(id),
    serial_start INTEGER NOT NULL CHECK (serial_start >= 0),
    serial_end INTEGER NOT NULL CHECK (serial_end >= serial_start),
    status TEXT NOT NULL CHECK (
        status IN ('available', 'reserved', 'in_transit', 'pending_return')
    ),
    quarantined INTEGER NOT NULL CHECK (quarantined IN (0, 1)),
    transfer_id TEXT REFERENCES transfer_orders(id),
    return_to_location_id TEXT REFERENCES locations(id),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CHECK (
        (transfer_id IS NULL AND status = 'available')
        OR (transfer_id IS NOT NULL
            AND status IN ('reserved', 'in_transit', 'pending_return'))
    ),
    CHECK (
        (return_to_location_id IS NULL AND status <> 'pending_return')
        OR (return_to_location_id IS NOT NULL AND status = 'pending_return')
    )
);
CREATE INDEX IF NOT EXISTS idx_holdings_delivery
    ON bottle_holdings(delivery_id, serial_start);
CREATE INDEX IF NOT EXISTS idx_holdings_location
    ON bottle_holdings(location_id, status, quarantined);
CREATE INDEX IF NOT EXISTS idx_holdings_transfer
    ON bottle_holdings(transfer_id, status);

-- Every hand-off step (dispatch, receive, reject, return) on one contiguous
-- bottle range.  Rows are append-only: the audit trail survives later
-- quarantine changes.
CREATE TABLE IF NOT EXISTS transfer_handoffs (
    id TEXT PRIMARY KEY,
    transfer_id TEXT NOT NULL REFERENCES transfer_orders(id),
    delivery_id TEXT NOT NULL REFERENCES deliveries(id),
    serial_start INTEGER NOT NULL CHECK (serial_start >= 0),
    serial_end INTEGER NOT NULL CHECK (serial_end >= serial_start),
    action TEXT NOT NULL CHECK (
        action IN ('dispatch', 'receive', 'reject', 'return')
    ),
    outcome TEXT NOT NULL,
    from_location_id TEXT NOT NULL REFERENCES locations(id),
    to_location_id TEXT NOT NULL REFERENCES locations(id),
    location_id TEXT NOT NULL REFERENCES locations(id),
    actor TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_handoffs_transfer
    ON transfer_handoffs(transfer_id, created_at);
CREATE INDEX IF NOT EXISTS idx_handoffs_delivery
    ON transfer_handoffs(delivery_id, created_at);
CREATE INDEX IF NOT EXISTS idx_handoffs_location
    ON transfer_handoffs(location_id, created_at);

-- ---------------------------------------------------------------------------
-- Store sales and recall refund redemption
-- ---------------------------------------------------------------------------

-- A sale is identified by the retailer's sale number; the number is the
-- credential id and the idempotency key for the registration itself.  The
-- request fingerprint is derived from the canonical (merged, sorted) price
-- segments, so reordering or equivalently splitting a segment is the same
-- business request.
CREATE TABLE IF NOT EXISTS sales (
    id TEXT PRIMARY KEY,
    sale_no TEXT NOT NULL UNIQUE,
    location_id TEXT NOT NULL REFERENCES locations(id),
    actual_amount_cents INTEGER NOT NULL CHECK (actual_amount_cents >= 0),
    list_total_cents INTEGER NOT NULL CHECK (list_total_cents > 0),
    actor TEXT NOT NULL,
    created_at TEXT NOT NULL,
    request_fingerprint TEXT NOT NULL,
    response_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sales_location ON sales(location_id, created_at);

-- Canonical price segments.  Adjacent segments with the same unit price are
-- merged, so the row count tracks the number of distinct price tiers rather
-- than the number of bottles.  unit_price_cents is the per-bottle list price.
CREATE TABLE IF NOT EXISTS sale_items (
    id TEXT PRIMARY KEY,
    sale_id TEXT NOT NULL REFERENCES sales(id),
    delivery_id TEXT NOT NULL REFERENCES deliveries(id),
    serial_start INTEGER NOT NULL CHECK (serial_start >= 0),
    serial_end INTEGER NOT NULL CHECK (serial_end >= serial_start),
    unit_price_cents INTEGER NOT NULL CHECK (unit_price_cents > 0),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sale_items_sale
    ON sale_items(sale_id, delivery_id, serial_start);
CREATE INDEX IF NOT EXISTS idx_sale_items_delivery
    ON sale_items(delivery_id, serial_start);

-- Per-bottle allocation of the actual amount, stored as ranges.  Every row
-- carries one per-bottle amount, so a continuous range with a uniform price
-- is one (or two) rows no matter how many bottles it covers.
CREATE TABLE IF NOT EXISTS sale_allocations (
    id TEXT PRIMARY KEY,
    sale_id TEXT NOT NULL REFERENCES sales(id),
    delivery_id TEXT NOT NULL REFERENCES deliveries(id),
    serial_start INTEGER NOT NULL CHECK (serial_start >= 0),
    serial_end INTEGER NOT NULL CHECK (serial_end >= serial_start),
    per_bottle_cents INTEGER NOT NULL CHECK (per_bottle_cents >= 0),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sale_allocations_sale
    ON sale_allocations(sale_id, delivery_id, serial_start);

-- A refund credential is identified by the retailer's refund request number.
-- The amount is derived from the sale allocation; the response snapshot is
-- kept so an identical retry returns exactly the credential first issued.
CREATE TABLE IF NOT EXISTS sale_refunds (
    id TEXT PRIMARY KEY,
    refund_no TEXT NOT NULL UNIQUE,
    sale_id TEXT NOT NULL REFERENCES sales(id),
    location_id TEXT NOT NULL REFERENCES locations(id),
    amount_cents INTEGER NOT NULL CHECK (amount_cents >= 0),
    actor TEXT NOT NULL,
    created_at TEXT NOT NULL,
    request_fingerprint TEXT NOT NULL,
    response_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sale_refunds_sale
    ON sale_refunds(sale_id, created_at);

-- Redeemed bottle ranges, one row per returned segment.  Together they form
-- the write-off ledger: a serial range may be redeemed at most once.
CREATE TABLE IF NOT EXISTS sale_refund_items (
    id TEXT PRIMARY KEY,
    refund_id TEXT NOT NULL REFERENCES sale_refunds(id),
    delivery_id TEXT NOT NULL REFERENCES deliveries(id),
    serial_start INTEGER NOT NULL CHECK (serial_start >= 0),
    serial_end INTEGER NOT NULL CHECK (serial_end >= serial_start),
    amount_cents INTEGER NOT NULL CHECK (amount_cents >= 0),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sale_refund_items_refund
    ON sale_refund_items(refund_id, delivery_id, serial_start);
CREATE INDEX IF NOT EXISTS idx_sale_refund_items_delivery
    ON sale_refund_items(delivery_id, serial_start);

-- Idempotency ledger: one successful request per key, with a canonical
-- fingerprint so that reusing a key for different content is a conflict.
CREATE TABLE IF NOT EXISTS transfer_operations (
    id TEXT PRIMARY KEY,
    transfer_id TEXT REFERENCES transfer_orders(id),
    action TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    request_fingerprint TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_transfer_operations_transfer
    ON transfer_operations(transfer_id, created_at);

-- ---------------------------------------------------------------------------
-- Shift scheduling for ad-hoc trial orders and planned maintenance
-- ---------------------------------------------------------------------------

-- A tank is permanently bound to one existing temperature device.  The
-- unique constraint makes the mapping one-to-one: a device cannot back two
-- different tanks.
CREATE TABLE IF NOT EXISTS tanks (
    id TEXT PRIMARY KEY,
    device_id TEXT NOT NULL UNIQUE REFERENCES devices(id),
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL
);

-- Shifts never overlap.  Duration is at most eight hours and every start,
-- end and slot boundary lies on a five-minute grid (checked by the service).
CREATE TABLE IF NOT EXISTS shifts (
    id TEXT PRIMARY KEY,
    starts_at TEXT NOT NULL UNIQUE,
    ends_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    CHECK (starts_at < ends_at)
);

-- A shift offers at most three tanks.
CREATE TABLE IF NOT EXISTS shift_tanks (
    shift_id TEXT NOT NULL REFERENCES shifts(id),
    tank_id TEXT NOT NULL REFERENCES tanks(id),
    created_at TEXT NOT NULL,
    PRIMARY KEY (shift_id, tank_id)
);
CREATE INDEX IF NOT EXISTS idx_shift_tanks_tank ON shift_tanks(tank_id);

CREATE TABLE IF NOT EXISTS trial_orders (
    order_no TEXT PRIMARY KEY,
    material_lot TEXT NOT NULL,
    qc_profile_id TEXT NOT NULL REFERENCES qc_profiles(id),
    earliest_start TEXT NOT NULL,
    latest_finish TEXT NOT NULL,
    duration_seconds INTEGER NOT NULL CHECK (duration_seconds >= 600),
    status TEXT NOT NULL CHECK (status IN ('accepted', 'started')),
    -- Current slot assignment; filled as part of the atomic schedule write.
    slot_shift_id TEXT REFERENCES shifts(id),
    slot_tank_id TEXT REFERENCES tanks(id),
    slot_starts_at TEXT,
    slot_ends_at TEXT,
    slot_version INTEGER NOT NULL DEFAULT 0 CHECK (slot_version >= 0),
    confirmation_token TEXT,
    -- Set exactly once when the operator starts the order.
    tank_run_id TEXT,
    started_at TEXT,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    -- Service invariant: an 'accepted' row is always inserted and scheduled
    -- in one transaction, so once committed it carries slot + confirmation.
    -- The transient pre-solver insert has NULL slot columns, which is why the
    -- table CHECK only hard-guards the immutable 'started' invariants.
    CHECK (
        status = 'accepted'
        OR (status = 'started' AND slot_shift_id IS NOT NULL
            AND slot_tank_id IS NOT NULL AND slot_starts_at IS NOT NULL
            AND slot_ends_at IS NOT NULL AND tank_run_id IS NOT NULL
            AND started_at IS NOT NULL)
    )
);
CREATE INDEX IF NOT EXISTS idx_trial_orders_slot
    ON trial_orders(slot_shift_id, slot_starts_at);
CREATE INDEX IF NOT EXISTS idx_trial_orders_tank
    ON trial_orders(slot_tank_id, slot_starts_at);
CREATE UNIQUE INDEX IF NOT EXISTS uq_trial_orders_tank_run
    ON trial_orders(tank_run_id)
    WHERE tank_run_id IS NOT NULL;

-- The tanks an order may use.  The scheduled tank must be one of them and
-- must be available in the shift that holds the slot.
CREATE TABLE IF NOT EXISTS trial_order_tanks (
    order_no TEXT NOT NULL REFERENCES trial_orders(order_no),
    tank_id TEXT NOT NULL REFERENCES tanks(id),
    created_at TEXT NOT NULL,
    PRIMARY KEY (order_no, tank_id)
);

-- Planned maintenance occupies a tank inside a shift; it needs no operator.
CREATE TABLE IF NOT EXISTS tank_maintenance (
    id TEXT PRIMARY KEY,
    shift_id TEXT NOT NULL REFERENCES shifts(id),
    tank_id TEXT NOT NULL REFERENCES tanks(id),
    starts_at TEXT NOT NULL,
    ends_at TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    CHECK (starts_at < ends_at)
);
CREATE INDEX IF NOT EXISTS idx_maintenance_slot
    ON tank_maintenance(shift_id, tank_id, starts_at);

-- Consumed start confirmations.  A successful start records the token that
-- authorised it, so retrying the identical request returns the original run
-- while a stale token can never create a second one.
CREATE TABLE IF NOT EXISTS start_confirmations (
    order_no TEXT PRIMARY KEY REFERENCES trial_orders(order_no),
    confirmation_token TEXT NOT NULL,
    tank_run_id TEXT NOT NULL UNIQUE REFERENCES tank_runs(id),
    actor TEXT NOT NULL,
    created_at TEXT NOT NULL
);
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
            # SQLite cannot add a column with a constraint; link a trial order
            # to the tank run created when the operator starts it, then enforce
            # the one-run-per-order relationship with a partial unique index.
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(tank_runs)").fetchall()
            }
            if "trial_order_no" not in existing_cols:
                conn.execute(
                    "ALTER TABLE tank_runs ADD COLUMN trial_order_no TEXT"
                )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS uq_tank_runs_trial_order
                    ON tank_runs(trial_order_no)
                    WHERE trial_order_no IS NOT NULL
                """
            )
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

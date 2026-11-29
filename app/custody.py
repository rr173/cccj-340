"""Cross-location bottle custody and transfer hand-off.

Bottles are identified by ``(delivery_id, serial)`` where ``serial`` is the
number sealed into the delivery's discharge segment; the original bottle label
(prefix + zero padding) is derived from that segment and never rewritten.

``bottle_holdings`` always partitions every received delivery's serial range
into contiguous rows, each with one location, one custody state and a
quarantine flag.  Operations carve sub-ranges out of an existing row and then
change only the carved row, so a bottle is never in two places and never
double-booked.  Reserved rows remove stock from the pool; quarantine removes
affected reserved rows from an open order while leaving the rest untouched.

State machine per bottle row::

    available --reserve--> reserved --dispatch--> in_transit
        ^                     |                       |
        |                  cancel                     +--receive--> available (destination)
        |                     |                       +--reject ---> pending_return
        +---------------------+                                      |
                        return (origin confirms) <-------------------+

Quarantine is orthogonal and sticky: ``quarantined=1`` rows can still be
signed for, rejected or returned while in transit / pending return, but they
are never available for a new reservation and are reported separately.
"""

from __future__ import annotations

import json
import sqlite3
import uuid

from .errors import Conflict, IdempotencyConflict, NotFound
from .timeutil import format_dt, utc_now

AVAILABLE = "available"
RESERVED = "reserved"
IN_TRANSIT = "in_transit"
PENDING_RETURN = "pending_return"

HOLDING_STATUSES = (AVAILABLE, RESERVED, IN_TRANSIT, PENDING_RETURN)


def _json(value) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _now() -> str:
    return format_dt(utc_now())


def _label(meta: dict, serial: int) -> str:
    return f"{meta['bottle_prefix']}{str(serial).zfill(meta['bottle_pad_width'])}"


def _covered(rows, start: int, end: int) -> bool:
    """Whether the ordered holding rows cover every serial in [start, end]."""

    cursor = start
    for row in rows:
        if row["serial_end"] < cursor:
            continue
        if row["serial_start"] > cursor:
            return False
        cursor = max(cursor, row["serial_end"] + 1)
        if cursor > end:
            return True
    return cursor > end


def _sum_serials(views: list[dict]) -> int:
    return sum(view["serial_end"] - view["serial_start"] + 1 for view in views)


def _canonical_ranges(ranges: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """Merge adjacent/overlapping ranges per delivery into a minimal cover.

    Used to compare manifests without enumerating every serial, so the check
    stays cheap even for very large bottle ranges.
    """

    merged: list[tuple[str, int, int]] = []
    for delivery_id, start, end in sorted(ranges):
        if (
            merged
            and merged[-1][0] == delivery_id
            and start <= merged[-1][2] + 1
        ):
            prev_d, prev_s, prev_e = merged[-1]
            merged[-1] = (prev_d, prev_s, max(prev_e, end))
        else:
            merged.append((delivery_id, start, end))
    return merged


# ---------------------------------------------------------------------------
# Quarantine integration (called from the release service in the same txn)
# ---------------------------------------------------------------------------


def apply_delivery_quarantine(conn: sqlite3.Connection, delivery_id: str) -> bool:
    """Make every bottle of a delivery unavailable, wherever it currently is.

    Reserved but not yet dispatched bottles leave their open transfer order
    (only those bottles, never the whole order).  In-transit and pending-return
    bottles keep their hand-off state so the receiver can still sign, reject or
    the origin can confirm the return; they stay flagged as quarantined.

    Returns True when this delivery had been received into custody.
    """

    now = _now()
    rows = conn.execute(
        "SELECT * FROM bottle_holdings WHERE delivery_id = ?", (delivery_id,)
    ).fetchall()
    for row in rows:
        if row["status"] == RESERVED:
            conn.execute(
                """
                UPDATE bottle_holdings
                SET status = ?, transfer_id = NULL, quarantined = 1, updated_at = ?
                WHERE id = ?
                """,
                (AVAILABLE, now, row["id"]),
            )
        else:
            conn.execute(
                "UPDATE bottle_holdings SET quarantined = 1, updated_at = ? WHERE id = ?",
                (now, row["id"]),
            )
    intake = conn.execute(
        "SELECT id FROM delivery_intakes WHERE delivery_id = ?", (delivery_id,)
    ).fetchone()
    if intake is not None:
        conn.execute(
            "UPDATE delivery_intakes SET quarantined = 1 WHERE id = ?", (intake["id"],)
        )
    return intake is not None


class CustodyService:
    def __init__(self, db) -> None:
        self.db = db

    # ------------------------------------------------------------- locations

    def create_location(self, *, name: str, actor: str) -> dict:
        location_id = str(uuid.uuid4())
        created_at = _now()
        with self.db.write() as conn:
            conn.execute(
                "INSERT INTO locations (id, name, created_at, created_by) VALUES (?, ?, ?, ?)",
                (location_id, name, created_at, actor),
            )
        return {
            "id": location_id,
            "name": name,
            "created_at": created_at,
            "created_by": actor,
        }

    def get_location(self, location_id: str) -> dict:
        with self.db.read() as conn:
            return dict(self._require(conn, "locations", location_id, "Location"))

    def list_locations(self) -> list[dict]:
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT * FROM locations ORDER BY created_at, id"
            ).fetchall()
        return [dict(row) for row in rows]

    # --------------------------------------------------------------- intake

    def intake_delivery(
        self,
        *,
        delivery_id: str,
        location_id: str,
        actor: str,
        idempotency_key: str,
        request_fingerprint: str,
    ) -> tuple[dict, bool]:
        """Register the first holding location for an existing delivery.

        The delivery record itself is the intake basis: historical deliveries
        (including quarantine-affected ones) can be registered, exactly once.
        """

        with self.db.write() as conn:
            return self._idempotent(
                conn,
                key=idempotency_key,
                fingerprint=request_fingerprint,
                action="delivery_intake",
                transfer_id=None,
                run=lambda: self._intake_locked(conn, delivery_id, location_id, actor),
            )

    def _intake_locked(self, conn, delivery_id: str, location_id: str, actor: str):
        delivery = self._require(conn, "deliveries", delivery_id, "Delivery")
        self._require(conn, "locations", location_id, "Location")
        existing = conn.execute(
            "SELECT * FROM delivery_intakes WHERE delivery_id = ?", (delivery_id,)
        ).fetchone()
        if existing is not None:
            raise Conflict(
                "This delivery has already been received into a holding location.",
                detail={
                    "delivery_id": delivery_id,
                    "intake_id": existing["id"],
                    "location_id": existing["location_id"],
                },
            )
        segment = self._segment(conn, delivery["segment_id"])
        quarantined = 1 if self._has_quarantine_notice(conn, delivery_id) else 0
        now = _now()
        intake_id = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO delivery_intakes
                (id, delivery_id, location_id, quarantined, actor, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (intake_id, delivery_id, location_id, quarantined, actor, now),
        )
        self._insert_holding(
            conn,
            delivery_id=delivery_id,
            location_id=location_id,
            serial_start=segment["bottle_start"],
            serial_end=segment["bottle_end"],
            status=AVAILABLE,
            quarantined=quarantined,
            transfer_id=None,
            return_to_location_id=None,
            now=now,
        )
        return self._intake_view(conn, intake_id), None

    def get_intake(self, delivery_id: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM delivery_intakes WHERE delivery_id = ?", (delivery_id,)
            ).fetchone()
            if row is None:
                raise NotFound(f"Delivery {delivery_id!r} has not been received.")
            return self._intake_view(conn, row["id"])

    def delivery_custody(self, delivery_id: str) -> dict:
        with self.db.read() as conn:
            self._require(conn, "deliveries", delivery_id, "Delivery")
            intake = conn.execute(
                "SELECT * FROM delivery_intakes WHERE delivery_id = ?", (delivery_id,)
            ).fetchone()
            if intake is None:
                raise NotFound(f"Delivery {delivery_id!r} has not been received.")
            meta = self._segment_meta(conn, delivery_id, {})
            holdings = self._holdings(conn, delivery_id=delivery_id)
            notice = conn.execute(
                "SELECT id FROM quarantine_notices WHERE delivery_id = ?", (delivery_id,)
            ).fetchone()
            return {
                "delivery_id": delivery_id,
                "intake": dict(intake),
                "segment_id": meta["segment_id"],
                "serial_range": {
                    "start": meta["bottle_start"],
                    "end": meta["bottle_end"],
                },
                "bottle_start": _label(meta, meta["bottle_start"]),
                "bottle_end": _label(meta, meta["bottle_end"]),
                "quarantined": bool(notice) or bool(intake["quarantined"]),
                "quarantine_notice_id": notice["id"] if notice else None,
                "holdings": self._holding_views(conn, holdings, {}),
            }

    # -------------------------------------------------------------- transfers

    def create_transfer(
        self,
        *,
        origin_location_id: str,
        destination_location_id: str,
        items: list[dict],
        note: str | None,
        actor: str,
        idempotency_key: str,
        request_fingerprint: str,
    ) -> tuple[dict, bool]:
        with self.db.write() as conn:
            return self._idempotent(
                conn,
                key=idempotency_key,
                fingerprint=request_fingerprint,
                action="transfer_create",
                transfer_id=None,
                run=lambda: self._create_transfer_locked(
                    conn,
                    origin_location_id,
                    destination_location_id,
                    items,
                    note,
                    actor,
                ),
            )

    def _create_transfer_locked(
        self,
        conn,
        origin_location_id: str,
        destination_location_id: str,
        items: list[dict],
        note: str | None,
        actor: str,
    ):
        self._require(conn, "locations", origin_location_id, "Location")
        self._require(conn, "locations", destination_location_id, "Location")
        if origin_location_id == destination_location_id:
            raise Conflict("A transfer must go to a different location.")
        normalized = self._normalize_ranges(conn, items)
        if not normalized:
            raise Conflict("A transfer needs at least one bottle range.")
        # Validate the whole request before reserving anything: a range that
        # is out of bounds, overlaps another item, or is not currently
        # available at the origin rejects the entire order.
        for delivery_id, start, end in normalized:
            self._ensure_available_at(
                conn,
                delivery_id=delivery_id,
                location_id=origin_location_id,
                start=start,
                end=end,
            )
        now = _now()
        transfer_id = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO transfer_orders
                (id, origin_location_id, destination_location_id, status, note,
                 created_by, created_at)
            VALUES (?, ?, ?, 'reserved', ?, ?, ?)
            """,
            (transfer_id, origin_location_id, destination_location_id, note, actor, now),
        )
        for delivery_id, start, end in normalized:
            conn.execute(
                """
                INSERT INTO transfer_order_items
                    (id, transfer_id, delivery_id, serial_start, serial_end, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), transfer_id, delivery_id, start, end, now),
            )
            # Reservation is per concrete holding row; the requested ranges
            # may already have been split by earlier hand-offs.
            for piece in self._take_ranges(
                conn,
                delivery_id=delivery_id,
                start=start,
                end=end,
                location_id=origin_location_id,
                statuses={AVAILABLE},
                transfer_id=None,
                quarantine_free=True,
                now=now,
            ):
                conn.execute(
                    """
                    UPDATE bottle_holdings
                    SET status = ?, transfer_id = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (RESERVED, transfer_id, now, piece["id"]),
                )
        return self._transfer_view(conn, transfer_id), transfer_id

    def get_transfer(self, transfer_id: str) -> dict:
        with self.db.read() as conn:
            self._require(conn, "transfer_orders", transfer_id, "Transfer")
            return self._transfer_view(conn, transfer_id)

    def list_transfers(
        self,
        *,
        origin_location_id: str | None = None,
        destination_location_id: str | None = None,
    ) -> list[dict]:
        with self.db.read() as conn:
            clauses, params = [], []
            if origin_location_id:
                clauses.append("origin_location_id = ?")
                params.append(origin_location_id)
            if destination_location_id:
                clauses.append("destination_location_id = ?")
                params.append(destination_location_id)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT id FROM transfer_orders {where} ORDER BY created_at, rowid",
                params,
            ).fetchall()
            return [self._transfer_view(conn, row["id"]) for row in rows]

    def cancel_transfer(
        self,
        *,
        transfer_id: str,
        actor: str,
        reason: str | None,
        idempotency_key: str,
        request_fingerprint: str,
    ) -> tuple[dict, bool]:
        with self.db.write() as conn:
            return self._idempotent(
                conn,
                key=idempotency_key,
                fingerprint=request_fingerprint,
                action="transfer_cancel",
                transfer_id=transfer_id,
                run=lambda: self._cancel_locked(conn, transfer_id, actor, reason),
            )

    def _cancel_locked(self, conn, transfer_id: str, actor: str, reason: str | None):
        order = self._require(conn, "transfer_orders", transfer_id, "Transfer")
        if order["status"] != "reserved":
            raise Conflict(
                "Only a reserved transfer that has not been dispatched can be cancelled.",
                detail={"transfer_id": transfer_id, "status": order["status"]},
            )
        now = _now()
        conn.execute(
            """
            UPDATE bottle_holdings
            SET status = ?, transfer_id = NULL, updated_at = ?
            WHERE transfer_id = ? AND status = ?
            """,
            (AVAILABLE, now, transfer_id, RESERVED),
        )
        conn.execute(
            """
            UPDATE transfer_orders
            SET status = 'cancelled', cancelled_at = ?, cancelled_by = ?,
                cancel_reason = ?
            WHERE id = ?
            """,
            (now, actor, reason, transfer_id),
        )
        return {
            "transfer": self._transfer_view(conn, transfer_id),
            "handoffs": [],
        }, transfer_id

    def dispatch_transfer(
        self,
        *,
        transfer_id: str,
        manifest: list[dict],
        actor: str,
        note: str | None,
        idempotency_key: str,
        request_fingerprint: str,
    ) -> tuple[dict, bool]:
        with self.db.write() as conn:
            return self._idempotent(
                conn,
                key=idempotency_key,
                fingerprint=request_fingerprint,
                action="transfer_dispatch",
                transfer_id=transfer_id,
                run=lambda: self._dispatch_locked(
                    conn, transfer_id, manifest, actor, note
                ),
            )

    def _dispatch_locked(
        self,
        conn,
        transfer_id: str,
        manifest: list[dict],
        actor: str,
        note: str | None,
    ):
        order = self._require(conn, "transfer_orders", transfer_id, "Transfer")
        if order["status"] != "reserved":
            raise Conflict(
                "Only a reserved transfer can be dispatched.",
                detail={"transfer_id": transfer_id, "status": order["status"]},
            )
        pending = conn.execute(
            """
            SELECT * FROM bottle_holdings
            WHERE transfer_id = ? AND status = ?
            ORDER BY delivery_id, serial_start
            """,
            (transfer_id, RESERVED),
        ).fetchall()
        if not pending:
            raise Conflict(
                "The transfer has no reserved bottles left to dispatch.",
                detail={"transfer_id": transfer_id},
            )
        provided = self._normalize_ranges(conn, manifest)
        # Compare the confirmed list with the live pending list bottle by
        # bottle.  Re-segmenting adjacent ranges is harmless, but an extra,
        # missing, overlapping or previously quarantined bottle rejects the
        # whole dispatch.
        pending_ranges = [
            (row["delivery_id"], row["serial_start"], row["serial_end"])
            for row in pending
        ]
        if _canonical_ranges(provided) != _canonical_ranges(pending_ranges):
            raise Conflict(
                "The confirmed dispatch manifest does not match the transfer's "
                "current pending bottles.",
                detail={
                    "transfer_id": transfer_id,
                    "confirmed": self._range_details(conn, provided),
                    "pending": self._range_details(conn, pending_ranges),
                },
            )
        now = _now()
        # Dispatched bottles leave the origin pool and are attributed to the
        # destination as incoming (in transit) until signed for.
        conn.execute(
            """
            UPDATE bottle_holdings
            SET status = ?, location_id = ?, updated_at = ?
            WHERE transfer_id = ? AND status = ?
            """,
            (IN_TRANSIT, order["destination_location_id"], now, transfer_id, RESERVED),
        )
        handoffs = []
        for row in pending:
            handoffs.append(
                self._record_handoff(
                    conn,
                    transfer_id=transfer_id,
                    delivery_id=row["delivery_id"],
                    start=row["serial_start"],
                    end=row["serial_end"],
                    action="dispatch",
                    outcome="dispatched",
                    from_location_id=order["origin_location_id"],
                    to_location_id=order["destination_location_id"],
                    location_id=order["origin_location_id"],
                    actor=actor,
                    note=note,
                    now=now,
                )
            )
        conn.execute(
            """
            UPDATE transfer_orders
            SET status = 'dispatched', dispatched_at = ?, dispatched_by = ?
            WHERE id = ?
            """,
            (now, actor, transfer_id),
        )
        return {
            "transfer": self._transfer_view(conn, transfer_id),
            "handoffs": handoffs,
        }, transfer_id

    # ------------------------------------------------------- receive / reject

    def record_receipts(
        self,
        *,
        transfer_id: str,
        receive: list[dict],
        reject: list[dict],
        actor: str,
        note: str | None,
        idempotency_key: str,
        request_fingerprint: str,
    ) -> tuple[dict, bool]:
        with self.db.write() as conn:
            return self._idempotent(
                conn,
                key=idempotency_key,
                fingerprint=request_fingerprint,
                action="transfer_receipts",
                transfer_id=transfer_id,
                run=lambda: self._receipts_locked(
                    conn, transfer_id, receive, reject, actor, note
                ),
            )

    def _receipts_locked(
        self,
        conn,
        transfer_id: str,
        receive: list[dict],
        reject: list[dict],
        actor: str,
        note: str | None,
    ):
        order = self._require(conn, "transfer_orders", transfer_id, "Transfer")
        if order["status"] != "dispatched":
            raise Conflict(
                "Receipts can only be recorded for a dispatched transfer.",
                detail={"transfer_id": transfer_id, "status": order["status"]},
            )
        if not receive and not reject:
            raise Conflict("At least one receive or reject range is required.")
        receive_ranges = self._normalize_ranges(conn, receive)
        reject_ranges = self._normalize_ranges(conn, reject)
        # A bottle cannot be both received and rejected, and each list must
        # not overlap itself.
        self._ensure_no_overlap(
            receive_ranges + reject_ranges,
            message="received and rejected bottle ranges must not overlap",
        )
        combined = receive_ranges + reject_ranges
        for delivery_id, start, end in combined:
            self._ensure_transfer_coverage(
                conn, delivery_id, transfer_id, start, end, IN_TRANSIT
            )
        now = _now()
        handoffs: list[dict] = []
        for delivery_id, start, end in receive_ranges:
            pieces = self._take_ranges(
                conn,
                delivery_id=delivery_id,
                start=start,
                end=end,
                statuses={IN_TRANSIT},
                transfer_id=transfer_id,
                now=now,
            )
            for piece in pieces:
                # Received bottles join the destination pool; the quarantine
                # flag is carried over untouched.
                conn.execute(
                    """
                    UPDATE bottle_holdings
                    SET location_id = ?, status = ?, transfer_id = NULL,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (order["destination_location_id"], AVAILABLE, now, piece["id"]),
                )
            handoffs.append(
                self._record_handoff(
                    conn,
                    transfer_id=transfer_id,
                    delivery_id=delivery_id,
                    start=start,
                    end=end,
                    action="receive",
                    outcome="received",
                    from_location_id=order["origin_location_id"],
                    to_location_id=order["destination_location_id"],
                    location_id=order["destination_location_id"],
                    actor=actor,
                    note=note,
                    now=now,
                )
            )
        for delivery_id, start, end in reject_ranges:
            pieces = self._take_ranges(
                conn,
                delivery_id=delivery_id,
                start=start,
                end=end,
                statuses={IN_TRANSIT},
                transfer_id=transfer_id,
                now=now,
            )
            for piece in pieces:
                # Rejected bottles wait with the receiver; only the origin's
                # confirmation later returns them into the origin pool.
                conn.execute(
                    """
                    UPDATE bottle_holdings
                    SET location_id = ?, status = ?, return_to_location_id = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        order["destination_location_id"],
                        PENDING_RETURN,
                        order["origin_location_id"],
                        now,
                        piece["id"],
                    ),
                )
            handoffs.append(
                self._record_handoff(
                    conn,
                    transfer_id=transfer_id,
                    delivery_id=delivery_id,
                    start=start,
                    end=end,
                    action="reject",
                    outcome="rejected",
                    from_location_id=order["destination_location_id"],
                    to_location_id=order["origin_location_id"],
                    location_id=order["destination_location_id"],
                    actor=actor,
                    note=note,
                    now=now,
                )
            )
        self._maybe_close(conn, transfer_id)
        return {
            "transfer": self._transfer_view(conn, transfer_id),
            "handoffs": handoffs,
        }, transfer_id

    def record_returns(
        self,
        *,
        transfer_id: str,
        items: list[dict],
        actor: str,
        note: str | None,
        idempotency_key: str,
        request_fingerprint: str,
    ) -> tuple[dict, bool]:
        with self.db.write() as conn:
            return self._idempotent(
                conn,
                key=idempotency_key,
                fingerprint=request_fingerprint,
                action="transfer_returns",
                transfer_id=transfer_id,
                run=lambda: self._returns_locked(
                    conn, transfer_id, items, actor, note
                ),
            )

    def _returns_locked(
        self, conn, transfer_id: str, items: list[dict], actor: str, note: str | None
    ):
        order = self._require(conn, "transfer_orders", transfer_id, "Transfer")
        ranges = self._normalize_ranges(conn, items)
        if not ranges:
            raise Conflict("At least one pending-return bottle range is required.")
        for delivery_id, start, end in ranges:
            self._ensure_transfer_coverage(
                conn, delivery_id, transfer_id, start, end, PENDING_RETURN
            )
        now = _now()
        handoffs: list[dict] = []
        for delivery_id, start, end in ranges:
            pieces = self._take_ranges(
                conn,
                delivery_id=delivery_id,
                start=start,
                end=end,
                statuses={PENDING_RETURN},
                transfer_id=transfer_id,
                now=now,
            )
            for piece in pieces:
                conn.execute(
                    """
                    UPDATE bottle_holdings
                    SET location_id = ?, status = ?, transfer_id = NULL,
                        return_to_location_id = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (order["origin_location_id"], AVAILABLE, now, piece["id"]),
                )
            handoffs.append(
                self._record_handoff(
                    conn,
                    transfer_id=transfer_id,
                    delivery_id=delivery_id,
                    start=start,
                    end=end,
                    action="return",
                    outcome="returned",
                    from_location_id=order["destination_location_id"],
                    to_location_id=order["origin_location_id"],
                    location_id=order["origin_location_id"],
                    actor=actor,
                    note=note,
                    now=now,
                )
            )
        self._maybe_close(conn, transfer_id)
        return {
            "transfer": self._transfer_view(conn, transfer_id),
            "handoffs": handoffs,
        }, transfer_id

    def _maybe_close(self, conn, transfer_id: str) -> None:
        remaining = conn.execute(
            """
            SELECT COUNT(*) AS n FROM bottle_holdings
            WHERE transfer_id = ? AND status IN (?, ?)
            """,
            (transfer_id, IN_TRANSIT, PENDING_RETURN),
        ).fetchone()["n"]
        if remaining == 0:
            order = conn.execute(
                "SELECT status FROM transfer_orders WHERE id = ?", (transfer_id,)
            ).fetchone()
            if order is not None and order["status"] == "dispatched":
                conn.execute(
                    "UPDATE transfer_orders SET status = 'closed', closed_at = ? "
                    "WHERE id = ?",
                    (_now(), transfer_id),
                )

    # ------------------------------------------------------------- handoffs

    def list_handoffs(
        self,
        *,
        transfer_id: str | None = None,
        delivery_id: str | None = None,
        location_id: str | None = None,
    ) -> list[dict]:
        with self.db.read() as conn:
            clauses, params = [], []
            if transfer_id:
                clauses.append("transfer_id = ?")
                params.append(transfer_id)
            if delivery_id:
                clauses.append("delivery_id = ?")
                params.append(delivery_id)
            if location_id:
                clauses.append("location_id = ?")
                params.append(location_id)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM transfer_handoffs {where} ORDER BY created_at, rowid",
                params,
            ).fetchall()
            return [self._handoff_view(conn, row, {}) for row in rows]

    # -------------------------------------------------------------- inventory

    def location_inventory(
        self, location_id: str, *, delivery_id: str | None = None
    ) -> dict:
        with self.db.read() as conn:
            location = self._require(conn, "locations", location_id, "Location")
            rows = self._holdings(conn, location_id=location_id, delivery_id=delivery_id)
            views = self._holding_views(conn, rows, {})
            buckets: dict[str, list[dict]] = {name: [] for name in HOLDING_STATUSES}
            quarantined: list[dict] = []
            for row, view in zip(rows, views):
                # Quarantined bottles are reported only under 'quarantined'
                # (with their custody state) so that 'available' always means
                # actually transferable, and the buckets partition the stock.
                if row["quarantined"]:
                    quarantined.append(view)
                else:
                    buckets[row["status"]].append(view)
            totals = {name: _sum_serials(bucket) for name, bucket in buckets.items()}
            totals["quarantined"] = _sum_serials(quarantined)
            return {
                "location": dict(location),
                "buckets": buckets,
                "quarantined": quarantined,
                "totals": totals,
            }

    def list_holdings(
        self,
        *,
        delivery_id: str | None = None,
        location_id: str | None = None,
        status: str | None = None,
        quarantined: bool | None = None,
    ) -> list[dict]:
        if status is not None and status not in HOLDING_STATUSES:
            raise Conflict(
                "Unknown holding status.",
                detail={"status": status, "allowed": list(HOLDING_STATUSES)},
            )
        with self.db.read() as conn:
            rows = self._holdings(
                conn,
                delivery_id=delivery_id,
                location_id=location_id,
                status=status,
                quarantined=quarantined,
            )
            return self._holding_views(conn, rows, {})

    # ------------------------------------------------------------- internals

    def _idempotent(
        self,
        conn,
        *,
        key: str,
        fingerprint: str,
        action: str,
        transfer_id: str | None,
        run,
    ):
        existing = conn.execute(
            "SELECT * FROM transfer_operations WHERE idempotency_key = ?", (key,)
        ).fetchone()
        if existing is not None:
            if existing["request_fingerprint"] != fingerprint:
                raise IdempotencyConflict(
                    "This idempotency key was already used with different request content.",
                    detail={
                        "operation_id": existing["id"],
                        "existing_action": existing["action"],
                        "existing_transfer_id": existing["transfer_id"],
                    },
                )
            return json.loads(existing["response_json"]), False
        response, resolved_transfer_id = run()
        conn.execute(
            """
            INSERT INTO transfer_operations
                (id, transfer_id, action, idempotency_key, request_fingerprint,
                 response_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                resolved_transfer_id,
                action,
                key,
                fingerprint,
                _json(response),
                _now(),
            ),
        )
        return response, True

    def _normalize_ranges(self, conn, items: list[dict]) -> list[tuple[str, int, int]]:
        """Validate closed intervals: existence, bounds, ordering, non-overlap."""

        normalized: list[tuple[str, int, int]] = []
        for item in items:
            delivery_id = item["delivery_id"]
            start = int(item["serial_start"])
            end = int(item["serial_end"])
            delivery = conn.execute(
                "SELECT * FROM deliveries WHERE id = ?", (delivery_id,)
            ).fetchone()
            if delivery is None:
                raise NotFound(f"Delivery {delivery_id!r} does not exist.")
            segment = self._segment(conn, delivery["segment_id"])
            if start > end or start < segment["bottle_start"] or end > segment["bottle_end"]:
                raise Conflict(
                    "A bottle range is invalid or lies outside its delivery's "
                    "sealed bottles.",
                    detail={
                        "delivery_id": delivery_id,
                        "requested": {"serial_start": start, "serial_end": end},
                        "available": {
                            "serial_start": segment["bottle_start"],
                            "serial_end": segment["bottle_end"],
                        },
                    },
                )
            normalized.append((delivery_id, start, end))
        self._ensure_no_overlap(
            normalized, message="requested bottle ranges overlap within a delivery"
        )
        return normalized

    def _ensure_no_overlap(
        self, ranges: list[tuple[str, int, int]], *, message: str
    ) -> None:
        ordered = sorted(ranges, key=lambda r: (r[0], r[1], r[2]))
        for (d1, s1, e1), (d2, s2, e2) in zip(ordered, ordered[1:]):
            if d1 == d2 and s2 <= e1:
                raise Conflict(
                    f"Invalid range list: {message}.",
                    detail={
                        "delivery_id": d1,
                        "first_range": {"serial_start": s1, "serial_end": e1},
                        "second_range": {"serial_start": s2, "serial_end": e2},
                    },
                )

    def _ensure_available_at(
        self, conn, *, delivery_id: str, location_id: str, start: int, end: int
    ) -> None:
        rows = conn.execute(
            """
            SELECT * FROM bottle_holdings
            WHERE delivery_id = ? AND location_id = ? AND status = ?
              AND quarantined = 0
            ORDER BY serial_start
            """,
            (delivery_id, location_id, AVAILABLE),
        ).fetchall()
        if not _covered(rows, start, end):
            raise Conflict(
                "A bottle range is not available for transfer at the origin "
                "(it may be quarantined, reserved, in transit or held elsewhere).",
                detail={
                    "delivery_id": delivery_id,
                    "location_id": location_id,
                    "range": {"serial_start": start, "serial_end": end},
                },
            )

    def _ensure_transfer_coverage(
        self,
        conn,
        delivery_id: str,
        transfer_id: str,
        start: int,
        end: int,
        status: str,
    ) -> None:
        rows = conn.execute(
            """
            SELECT * FROM bottle_holdings
            WHERE delivery_id = ? AND transfer_id = ? AND status = ?
            ORDER BY serial_start
            """,
            (delivery_id, transfer_id, status),
        ).fetchall()
        if not _covered(rows, start, end):
            raise Conflict(
                "A bottle range is not part of the transfer's current "
                f"'{status}' bottles.",
                detail={
                    "delivery_id": delivery_id,
                    "range": {"serial_start": start, "serial_end": end},
                    "transfer_id": transfer_id,
                },
            )

    def _take_ranges(
        self,
        conn,
        *,
        delivery_id: str,
        start: int,
        end: int,
        statuses: set[str],
        transfer_id: str | None,
        location_id: str | None = None,
        quarantine_free: bool = False,
        now: str,
    ) -> list[dict]:
        """Carve [start, end] out of matching holdings, returning the pieces.

        The range must be fully covered by matching rows before anything is
        carved; otherwise nothing is changed.
        """

        clauses = ["delivery_id = ?", "status IN (%s)" % ",".join("?" * len(statuses))]
        params: list = [delivery_id, *sorted(statuses)]
        if transfer_id is not None:
            clauses.append("transfer_id = ?")
            params.append(transfer_id)
        if location_id is not None:
            clauses.append("location_id = ?")
            params.append(location_id)
        if quarantine_free:
            clauses.append("quarantined = 0")
        rows = conn.execute(
            f"SELECT * FROM bottle_holdings WHERE {' AND '.join(clauses)} "
            "ORDER BY serial_start",
            params,
        ).fetchall()
        if not _covered(rows, start, end):
            raise Conflict(
                "A bottle range is not fully contained in bottles currently "
                "expected at this step.",
                detail={
                    "delivery_id": delivery_id,
                    "range": {"serial_start": start, "serial_end": end},
                    "expected_statuses": sorted(statuses),
                    "transfer_id": transfer_id,
                    "location_id": location_id,
                },
            )
        pieces: list[dict] = []
        for row in rows:
            piece_start = max(start, row["serial_start"])
            piece_end = min(end, row["serial_end"])
            if piece_start > piece_end:
                continue
            pieces.append(self._carve(conn, row, piece_start, piece_end, now))
        return pieces

    def _carve(self, conn, row, start: int, end: int, now: str) -> dict:
        """Return a holding row covering exactly [start,end]; split the rest."""

        if start == row["serial_start"] and end == row["serial_end"]:
            return dict(row)
        conn.execute("DELETE FROM bottle_holdings WHERE id = ?", (row["id"],))
        if row["serial_start"] < start:
            self._insert_holding(
                conn,
                delivery_id=row["delivery_id"],
                location_id=row["location_id"],
                serial_start=row["serial_start"],
                serial_end=start - 1,
                status=row["status"],
                quarantined=row["quarantined"],
                transfer_id=row["transfer_id"],
                return_to_location_id=row["return_to_location_id"],
                now=now,
            )
        if row["serial_end"] > end:
            self._insert_holding(
                conn,
                delivery_id=row["delivery_id"],
                location_id=row["location_id"],
                serial_start=end + 1,
                serial_end=row["serial_end"],
                status=row["status"],
                quarantined=row["quarantined"],
                transfer_id=row["transfer_id"],
                return_to_location_id=row["return_to_location_id"],
                now=now,
            )
        new_id = self._insert_holding(
            conn,
            delivery_id=row["delivery_id"],
            location_id=row["location_id"],
            serial_start=start,
            serial_end=end,
            status=row["status"],
            quarantined=row["quarantined"],
            transfer_id=row["transfer_id"],
            return_to_location_id=row["return_to_location_id"],
            now=now,
        )
        return dict(
            conn.execute(
                "SELECT * FROM bottle_holdings WHERE id = ?", (new_id,)
            ).fetchone()
        )

    def _insert_holding(
        self,
        conn,
        *,
        delivery_id: str,
        location_id: str,
        serial_start: int,
        serial_end: int,
        status: str,
        quarantined: int,
        transfer_id: str | None,
        return_to_location_id: str | None,
        now: str,
        holding_id: str | None = None,
    ) -> str:
        new_id = holding_id or str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO bottle_holdings
                (id, delivery_id, location_id, serial_start, serial_end,
                 status, quarantined, transfer_id, return_to_location_id,
                 created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id,
                delivery_id,
                location_id,
                serial_start,
                serial_end,
                status,
                quarantined,
                transfer_id,
                return_to_location_id,
                now,
                now,
            ),
        )
        return new_id

    def _holdings(
        self,
        conn,
        *,
        delivery_id: str | None = None,
        location_id: str | None = None,
        status: str | None = None,
        quarantined: bool | None = None,
    ) -> list[sqlite3.Row]:
        clauses, params = [], []
        if delivery_id:
            clauses.append("delivery_id = ?")
            params.append(delivery_id)
        if location_id:
            clauses.append("location_id = ?")
            params.append(location_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if quarantined is not None:
            clauses.append("quarantined = ?")
            params.append(1 if quarantined else 0)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return conn.execute(
            f"SELECT * FROM bottle_holdings {where} "
            "ORDER BY delivery_id, serial_start, id",
            params,
        ).fetchall()

    def _holding_views(self, conn, rows, cache: dict) -> list[dict]:
        return [self._holding_view(conn, row, cache) for row in rows]

    def _holding_view(self, conn, row, cache: dict) -> dict:
        meta = self._segment_meta(conn, row["delivery_id"], cache)
        return {
            "delivery_id": row["delivery_id"],
            "segment_id": meta["segment_id"],
            "location_id": row["location_id"],
            "status": row["status"],
            "quarantined": bool(row["quarantined"]),
            "transfer_id": row["transfer_id"],
            "return_to_location_id": row["return_to_location_id"],
            "serial_start": row["serial_start"],
            "serial_end": row["serial_end"],
            "bottle_start": _label(meta, row["serial_start"]),
            "bottle_end": _label(meta, row["serial_end"]),
            "bottle_count": row["serial_end"] - row["serial_start"] + 1,
        }

    def _segment_meta(self, conn, delivery_id: str, cache: dict) -> dict:
        if delivery_id not in cache:
            row = conn.execute(
                """
                SELECT s.id AS segment_id, s.bottle_prefix, s.bottle_pad_width,
                       s.bottle_start, s.bottle_end
                FROM deliveries d JOIN segments s ON s.id = d.segment_id
                WHERE d.id = ?
                """,
                (delivery_id,),
            ).fetchone()
            if row is None:
                raise NotFound(f"Delivery {delivery_id!r} does not exist.")
            cache[delivery_id] = dict(row)
        return cache[delivery_id]

    def _segment(self, conn, segment_id: str):
        return self._require(conn, "segments", segment_id, "Segment")

    def _has_quarantine_notice(self, conn, delivery_id: str) -> bool:
        return (
            conn.execute(
                "SELECT 1 FROM quarantine_notices WHERE delivery_id = ?",
                (delivery_id,),
            ).fetchone()
            is not None
        )

    def _range_details(self, conn, ranges: list[tuple[str, int, int]]) -> list[dict]:
        cache: dict = {}
        details = []
        for delivery_id, start, end in ranges:
            meta = self._segment_meta(conn, delivery_id, cache)
            details.append(
                {
                    "delivery_id": delivery_id,
                    "serial_start": start,
                    "serial_end": end,
                    "bottle_start": _label(meta, start),
                    "bottle_end": _label(meta, end),
                }
            )
        return details

    def _transfer_view(self, conn, transfer_id: str) -> dict:
        order = self._require(conn, "transfer_orders", transfer_id, "Transfer")
        cache: dict = {}
        items = conn.execute(
            """
            SELECT * FROM transfer_order_items
            WHERE transfer_id = ? ORDER BY delivery_id, serial_start
            """,
            (transfer_id,),
        ).fetchall()
        holdings = conn.execute(
            """
            SELECT * FROM bottle_holdings
            WHERE transfer_id = ?
            ORDER BY status, delivery_id, serial_start
            """,
            (transfer_id,),
        ).fetchall()
        return {
            "id": order["id"],
            "status": order["status"],
            "origin_location_id": order["origin_location_id"],
            "destination_location_id": order["destination_location_id"],
            "note": order["note"],
            "created_by": order["created_by"],
            "created_at": order["created_at"],
            "dispatched_at": order["dispatched_at"],
            "dispatched_by": order["dispatched_by"],
            "closed_at": order["closed_at"],
            "cancelled_at": order["cancelled_at"],
            "cancelled_by": order["cancelled_by"],
            "cancel_reason": order["cancel_reason"],
            "items": [self._item_view(conn, item, cache) for item in items],
            "pending_manifest": self._holding_views(
                conn, [r for r in holdings if r["status"] == RESERVED], cache
            ),
            "in_transit": self._holding_views(
                conn, [r for r in holdings if r["status"] == IN_TRANSIT], cache
            ),
            "pending_return": self._holding_views(
                conn, [r for r in holdings if r["status"] == PENDING_RETURN], cache
            ),
            "handoff_count": conn.execute(
                "SELECT COUNT(*) AS n FROM transfer_handoffs WHERE transfer_id = ?",
                (transfer_id,),
            ).fetchone()["n"],
        }

    def _item_view(self, conn, item, cache: dict) -> dict:
        meta = self._segment_meta(conn, item["delivery_id"], cache)
        return {
            "delivery_id": item["delivery_id"],
            "segment_id": meta["segment_id"],
            "serial_start": item["serial_start"],
            "serial_end": item["serial_end"],
            "bottle_start": _label(meta, item["serial_start"]),
            "bottle_end": _label(meta, item["serial_end"]),
        }

    def _intake_view(self, conn, intake_id: str) -> dict:
        row = self._require(conn, "delivery_intakes", intake_id, "Intake")
        delivery = self._require(conn, "deliveries", row["delivery_id"], "Delivery")
        meta = self._segment_meta(conn, row["delivery_id"], {})
        holdings = self._holdings(conn, delivery_id=row["delivery_id"])
        return {
            "id": row["id"],
            "delivery_id": row["delivery_id"],
            "segment_id": delivery["segment_id"],
            "location_id": row["location_id"],
            "quarantined": bool(row["quarantined"]),
            "actor": row["actor"],
            "created_at": row["created_at"],
            "serial_range": {
                "start": meta["bottle_start"],
                "end": meta["bottle_end"],
            },
            "bottle_start": _label(meta, meta["bottle_start"]),
            "bottle_end": _label(meta, meta["bottle_end"]),
            "holdings": self._holding_views(conn, holdings, {}),
        }

    def _record_handoff(
        self,
        conn,
        *,
        transfer_id: str,
        delivery_id: str,
        start: int,
        end: int,
        action: str,
        outcome: str,
        from_location_id: str,
        to_location_id: str,
        location_id: str,
        actor: str,
        note: str | None,
        now: str,
    ) -> dict:
        handoff_id = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO transfer_handoffs
                (id, transfer_id, delivery_id, serial_start, serial_end,
                 action, outcome, from_location_id, to_location_id,
                 location_id, actor, note, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                handoff_id,
                transfer_id,
                delivery_id,
                start,
                end,
                action,
                outcome,
                from_location_id,
                to_location_id,
                location_id,
                actor,
                note,
                now,
            ),
        )
        return self._handoff_view(
            conn,
            conn.execute(
                "SELECT * FROM transfer_handoffs WHERE id = ?", (handoff_id,)
            ).fetchone(),
            {},
        )

    def _handoff_view(self, conn, row, cache: dict) -> dict:
        meta = self._segment_meta(conn, row["delivery_id"], cache)
        return {
            "id": row["id"],
            "transfer_id": row["transfer_id"],
            "delivery_id": row["delivery_id"],
            "segment_id": meta["segment_id"],
            "action": row["action"],
            "outcome": row["outcome"],
            "serial_start": row["serial_start"],
            "serial_end": row["serial_end"],
            "bottle_start": _label(meta, row["serial_start"]),
            "bottle_end": _label(meta, row["serial_end"]),
            "from_location_id": row["from_location_id"],
            "to_location_id": row["to_location_id"],
            "location_id": row["location_id"],
            "actor": row["actor"],
            "note": row["note"],
            "created_at": row["created_at"],
        }

    def _require(self, conn, table: str, row_id: str, label: str):
        row = conn.execute(
            f"SELECT * FROM {table} WHERE id = ?", (row_id,)
        ).fetchone()
        if row is None:
            raise NotFound(f"{label} {row_id!r} does not exist.")
        return row

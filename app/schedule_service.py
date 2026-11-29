"""Shift-scheduling application service.

Wraps the pure solver in :mod:`app.scheduling` with SQLite persistence and
the confirmation-token lifecycle.  All writes run inside one
``BEGIN IMMEDIATE`` transaction, so a reschedule and a start request can
never interleave: submissions take effect in the order they acquire the
write lock.

Confirmation tokens
-------------------
Every accepted order holds one current token for its current slot.  Any
reschedule that changes the tank or the start rotates the token and bumps
``slot_version``; the previous token can never be used again, even if a
later reschedule happens to restore the old time.  An order whose slot did
not change keeps its token, so unchanged schedules remain confirmable.
Starting an order consumes the token and records the tank run created from
the order's lot, QC profile and slot start.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime

from . import scheduling
from .errors import Conflict, NotFound, Unprocessable
from .scheduling import (
    GRID_US,
    MAX_ORDERS_PER_SHIFT,
    MAX_SHIFT_US,
    MAX_TANKS_PER_SHIFT,
    MIN_OCCUPATION_US,
    Anchor,
    Order,
    Shift,
)
from .timeutil import format_dt, format_us, parse_us, to_us, utc_now

ACCEPTED = "accepted"
STARTED = "started"


def _new_id() -> str:
    return str(uuid.uuid4())


def _new_token() -> str:
    return uuid.uuid4().hex


class ScheduleService:
    def __init__(self, db) -> None:
        self.db = db

    # ------------------------------------------------------------------- setup

    def create_tank(self, *, tank_id: str | None, device_id: str, name: str, actor: str) -> dict:
        tank_id = tank_id or _new_id()
        created_at = format_dt(utc_now())
        with self.db.write() as conn:
            self._require(conn, "devices", device_id, "Temperature device")
            existing = conn.execute(
                "SELECT id FROM tanks WHERE id = ?", (tank_id,)
            ).fetchone()
            if existing is not None:
                raise Conflict(f"Tank {tank_id!r} already exists.")
            try:
                conn.execute(
                    """
                    INSERT INTO tanks (id, device_id, name, created_at, created_by)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (tank_id, device_id, name, created_at, actor),
                )
            except sqlite3.IntegrityError as exc:
                raise Conflict(
                    "A tank is already bound to this temperature device; "
                    "each device maps to at most one tank.",
                    detail={"device_id": device_id},
                ) from exc
        return self.get_tank(tank_id)

    def get_tank(self, tank_id: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute("SELECT * FROM tanks WHERE id = ?", (tank_id,)).fetchone()
        if row is None:
            raise NotFound(f"Tank {tank_id!r} does not exist.")
        return dict(row)

    def list_tanks(self) -> list[dict]:
        with self.db.read() as conn:
            rows = conn.execute("SELECT * FROM tanks ORDER BY id").fetchall()
        return [dict(row) for row in rows]

    def create_shift(
        self, *, starts_at: datetime, ends_at: datetime, tank_ids: list[str], actor: str
    ) -> dict:
        start_us, end_us = to_us(starts_at), to_us(ends_at)
        if start_us >= end_us:
            raise Unprocessable("A shift must end after it starts.")
        if start_us % GRID_US or end_us % GRID_US:
            raise Unprocessable("Shift boundaries must lie on the five-minute grid.")
        if end_us - start_us > MAX_SHIFT_US:
            raise Unprocessable(
                "A shift cannot exceed eight hours.",
                detail={"max_seconds": MAX_SHIFT_US // 1_000_000},
            )
        if not tank_ids:
            raise Unprocessable("A shift must offer at least one tank.")
        if len(tank_ids) > MAX_TANKS_PER_SHIFT:
            raise Unprocessable(
                "A shift can offer at most three tanks.",
                detail={"max_tanks": MAX_TANKS_PER_SHIFT},
            )
        if len(set(tank_ids)) != len(tank_ids):
            raise Unprocessable("Tank ids of a shift must be distinct.")
        shift_id = _new_id()
        now = format_dt(utc_now())
        with self.db.write() as conn:
            for tank_id in tank_ids:
                self._require(conn, "tanks", tank_id, "Tank")
            clash = conn.execute(
                "SELECT id FROM shifts WHERE starts_at < ? AND ends_at > ?",
                (format_us(end_us), format_us(start_us)),
            ).fetchone()
            if clash is not None:
                raise Conflict(
                    "Shifts must not overlap; another shift covers this interval.",
                    detail={"conflicting_shift_id": clash["id"]},
                )
            conn.execute(
                """
                INSERT INTO shifts (id, starts_at, ends_at, created_at, created_by)
                VALUES (?, ?, ?, ?, ?)
                """,
                (shift_id, format_us(start_us), format_us(end_us), now, actor),
            )
            for tank_id in tank_ids:
                conn.execute(
                    """
                    INSERT INTO shift_tanks (shift_id, tank_id, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (shift_id, tank_id, now),
                )
        return self.get_shift(shift_id)

    def get_shift(self, shift_id: str) -> dict:
        with self.db.read() as conn:
            shift = conn.execute(
                "SELECT * FROM shifts WHERE id = ?", (shift_id,)
            ).fetchone()
            if shift is None:
                raise NotFound(f"Shift {shift_id!r} does not exist.")
            tanks = conn.execute(
                """
                SELECT t.* FROM tanks t
                JOIN shift_tanks st ON st.tank_id = t.id
                WHERE st.shift_id = ? ORDER BY t.id
                """,
                (shift_id,),
            ).fetchall()
        return {**dict(shift), "tanks": [dict(row) for row in tanks]}

    def list_shifts(self) -> list[dict]:
        with self.db.read() as conn:
            rows = conn.execute("SELECT id FROM shifts ORDER BY starts_at").fetchall()
        return [self.get_shift(row["id"]) for row in rows]

    # ------------------------------------------------------------ trial orders

    def create_trial_order(
        self,
        *,
        order_no: str,
        material_lot: str,
        qc_profile_id: str,
        allowed_tank_ids: list[str],
        earliest_start: datetime,
        latest_finish: datetime,
        duration_seconds: int,
        actor: str,
    ) -> dict:
        earliest_us, latest_us = to_us(earliest_start), to_us(latest_finish)
        duration_us = int(duration_seconds) * 1_000_000
        self._validate_order_inputs(
            earliest_us=earliest_us,
            latest_us=latest_us,
            duration_us=duration_us,
            allowed_tank_ids=allowed_tank_ids,
        )
        now = format_dt(utc_now())
        with self.db.write() as conn:
            self._require(conn, "qc_profiles", qc_profile_id, "QC profile")
            duplicate = conn.execute(
                "SELECT order_no FROM trial_orders WHERE order_no = ?", (order_no,)
            ).fetchone()
            if duplicate is not None:
                raise Conflict(
                    f"Trial order {order_no!r} already exists.",
                    detail={"order_no": order_no},
                )
            for tank_id in allowed_tank_ids:
                self._require(conn, "tanks", tank_id, "Tank")
            conn.execute(
                """
                INSERT INTO trial_orders
                    (order_no, material_lot, qc_profile_id, earliest_start,
                     latest_finish, duration_seconds, status, slot_version,
                     created_at, created_by)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    order_no,
                    material_lot,
                    qc_profile_id,
                    format_us(earliest_us),
                    format_us(latest_us),
                    duration_seconds,
                    ACCEPTED,
                    now,
                    actor,
                ),
            )
            for tank_id in allowed_tank_ids:
                conn.execute(
                    """
                    INSERT INTO trial_order_tanks (order_no, tank_id, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (order_no, tank_id, now),
                )
            try:
                self._reschedule_locked(conn)
            except Conflict:
                raise
        return self.get_trial_order(order_no)

    def get_trial_order(self, order_no: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM trial_orders WHERE order_no = ?", (order_no,)
            ).fetchone()
            if row is None:
                raise NotFound(f"Trial order {order_no!r} does not exist.")
            tanks = conn.execute(
                """
                SELECT t.* FROM tanks t
                JOIN trial_order_tanks tot ON tot.tank_id = t.id
                WHERE tot.order_no = ? ORDER BY t.id
                """,
                (order_no,),
            ).fetchall()
            run = None
            if row["tank_run_id"] is not None:
                run = conn.execute(
                    "SELECT * FROM tank_runs WHERE id = ?", (row["tank_run_id"],)
                ).fetchone()
        view = dict(row)
        view["duration_us"] = int(row["duration_seconds"]) * 1_000_000
        view["allowed_tanks"] = [dict(tank) for tank in tanks]
        view["tank_run"] = dict(run) if run is not None else None
        return view

    def list_trial_orders(self) -> list[dict]:
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT order_no FROM trial_orders ORDER BY order_no"
            ).fetchall()
        return [self.get_trial_order(row["order_no"]) for row in rows]

    def _validate_order_inputs(
        self,
        *,
        earliest_us: int,
        latest_us: int,
        duration_us: int,
        allowed_tank_ids: list[str],
    ) -> None:
        if earliest_us % GRID_US or latest_us % GRID_US:
            raise Unprocessable(
                "Order time windows must lie on the five-minute grid."
            )
        if duration_us < MIN_OCCUPATION_US:
            raise Unprocessable(
                "An occupation lasts at least ten minutes.",
                detail={"min_seconds": MIN_OCCUPATION_US // 1_000_000},
            )
        if duration_us % GRID_US:
            raise Unprocessable("Occupation duration must be a multiple of five minutes.")
        if earliest_us + duration_us > latest_us:
            raise Unprocessable(
                "The occupation cannot fit between earliest start and latest finish."
            )
        if not allowed_tank_ids:
            raise Unprocessable("An order must allow at least one tank.")
        if len(set(allowed_tank_ids)) != len(allowed_tank_ids):
            raise Unprocessable("Allowed tank ids must be distinct.")

    # ------------------------------------------------------------- maintenance

    def register_maintenance(
        self,
        *,
        shift_id: str,
        tank_id: str,
        starts_at: datetime,
        ends_at: datetime,
        note: str | None,
        actor: str,
    ) -> dict:
        start_us, end_us = to_us(starts_at), to_us(ends_at)
        if start_us >= end_us:
            raise Unprocessable("Maintenance must end after it starts.")
        if start_us % GRID_US or end_us % GRID_US:
            raise Unprocessable(
                "Maintenance boundaries must lie on the five-minute grid."
            )
        if end_us - start_us < MIN_OCCUPATION_US:
            raise Unprocessable(
                "A maintenance slot lasts at least ten minutes.",
                detail={"min_seconds": MIN_OCCUPATION_US // 1_000_000},
            )
        maintenance_id = _new_id()
        now = format_dt(utc_now())
        with self.db.write() as conn:
            shift = self._require(conn, "shifts", shift_id, "Shift")
            self._require(conn, "tanks", tank_id, "Tank")
            in_shift = conn.execute(
                """
                SELECT 1 FROM shift_tanks
                WHERE shift_id = ? AND tank_id = ?
                """,
                (shift_id, tank_id),
            ).fetchone()
            if in_shift is None:
                raise Unprocessable(
                    f"Tank {tank_id!r} is not available in shift {shift_id!r}.",
                    detail={"shift_id": shift_id, "tank_id": tank_id},
                )
            if start_us < parse_us(shift["starts_at"]) or end_us > parse_us(shift["ends_at"]):
                raise Unprocessable("Maintenance must stay inside its shift.")
            conn.execute(
                """
                INSERT INTO tank_maintenance
                    (id, shift_id, tank_id, starts_at, ends_at, note,
                     created_at, created_by)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    maintenance_id,
                    shift_id,
                    tank_id,
                    format_us(start_us),
                    format_us(end_us),
                    note,
                    now,
                    actor,
                ),
            )
            try:
                self._reschedule_locked(conn)
            except Conflict:
                raise
        return self.get_maintenance(maintenance_id)

    def get_maintenance(self, maintenance_id: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM tank_maintenance WHERE id = ?", (maintenance_id,)
            ).fetchone()
        if row is None:
            raise NotFound(f"Maintenance {maintenance_id!r} does not exist.")
        return dict(row)

    def list_maintenance(self, *, shift_id: str | None = None) -> list[dict]:
        with self.db.read() as conn:
            if shift_id is not None:
                rows = conn.execute(
                    "SELECT * FROM tank_maintenance WHERE shift_id = ? ORDER BY starts_at",
                    (shift_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tank_maintenance ORDER BY starts_at"
                ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------ solver

    def _load_shifts(self, conn) -> list[Shift]:
        shift_rows = conn.execute(
            "SELECT * FROM shifts ORDER BY starts_at"
        ).fetchall()
        shifts: list[Shift] = []
        for row in shift_rows:
            tank_rows = conn.execute(
                "SELECT tank_id FROM shift_tanks WHERE shift_id = ? ORDER BY tank_id",
                (row["id"],),
            ).fetchall()
            shifts.append(
                Shift(
                    id=row["id"],
                    start_us=parse_us(row["starts_at"]),
                    end_us=parse_us(row["ends_at"]),
                    tank_ids=tuple(tank["tank_id"] for tank in tank_rows),
                )
            )
        return shifts

    def _load_anchors(self, conn) -> list[Anchor]:
        anchors: list[Anchor] = []
        started = conn.execute(
            "SELECT * FROM trial_orders WHERE status = ? ORDER BY order_no",
            (STARTED,),
        ).fetchall()
        for row in started:
            start_us = parse_us(row["slot_starts_at"])
            duration_us = int(row["duration_seconds"]) * 1_000_000
            anchors.append(
                Anchor(
                    kind="started",
                    shift_id=row["slot_shift_id"],
                    tank_id=row["slot_tank_id"],
                    start_us=start_us,
                    end_us=start_us + duration_us,
                    duration_us=duration_us,
                    needs_operator=True,
                )
            )
        maintenance = conn.execute(
            "SELECT * FROM tank_maintenance ORDER BY id"
        ).fetchall()
        for row in maintenance:
            anchors.append(
                Anchor(
                    kind="maintenance",
                    shift_id=row["shift_id"],
                    tank_id=row["tank_id"],
                    start_us=parse_us(row["starts_at"]),
                    end_us=parse_us(row["ends_at"]),
                )
            )
        return anchors

    def _load_movable_orders(self, conn) -> list[Order]:
        rows = conn.execute(
            "SELECT * FROM trial_orders WHERE status = ? ORDER BY order_no",
            (ACCEPTED,),
        ).fetchall()
        orders: list[Order] = []
        for row in rows:
            tank_rows = conn.execute(
                "SELECT tank_id FROM trial_order_tanks WHERE order_no = ?",
                (row["order_no"],),
            ).fetchall()
            orders.append(
                Order(
                    order_no=row["order_no"],
                    duration_us=int(row["duration_seconds"]) * 1_000_000,
                    earliest_start_us=parse_us(row["earliest_start"]),
                    latest_finish_us=parse_us(row["latest_finish"]),
                    allowed_tank_ids=frozenset(tank["tank_id"] for tank in tank_rows),
                    current_tank_id=row["slot_tank_id"],
                    current_start_us=(
                        parse_us(row["slot_starts_at"])
                        if row["slot_starts_at"] is not None
                        else None
                    ),
                )
            )
        return orders

    def _reschedule_locked(self, conn) -> dict:
        """Re-solve every accepted order against current anchors.

        Must be called inside a write transaction with any new order or
        maintenance row already inserted.  Raises Conflict when no feasible
        schedule exists; the caller rolls back, so the prior schedule is
        preserved bit for bit.
        """

        shifts = self._load_shifts(conn)
        anchors = self._load_anchors(conn)
        orders = self._load_movable_orders(conn)

        try:
            solution = scheduling.solve(orders, anchors, shifts)
        except scheduling.SchedulingError as exc:
            # A new maintenance row clashes with an immovable started order.
            raise Conflict(
                "The maintenance window overlaps a fixed (already started) "
                "occupation and cannot be registered; the existing schedule "
                "is retained.",
                detail={"reason": str(exc)},
            ) from exc
        if solution is None:
            offenders = [order.order_no for order in orders]
            raise Conflict(
                "The requested change cannot be scheduled within the "
                "available shifts; the existing schedule is retained.",
                detail={"unschedulable_order_nos": offenders},
            )

        for order in orders:
            shift_id, tank_id, start_us = solution[order.order_no]
            end_us = start_us + order.duration_us
            row = conn.execute(
                "SELECT * FROM trial_orders WHERE order_no = ?",
                (order.order_no,),
            ).fetchone()
            changed = (
                row["slot_tank_id"] != tank_id
                or row["slot_starts_at"] != format_us(start_us)
            )
            if changed:
                token = _new_token()
                conn.execute(
                    """
                    UPDATE trial_orders
                    SET slot_shift_id = ?, slot_tank_id = ?,
                        slot_starts_at = ?, slot_ends_at = ?,
                        slot_version = slot_version + 1,
                        confirmation_token = ?
                    WHERE order_no = ?
                    """,
                    (
                        shift_id,
                        tank_id,
                        format_us(start_us),
                        format_us(end_us),
                        token,
                        order.order_no,
                    ),
                )
            # Unchanged slot: token and version stay as they are.
        return {
            "moved_order_nos": [
                order.order_no
                for order in orders
                if (
                    order.current_tank_id is not None
                    and (
                        order.current_tank_id != solution[order.order_no][1]
                        or order.current_start_us != solution[order.order_no][2]
                    )
                )
            ]
        }

    # ------------------------------------------------------------- start order

    def start_trial_order(
        self, *, order_no: str, confirmation_token: str, actor: str
    ) -> tuple[dict, bool]:
        """Open a tank run for an accepted order.

        Returns (view, created).  Retrying a successful start with the same
        token returns the original tank run.  A stale or wrong token is a
        conflict and can never open a (different) tank.
        """

        now = format_dt(utc_now())
        with self.db.write() as conn:
            row = conn.execute(
                "SELECT * FROM trial_orders WHERE order_no = ?", (order_no,)
            ).fetchone()
            if row is None:
                raise NotFound(f"Trial order {order_no!r} does not exist.")
            if row["status"] == STARTED:
                # Idempotent retry: only the token that created the run is
                # accepted.  The current token column is consumed at start,
                # so match against the recorded run via a stored marker.
                started_with = conn.execute(
                    "SELECT * FROM start_confirmations WHERE order_no = ?",
                    (order_no,),
                ).fetchone()
                if started_with is not None and started_with["confirmation_token"] == confirmation_token:
                    return self._started_view(conn, row), False
                raise Conflict(
                    "This order has already started; a stale or mismatched "
                    "confirmation cannot start another tank run.",
                    detail={"order_no": order_no, "tank_run_id": row["tank_run_id"]},
                )
            if row["confirmation_token"] != confirmation_token:
                raise Conflict(
                    "The confirmation token does not match the order's current "
                    "slot; rescheduling rotates the token and invalidates old ones.",
                    detail={"order_no": order_no},
                )

            tank = self._require(conn, "tanks", row["slot_tank_id"], "Tank")
            run_id = _new_id()
            event_id = _new_id()
            open_at = row["slot_starts_at"]
            conn.execute(
                """
                INSERT INTO tank_runs
                    (id, material_lot, temperature_device_id, qc_profile_id,
                     created_at, created_by, trial_order_no)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    row["material_lot"],
                    tank["device_id"],
                    row["qc_profile_id"],
                    now,
                    actor,
                    order_no,
                ),
            )
            conn.execute(
                """
                INSERT INTO tank_events
                    (id, tank_run_id, event_type, occurred_at, revision,
                     root_event_id, superseded_by, reason, actor, created_at)
                VALUES (?, ?, 'open', ?, 1, ?, NULL, NULL, ?, ?)
                """,
                (event_id, run_id, open_at, event_id, actor, now),
            )
            conn.execute(
                """
                INSERT INTO start_confirmations
                    (order_no, confirmation_token, tank_run_id, actor, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (order_no, confirmation_token, run_id, actor, now),
            )
            conn.execute(
                """
                UPDATE trial_orders
                SET status = ?, tank_run_id = ?, started_at = ?,
                    confirmation_token = NULL
                WHERE order_no = ?
                """,
                (STARTED, run_id, now, order_no),
            )
            row = conn.execute(
                "SELECT * FROM trial_orders WHERE order_no = ?", (order_no,)
            ).fetchone()
            return self._started_view(conn, row), True

    def _started_view(self, conn, row) -> dict:
        run = conn.execute(
            "SELECT * FROM tank_runs WHERE id = ?", (row["tank_run_id"],)
        ).fetchone()
        event = conn.execute(
            """
            SELECT * FROM tank_events
            WHERE tank_run_id = ? AND event_type = 'open'
              AND superseded_by IS NULL
            """,
            (row["tank_run_id"],),
        ).fetchone()
        return {
            "order_no": row["order_no"],
            "status": row["status"],
            "tank_run": dict(run),
            "open_event": dict(event),
        }

    # ------------------------------------------------------------------ views

    def shift_view(self, shift_id: str) -> dict:
        with self.db.read() as conn:
            shift = self._require(conn, "shifts", shift_id, "Shift")
            tank_rows = conn.execute(
                """
                SELECT t.* FROM tanks t
                JOIN shift_tanks st ON st.tank_id = t.id
                WHERE st.shift_id = ? ORDER BY t.id
                """,
                (shift_id,),
            ).fetchall()
            order_rows = conn.execute(
                """
                SELECT * FROM trial_orders
                WHERE slot_shift_id = ? ORDER BY slot_starts_at, order_no
                """,
                (shift_id,),
            ).fetchall()
            maintenance_rows = conn.execute(
                "SELECT * FROM tank_maintenance WHERE shift_id = ? ORDER BY starts_at",
                (shift_id,),
            ).fetchall()
        orders = []
        for row in order_rows:
            started = row["status"] == STARTED
            orders.append(
                {
                    "order_no": row["order_no"],
                    "tank_id": row["slot_tank_id"],
                    "starts_at": row["slot_starts_at"],
                    "ends_at": row["slot_ends_at"],
                    "status": row["status"],
                    "started": started,
                    "slot_version": row["slot_version"],
                    # Only un-started orders carry a usable confirmation.
                    "confirmation_token": row["confirmation_token"],
                    "tank_run_id": row["tank_run_id"],
                }
            )
        return {
            "id": shift["id"],
            "starts_at": shift["starts_at"],
            "ends_at": shift["ends_at"],
            "tanks": [dict(tank) for tank in tank_rows],
            "trial_order_count": len(orders),
            "orders": orders,
            "maintenance": [dict(row) for row in maintenance_rows],
        }

    def _require(self, conn, table: str, row_id: str, label: str):
        row = conn.execute(
            f"SELECT * FROM {table} WHERE id = ?", (row_id,)
        ).fetchone()
        if row is None:
            raise NotFound(f"{label} {row_id!r} does not exist.")
        return row

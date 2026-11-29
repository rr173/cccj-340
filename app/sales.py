"""Store sales and recall refund redemption for bottles already sold.

A sale is registered against bottles that are *available and not quarantined*
at one location.  The sold bottles leave every location's stock (they went
home with the customer); the sale credential keeps the price segments, the
per-bottle allocation of the amount actually collected and later the redeemed
(refunded) segments.

A refund is only possible for bottles whose original delivery has since
received a quarantine notice.  The returned bottles are written into the
receiving location's quarantined stock, keeping the original delivery id, and
the refund credential records the bottle segments, the amount derived from the
original sale allocation and the receiving location.  Nothing here talks to a
payment provider: only the local books are written.

All amounts are integer cents.  Allocation and every later amount calculation
work on contiguous ranges, never by enumerating bottles, so a continuous
same-price segment costs the same no matter how many bottles it covers.
"""

from __future__ import annotations

import hashlib
import json
import uuid

from .custody import AVAILABLE, CustodyService, _covered
from .errors import (
    Conflict,
    IdempotencyConflict,
    NotFound,
    Unprocessable,
)
from .timeutil import format_dt, utc_now


def _json(value) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _now() -> str:
    return format_dt(utc_now())


def _count(start: int, end: int) -> int:
    return end - start + 1


# ---------------------------------------------------------------------------
# Range / allocation helpers (pure, no bottle enumeration)
# ---------------------------------------------------------------------------


def canonical_price_segments(items: list[dict]) -> list[dict]:
    """Validate price segments and merge adjacent same-price ranges.

    The result is sorted by ``(delivery_id, serial_start)`` and independent of
    the order in which the segments arrived and of how an identical price was
    split into adjacent pieces.  Overlapping or duplicate bottles are
    rejected (the whole request fails).
    """

    if not items:
        raise Conflict("A sale needs at least one bottle range.")
    parsed = []
    for item in items:
        start = int(item["serial_start"])
        end = int(item["serial_end"])
        price = int(item["unit_price_cents"])
        if start > end:
            raise Conflict(
                "A bottle range is invalid: its start exceeds its end.",
                detail={
                    "delivery_id": item["delivery_id"],
                    "serial_start": start,
                    "serial_end": end,
                },
            )
        if price <= 0:
            raise Unprocessable(
                "Every per-bottle list price must be a positive number of cents.",
                detail={"delivery_id": item["delivery_id"], "unit_price_cents": price},
            )
        parsed.append(
            {
                "delivery_id": item["delivery_id"],
                "serial_start": start,
                "serial_end": end,
                "unit_price_cents": price,
            }
        )

    parsed.sort(key=lambda i: (i["delivery_id"], i["serial_start"], i["serial_end"]))
    for first, second in zip(parsed, parsed[1:]):
        if (
            first["delivery_id"] == second["delivery_id"]
            and second["serial_start"] <= first["serial_end"]
        ):
            raise Conflict(
                "Bottle ranges overlap or repeat a bottle within one delivery.",
                detail={
                    "delivery_id": first["delivery_id"],
                    "first_range": {
                        "serial_start": first["serial_start"],
                        "serial_end": first["serial_end"],
                    },
                    "second_range": {
                        "serial_start": second["serial_start"],
                        "serial_end": second["serial_end"],
                    },
                },
            )

    merged: list[dict] = []
    for item in parsed:
        if (
            merged
            and merged[-1]["delivery_id"] == item["delivery_id"]
            and merged[-1]["unit_price_cents"] == item["unit_price_cents"]
            and merged[-1]["serial_end"] + 1 == item["serial_start"]
        ):
            merged[-1]["serial_end"] = item["serial_end"]
        else:
            merged.append(dict(item))
    return merged


def canonical_bottle_ranges(items: list[dict]) -> list[dict]:
    """Validate returned bottle ranges and merge adjacent ones per delivery.

    Reordering and equivalently splitting the same set of bottles produces
    the same canonical list.  Overlapping or duplicate bottles are rejected.
    """

    if not items:
        raise Conflict("A refund needs at least one bottle range.")
    parsed = []
    for item in items:
        start = int(item["serial_start"])
        end = int(item["serial_end"])
        if start > end:
            raise Conflict(
                "A bottle range is invalid: its start exceeds its end.",
                detail={
                    "delivery_id": item["delivery_id"],
                    "serial_start": start,
                    "serial_end": end,
                },
            )
        parsed.append(
            {
                "delivery_id": item["delivery_id"],
                "serial_start": start,
                "serial_end": end,
            }
        )

    parsed.sort(key=lambda i: (i["delivery_id"], i["serial_start"], i["serial_end"]))
    merged: list[dict] = []
    for item in parsed:
        if merged and merged[-1]["delivery_id"] == item["delivery_id"]:
            if item["serial_start"] <= merged[-1]["serial_end"]:
                raise Conflict(
                    "Bottle ranges overlap or repeat a bottle within one delivery.",
                    detail={
                        "delivery_id": item["delivery_id"],
                        "first_range": {
                            "serial_start": merged[-1]["serial_start"],
                            "serial_end": merged[-1]["serial_end"],
                        },
                        "second_range": {
                            "serial_start": item["serial_start"],
                            "serial_end": item["serial_end"],
                        },
                    },
                )
            if item["serial_start"] == merged[-1]["serial_end"] + 1:
                merged[-1]["serial_end"] = item["serial_end"]
                continue
        merged.append(dict(item))
    return merged


def allocate_amount(actual_cents: int, segments: list[dict]) -> list[dict]:
    """Split ``actual_cents`` across bottles by list-price share.

    Each bottle first receives ``floor(actual * price / total)``.  The
    remaining cents go one each to the bottles with the largest fractional
    remainder; ties are broken by delivery id, then by bottle serial.  The
    output is a minimal list of ``(delivery, serial range, per-bottle cents)``
    rows, so its size depends on price tiers, not on the bottle count.
    """

    total_cents = sum(
        _count(s["serial_start"], s["serial_end"]) * s["unit_price_cents"]
        for s in segments
    )
    if total_cents <= 0:
        raise Unprocessable("The list-price total must be positive.")
    if actual_cents < 0:
        raise Unprocessable("The actual amount cannot be negative.")
    if actual_cents > total_cents:
        raise Unprocessable(
            "The actual amount cannot exceed the total of the per-bottle list prices.",
            detail={
                "actual_amount_cents": actual_cents,
                "list_total_cents": total_cents,
            },
        )

    tier_rows = []
    floor_cents = 0
    for segment in segments:
        count = _count(segment["serial_start"], segment["serial_end"])
        product = actual_cents * segment["unit_price_cents"]
        base, remainder = divmod(product, total_cents)
        floor_cents += base * count
        tier_rows.append(
            {
                **segment,
                "count": count,
                "base": base,
                "remainder": remainder,
            }
        )
    leftover = actual_cents - floor_cents
    # Larger remainder first; equal remainders by delivery id, then serial.
    # Serial order only matters within one delivery (canonical segments never
    # overlap), so the key is unambiguous.
    order = sorted(
        range(len(tier_rows)),
        key=lambda i: (
            -tier_rows[i]["remainder"],
            tier_rows[i]["delivery_id"],
            tier_rows[i]["serial_start"],
        ),
    )
    received: dict[int, int] = {}
    for index in order:
        tier = tier_rows[index]
        take = min(tier["count"], leftover)
        received[index] = take
        leftover -= take
        if leftover == 0:
            break
    rows: list[dict] = []
    for index, tier in enumerate(tier_rows):
        take = received.get(index, 0)
        if take:
            rows.append(
                {
                    "delivery_id": tier["delivery_id"],
                    "serial_start": tier["serial_start"],
                    "serial_end": tier["serial_start"] + take - 1,
                    "per_bottle_cents": tier["base"] + 1,
                }
            )
        if take < tier["count"]:
            rows.append(
                {
                    "delivery_id": tier["delivery_id"],
                    "serial_start": tier["serial_start"] + take,
                    "serial_end": tier["serial_end"],
                    "per_bottle_cents": tier["base"],
                }
            )
    if leftover != 0:  # pragma: no cover - guarded by largest-remainder maths
        raise Conflict("Internal allocation error: unassigned cents.")
    return merge_allocation_rows(rows)


def merge_allocation_rows(rows: list[dict]) -> list[dict]:
    """Merge adjacent per-bottle rows of one delivery with the same amount."""

    ordered = sorted(rows, key=lambda r: (r["delivery_id"], r["serial_start"]))
    merged: list[dict] = []
    for row in ordered:
        if (
            merged
            and merged[-1]["delivery_id"] == row["delivery_id"]
            and merged[-1]["per_bottle_cents"] == row["per_bottle_cents"]
            and merged[-1]["serial_end"] + 1 == row["serial_start"]
        ):
            merged[-1]["serial_end"] = row["serial_end"]
        elif row["serial_end"] >= row["serial_start"]:
            merged.append(dict(row))
    return merged


def _rows_cover(rows, start: int, end: int) -> bool:
    ordered = sorted(rows, key=lambda r: r["serial_start"])
    return _covered(ordered, start, end)


def _overlap_count(rows, start: int, end: int) -> int:
    """How many bottles in [start, end] are already covered by ``rows``."""

    total = 0
    for row in rows:
        low = max(start, row["serial_start"])
        high = min(end, row["serial_end"])
        if low <= high:
            total += high - low + 1
    return total


def _overlap_sum(rows, start: int, end: int) -> int:
    """Sum ``per_bottle_cents * overlap`` over rows without expanding bottles."""

    total = 0
    for row in rows:
        low = max(start, row["serial_start"])
        high = min(end, row["serial_end"])
        if low <= high:
            total += (high - low + 1) * row["per_bottle_cents"]
    return total


class SalesService:
    def __init__(self, db) -> None:
        self.db = db
        self.custody = CustodyService(db)

    # ------------------------------------------------------------------ sale

    def register_sale(
        self,
        *,
        sale_no: str,
        location_id: str,
        items: list[dict],
        actual_amount_cents: int,
        actor: str,
    ) -> tuple[dict, bool]:
        with self.db.write() as conn:
            existing = conn.execute(
                "SELECT * FROM sales WHERE sale_no = ?", (sale_no,)
            ).fetchone()
            if existing is not None:
                if existing["request_fingerprint"] != self._sale_fingerprint(
                    location_id, items, actual_amount_cents
                ):
                    raise IdempotencyConflict(
                        "Sale number was already used with different sale content.",
                        detail={"sale_no": sale_no},
                    )
                return self._sale_credential(conn, existing), False

            self._require(conn, "locations", location_id, "Location")
            segments = canonical_price_segments(items)
            for segment in segments:
                delivery = self._require(
                    conn, "deliveries", segment["delivery_id"], "Delivery"
                )
                meta = self.custody._segment_meta(conn, delivery["id"], {})
                if (
                    segment["serial_start"] < meta["bottle_start"]
                    or segment["serial_end"] > meta["bottle_end"]
                ):
                    raise Conflict(
                        "A bottle range lies outside its delivery's sealed bottles.",
                        detail={
                            "delivery_id": delivery["id"],
                            "requested": {
                                "serial_start": segment["serial_start"],
                                "serial_end": segment["serial_end"],
                            },
                            "available": {
                                "serial_start": meta["bottle_start"],
                                "serial_end": meta["bottle_end"],
                            },
                        },
                    )
            list_total = sum(
                _count(s["serial_start"], s["serial_end"]) * s["unit_price_cents"]
                for s in segments
            )
            if actual_amount_cents > list_total:
                raise Unprocessable(
                    "The actual amount cannot exceed the total of the "
                    "per-bottle list prices.",
                    detail={
                        "actual_amount_cents": actual_amount_cents,
                        "list_total_cents": list_total,
                    },
                )
            self._ensure_saleable(conn, location_id, segments)
            allocations = allocate_amount(actual_amount_cents, segments)

            now = _now()
            sale_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO sales
                    (id, sale_no, location_id, actual_amount_cents,
                     list_total_cents, actor, created_at,
                     request_fingerprint, response_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, '')
                """,
                (
                    sale_id,
                    sale_no,
                    location_id,
                    actual_amount_cents,
                    list_total,
                    actor,
                    now,
                    self._sale_fingerprint(location_id, items, actual_amount_cents),
                ),
            )
            for segment in segments:
                conn.execute(
                    """
                    INSERT INTO sale_items
                        (id, sale_id, delivery_id, serial_start, serial_end,
                         unit_price_cents, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        sale_id,
                        segment["delivery_id"],
                        segment["serial_start"],
                        segment["serial_end"],
                        segment["unit_price_cents"],
                        now,
                    ),
                )
            for allocation in allocations:
                conn.execute(
                    """
                    INSERT INTO sale_allocations
                        (id, sale_id, delivery_id, serial_start, serial_end,
                         per_bottle_cents, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        sale_id,
                        allocation["delivery_id"],
                        allocation["serial_start"],
                        allocation["serial_end"],
                        allocation["per_bottle_cents"],
                        now,
                    ),
                )
            # The bottles leave the store with the customer: remove them from
            # every location's stock.  The sale credential is the audit trail.
            for segment in segments:
                pieces = self.custody._take_ranges(
                    conn,
                    delivery_id=segment["delivery_id"],
                    start=segment["serial_start"],
                    end=segment["serial_end"],
                    location_id=location_id,
                    statuses={AVAILABLE},
                    transfer_id=None,
                    quarantine_free=True,
                    now=now,
                )
                for piece in pieces:
                    conn.execute(
                        "DELETE FROM bottle_holdings WHERE id = ?", (piece["id"],)
                    )
            row = conn.execute(
                "SELECT * FROM sales WHERE id = ?", (sale_id,)
            ).fetchone()
            credential = self._sale_credential(conn, row)
            conn.execute(
                "UPDATE sales SET response_json = ? WHERE id = ?",
                (_json(credential), sale_id),
            )
            return credential, True

    def _ensure_saleable(
        self, conn, location_id: str, segments: list[dict]
    ) -> None:
        delivery_ids = sorted({s["delivery_id"] for s in segments})
        placeholders = ",".join("?" * len(delivery_ids))
        rows = conn.execute(
            f"""
            SELECT * FROM bottle_holdings
            WHERE location_id = ? AND status = ? AND quarantined = 0
              AND delivery_id IN ({placeholders})
            ORDER BY delivery_id, serial_start
            """,
            (location_id, AVAILABLE, *delivery_ids),
        ).fetchall()
        by_delivery: dict[str, list] = {}
        for row in rows:
            by_delivery.setdefault(row["delivery_id"], []).append(row)

        # Overlap by construction: merge each delivery's rows so that a walk
        # over [start, end] never rescans rows.  This keeps the check linear
        # in the number of holding rows, never in the number of bottles.
        merged: dict[str, list[tuple[int, int]]] = {}
        for delivery_id, delivery_rows in by_delivery.items():
            spans: list[tuple[int, int]] = []
            for row in delivery_rows:
                if spans and spans[-1][1] + 1 >= row["serial_start"]:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], row["serial_end"]))
                else:
                    spans.append((row["serial_start"], row["serial_end"]))
            merged[delivery_id] = spans

        for segment in segments:
            spans = merged.get(segment["delivery_id"], [])
            if not any(
                low <= segment["serial_start"] and high >= segment["serial_end"]
                for low, high in spans
            ):
                raise Conflict(
                    "A bottle range is not available for sale at this location "
                    "(it may be quarantined, reserved, in transit, sold or held "
                    "elsewhere).",
                    detail={
                        "delivery_id": segment["delivery_id"],
                        "location_id": location_id,
                        "range": {
                            "serial_start": segment["serial_start"],
                            "serial_end": segment["serial_end"],
                        },
                    },
                )

    def get_sale(self, sale_no: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM sales WHERE sale_no = ?", (sale_no,)
            ).fetchone()
            if row is None:
                raise NotFound(f"Sale {sale_no!r} does not exist.")
            return self._sale_view(conn, row)

    def list_sales(self) -> list[dict]:
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT * FROM sales ORDER BY created_at, rowid"
            ).fetchall()
            return [self._sale_view(conn, row) for row in rows]

    def _sale_credential(self, conn, row) -> dict:
        """The credential as issued; independent of later refunds.

        A retry must return exactly what was handed out the first time, so the
        stored response snapshot is replayed rather than rebuilt from current
        state.
        """

        if row["response_json"]:
            return json.loads(row["response_json"])
        return self._sale_view(conn, row, include_refunds=False)

    def _sale_view(self, conn, row, *, include_refunds: bool = True) -> dict:
        cache: dict = {}
        items = conn.execute(
            "SELECT * FROM sale_items WHERE sale_id = ? "
            "ORDER BY delivery_id, serial_start",
            (row["id"],),
        ).fetchall()
        allocations = conn.execute(
            "SELECT * FROM sale_allocations WHERE sale_id = ? "
            "ORDER BY delivery_id, serial_start",
            (row["id"],),
        ).fetchall()
        view = {
            "sale_no": row["sale_no"],
            "location_id": row["location_id"],
            "actual_amount_cents": row["actual_amount_cents"],
            "list_total_cents": row["list_total_cents"],
            "actor": row["actor"],
            "created_at": row["created_at"],
            "items": [
                self._item_view(conn, item, cache, "unit_price_cents")
                for item in items
            ],
            "allocations": [
                self._allocation_view(conn, alloc, cache) for alloc in allocations
            ],
        }
        if include_refunds:
            refunded = conn.execute(
                "SELECT * FROM sale_refund_items WHERE refund_id IN "
                "(SELECT id FROM sale_refunds WHERE sale_id = ?) "
                "ORDER BY delivery_id, serial_start",
                (row["id"],),
            ).fetchall()
            refunds = conn.execute(
                "SELECT * FROM sale_refunds WHERE sale_id = ? ORDER BY created_at, rowid",
                (row["id"],),
            ).fetchall()
            view["refunded_items"] = [
                self._refund_item_view(conn, item, cache) for item in refunded
            ]
            view["refunds"] = [
                self._refund_view(conn, refund) for refund in refunds
            ]
            view["total_refunded_cents"] = sum(r["amount_cents"] for r in refunds)
        return view

    # ---------------------------------------------------------------- refund

    def refund_sale(
        self,
        *,
        sale_no: str,
        refund_no: str,
        location_id: str,
        items: list[dict],
        actor: str,
    ) -> tuple[dict, bool]:
        with self.db.write() as conn:
            sale = conn.execute(
                "SELECT * FROM sales WHERE sale_no = ?", (sale_no,)
            ).fetchone()
            if sale is None:
                raise NotFound(f"Sale {sale_no!r} does not exist.")
            existing = conn.execute(
                "SELECT * FROM sale_refunds WHERE refund_no = ?", (refund_no,)
            ).fetchone()
            if existing is not None:
                if (
                    existing["sale_id"] != sale["id"]
                    or existing["request_fingerprint"]
                    != self._refund_fingerprint(sale["id"], location_id, items)
                ):
                    raise IdempotencyConflict(
                        "Refund request number was already used with different "
                        "refund content.",
                        detail={"refund_no": refund_no},
                    )
                return json.loads(existing["response_json"]), False

            self._require(conn, "locations", location_id, "Location")
            ranges = canonical_bottle_ranges(items)
            sold_rows = conn.execute(
                "SELECT * FROM sale_items WHERE sale_id = ? ORDER BY delivery_id, serial_start",
                (sale["id"],),
            ).fetchall()
            allocation_rows = conn.execute(
                "SELECT * FROM sale_allocations WHERE sale_id = ? "
                "ORDER BY delivery_id, serial_start",
                (sale["id"],),
            ).fetchall()
            refunded_rows = conn.execute(
                "SELECT i.* FROM sale_refund_items i "
                "JOIN sale_refunds r ON r.id = i.refund_id "
                "WHERE r.sale_id = ? ORDER BY i.delivery_id, i.serial_start",
                (sale["id"],),
            ).fetchall()

            for item in ranges:
                delivery = self._require(conn, "deliveries", item["delivery_id"], "Delivery")
                meta = self.custody._segment_meta(conn, delivery["id"], {})
                if (
                    item["serial_start"] < meta["bottle_start"]
                    or item["serial_end"] > meta["bottle_end"]
                ):
                    raise Conflict(
                        "A bottle range lies outside its delivery's sealed bottles.",
                        detail={
                            "delivery_id": delivery["id"],
                            "requested": {
                                "serial_start": item["serial_start"],
                                "serial_end": item["serial_end"],
                            },
                            "available": {
                                "serial_start": meta["bottle_start"],
                                "serial_end": meta["bottle_end"],
                            },
                        },
                    )
                notice = conn.execute(
                    "SELECT 1 FROM quarantine_notices WHERE delivery_id = ?",
                    (delivery["id"],),
                ).fetchone()
                if notice is None:
                    raise Conflict(
                        "The original delivery has no quarantine notice; its "
                        "bottles cannot be redeemed.",
                        detail={"delivery_id": delivery["id"]},
                    )
                sold = [
                    r for r in sold_rows if r["delivery_id"] == item["delivery_id"]
                ]
                if not _rows_cover(sold, item["serial_start"], item["serial_end"]):
                    raise Conflict(
                        "A bottle range was not part of this sale.",
                        detail={
                            "delivery_id": delivery["id"],
                            "range": {
                                "serial_start": item["serial_start"],
                                "serial_end": item["serial_end"],
                            },
                        },
                    )
                already = [
                    r for r in refunded_rows if r["delivery_id"] == item["delivery_id"]
                ]
                if _overlap_count(already, item["serial_start"], item["serial_end"]):
                    raise Conflict(
                        "A bottle range has already been refunded.",
                        detail={
                            "delivery_id": delivery["id"],
                            "range": {
                                "serial_start": item["serial_start"],
                                "serial_end": item["serial_end"],
                            },
                        },
                    )

            refund_items = []
            for item in ranges:
                allocations = [
                    r
                    for r in allocation_rows
                    if r["delivery_id"] == item["delivery_id"]
                ]
                refund_items.append(
                    {
                        "delivery_id": item["delivery_id"],
                        "serial_start": item["serial_start"],
                        "serial_end": item["serial_end"],
                        "amount_cents": _overlap_sum(
                            allocations, item["serial_start"], item["serial_end"]
                        ),
                    }
                )
            total = sum(item["amount_cents"] for item in refund_items)
            now = _now()
            refund_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO sale_refunds
                    (id, refund_no, sale_id, location_id, amount_cents, actor,
                     created_at, request_fingerprint, response_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, '')
                """,
                (
                    refund_id,
                    refund_no,
                    sale["id"],
                    location_id,
                    total,
                    actor,
                    now,
                    self._refund_fingerprint(sale["id"], location_id, items),
                ),
            )
            for item in refund_items:
                conn.execute(
                    """
                    INSERT INTO sale_refund_items
                        (id, refund_id, delivery_id, serial_start, serial_end,
                         amount_cents, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        refund_id,
                        item["delivery_id"],
                        item["serial_start"],
                        item["serial_end"],
                        item["amount_cents"],
                        now,
                    ),
                )
                # Returned bottles enter the receiving location's quarantine
                # stock, keeping the original delivery identity.
                self.custody._insert_holding(
                    conn,
                    delivery_id=item["delivery_id"],
                    location_id=location_id,
                    serial_start=item["serial_start"],
                    serial_end=item["serial_end"],
                    status=AVAILABLE,
                    quarantined=1,
                    transfer_id=None,
                    return_to_location_id=None,
                    now=now,
                )
            row = conn.execute(
                "SELECT * FROM sale_refunds WHERE id = ?", (refund_id,)
            ).fetchone()
            credential = self._refund_view(conn, row)
            conn.execute(
                "UPDATE sale_refunds SET response_json = ? WHERE id = ?",
                (_json(credential), refund_id),
            )
            return credential, True

    def get_refund(self, sale_no: str, refund_no: str) -> dict:
        with self.db.read() as conn:
            sale = conn.execute(
                "SELECT id FROM sales WHERE sale_no = ?", (sale_no,)
            ).fetchone()
            if sale is None:
                raise NotFound(f"Sale {sale_no!r} does not exist.")
            row = conn.execute(
                "SELECT * FROM sale_refunds WHERE refund_no = ?", (refund_no,)
            ).fetchone()
            if row is None:
                raise NotFound(f"Refund {refund_no!r} does not exist.")
            if row["sale_id"] != sale["id"]:
                raise NotFound(f"Refund {refund_no!r} does not belong to this sale.")
            return json.loads(row["response_json"])

    def _refund_view(self, conn, row) -> dict:
        cache: dict = {}
        sale = conn.execute(
            "SELECT sale_no FROM sales WHERE id = ?", (row["sale_id"],)
        ).fetchone()
        items = conn.execute(
            "SELECT * FROM sale_refund_items WHERE refund_id = ? "
            "ORDER BY delivery_id, serial_start",
            (row["id"],),
        ).fetchall()
        return {
            "refund_no": row["refund_no"],
            "sale_no": sale["sale_no"] if sale else None,
            "location_id": row["location_id"],
            "amount_cents": row["amount_cents"],
            "actor": row["actor"],
            "created_at": row["created_at"],
            "items": [self._refund_item_view(conn, item, cache) for item in items],
        }

    # --------------------------------------------------------------- views

    def _item_view(self, conn, item, cache: dict, price_field: str) -> dict:
        meta = self.custody._segment_meta(conn, item["delivery_id"], cache)
        return {
            "delivery_id": item["delivery_id"],
            "segment_id": meta["segment_id"],
            "serial_start": item["serial_start"],
            "serial_end": item["serial_end"],
            "bottle_start": self._label(meta, item["serial_start"]),
            "bottle_end": self._label(meta, item["serial_end"]),
            "bottle_count": _count(item["serial_start"], item["serial_end"]),
            price_field: item[price_field],
            "list_amount_cents": _count(item["serial_start"], item["serial_end"])
            * item[price_field],
        }

    def _allocation_view(self, conn, row, cache: dict) -> dict:
        meta = self.custody._segment_meta(conn, row["delivery_id"], cache)
        count = _count(row["serial_start"], row["serial_end"])
        return {
            "delivery_id": row["delivery_id"],
            "segment_id": meta["segment_id"],
            "serial_start": row["serial_start"],
            "serial_end": row["serial_end"],
            "bottle_start": self._label(meta, row["serial_start"]),
            "bottle_end": self._label(meta, row["serial_end"]),
            "bottle_count": count,
            "per_bottle_cents": row["per_bottle_cents"],
            "amount_cents": count * row["per_bottle_cents"],
        }

    def _refund_item_view(self, conn, row, cache: dict) -> dict:
        meta = self.custody._segment_meta(conn, row["delivery_id"], cache)
        return {
            "delivery_id": row["delivery_id"],
            "segment_id": meta["segment_id"],
            "serial_start": row["serial_start"],
            "serial_end": row["serial_end"],
            "bottle_start": self._label(meta, row["serial_start"]),
            "bottle_end": self._label(meta, row["serial_end"]),
            "bottle_count": _count(row["serial_start"], row["serial_end"]),
            "amount_cents": row["amount_cents"],
        }

    @staticmethod
    def _label(meta: dict, serial: int) -> str:
        return f"{meta['bottle_prefix']}{str(serial).zfill(meta['bottle_pad_width'])}"

    # ---------------------------------------------------------- fingerprints

    def _sale_fingerprint(
        self, location_id: str, items: list[dict], actual_amount_cents: int
    ) -> str:
        canonical = canonical_price_segments(items)
        payload = {
            "location_id": location_id,
            "actual_amount_cents": actual_amount_cents,
            "items": [
                [
                    s["delivery_id"],
                    s["serial_start"],
                    s["serial_end"],
                    s["unit_price_cents"],
                ]
                for s in canonical
            ],
        }
        return hashlib.sha256(_json(payload).encode()).hexdigest()

    def _refund_fingerprint(
        self, sale_id: str, location_id: str, items: list[dict]
    ) -> str:
        canonical = canonical_bottle_ranges(items)
        payload = {
            "sale_id": sale_id,
            "location_id": location_id,
            "items": [
                [s["delivery_id"], s["serial_start"], s["serial_end"]]
                for s in canonical
            ],
        }
        return hashlib.sha256(_json(payload).encode()).hexdigest()

    # ---------------------------------------------------------------- helpers

    def _require(self, conn, table: str, row_id: str, label: str):
        row = conn.execute(
            f"SELECT * FROM {table} WHERE id = ?", (row_id,)
        ).fetchone()
        if row is None:
            raise NotFound(f"{label} {row_id!r} does not exist.")
        return row

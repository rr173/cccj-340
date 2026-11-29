"""Store sales, amount allocation and recall refund redemption."""

import os
import sys
import time
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db import Database  # noqa: E402
from app.errors import (  # noqa: E402
    Conflict,
    IdempotencyConflict,
    NotFound,
    Unprocessable,
)
from app.sales import (  # noqa: E402
    allocate_amount,
    canonical_bottle_ranges,
    canonical_price_segments,
)
from app.service import Service  # noqa: E402

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def at(minutes: float) -> datetime:
    return BASE + timedelta(minutes=minutes)


@pytest.fixture()
def svc(tmp_path):
    db = Database(str(tmp_path / "sales.db"))
    db.initialize()
    return Service(db)


_counter = [0]


def make_delivery(svc, prefix, start=1, end=3, minute=None):
    """Build a qualified run, a claimed delivery, and its first intake."""

    _counter[0] += 1
    offset = _counter[0] * 100
    profile = svc.create_qc_profile(
        name="p", threshold_c=85, required_seconds=600, max_gap_seconds=60, actor="qa"
    )
    device = svc.create_device(name="probe", actor="qa")
    run = svc.create_tank_run(
        material_lot="L", device_id=device["id"], qc_profile_id=profile["id"], actor="qa"
    )
    svc.record_event(run_id=run["id"], event_type="open", occurred_at=at(offset), actor="op")
    records = {}
    for delta in range(0, 16):
        records[delta] = svc.record_temperature(
            device_id=device["id"], observed_at=at(offset + delta), celsius=87, actor="p"
        )["id"]
    segment = svc.create_segment(
        run_id=run["id"],
        started_at=at(offset + 12),
        ended_at=at(offset + 13),
        bottle_prefix=prefix,
        bottle_start=start,
        bottle_end=end,
        bottle_pad_width=4,
        actor="op",
    )
    cert, _ = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
    )
    delivery, _ = svc.claim_segment(
        segment_id=segment["id"],
        claimed_by="worker",
        idempotency_key="claim-" + segment["id"],
        request_fingerprint="fp",
        observed_certificate_id=cert["id"],
    )
    location = svc.custody.create_location(name="shop-" + prefix, actor="clerk")
    svc.custody.intake_delivery(
        delivery_id=delivery["id"],
        location_id=location["id"],
        actor="clerk",
        idempotency_key="intake-" + delivery["id"],
        request_fingerprint="fp-intake",
    )
    return {
        "run": run,
        "records": records,
        "segment": segment,
        "delivery": delivery,
        "location": location,
        "prefix": prefix,
        "start": start,
        "end": end,
    }


def choose_quarantine(svc, item):
    """Make one temperature revision invalidate the delivery's certificate."""

    svc.correct_temperature(
        record_id=item["records"][6], celsius=70, reason="recall", actor="qa"
    )


def move_to(svc, item, location, key):
    """Move an intaken delivery's full serial range to another location."""

    order, _ = svc.custody.create_transfer(
        origin_location_id=item["location"]["id"],
        destination_location_id=location["id"],
        items=[
            {
                "delivery_id": item["delivery"]["id"],
                "serial_start": item["start"],
                "serial_end": item["end"],
            }
        ],
        note=None,
        actor="clerk",
        idempotency_key="move-" + key,
        request_fingerprint="fp-move-" + key,
    )
    svc.custody.dispatch_transfer(
        transfer_id=order["id"],
        manifest=[
            {
                "delivery_id": item["delivery"]["id"],
                "serial_start": item["start"],
                "serial_end": item["end"],
            }
        ],
        actor="clerk",
        note=None,
        idempotency_key="dispatch-" + key,
        request_fingerprint="fp-dispatch-" + key,
    )
    svc.custody.record_receipts(
        transfer_id=order["id"],
        receive=[
            {
                "delivery_id": item["delivery"]["id"],
                "serial_start": item["start"],
                "serial_end": item["end"],
            }
        ],
        reject=[],
        actor="receiver",
        note=None,
        idempotency_key="receipt-" + key,
        request_fingerprint="fp-receipt-" + key,
    )
    item["location"] = location
    return item


def sale_items(*ranges):
    return [
        {
            "delivery_id": item["delivery"]["id"],
            "serial_start": start,
            "serial_end": end,
            "unit_price_cents": price,
        }
        for item, start, end, price in ranges
    ]


def do_sale(svc, sale_no, location, items, actual, actor="clerk"):
    return svc.sales.register_sale(
        sale_no=sale_no,
        location_id=location["id"],
        items=items,
        actual_amount_cents=actual,
        actor=actor,
    )


def do_refund(svc, sale_no, refund_no, location, items, actor="clerk"):
    return svc.sales.refund_sale(
        sale_no=sale_no,
        refund_no=refund_no,
        location_id=location["id"],
        items=items,
        actor=actor,
    )


def plain_ranges(*ranges):
    return [
        {"delivery_id": item["delivery"]["id"], "serial_start": start, "serial_end": end}
        for item, start, end in ranges
    ]


# ------------------------------------------------------------ allocation maths


def test_allocation_splits_by_list_price_with_largest_remainder():
    segments = canonical_price_segments(
        [
            {"delivery_id": "d1", "serial_start": 1, "serial_end": 2, "unit_price_cents": 333},
            {"delivery_id": "d2", "serial_start": 1, "serial_end": 1, "unit_price_cents": 333},
            {"delivery_id": "d2", "serial_start": 2, "serial_end": 2, "unit_price_cents": 334},
        ]
    )
    rows = allocate_amount(1000, segments)
    total = sum((r["serial_end"] - r["serial_start"] + 1) * r["per_bottle_cents"] for r in rows)
    assert total == 1000
    assert rows == [
        {"delivery_id": "d1", "serial_start": 1, "serial_end": 2, "per_bottle_cents": 250},
        {"delivery_id": "d2", "serial_start": 1, "serial_end": 2, "per_bottle_cents": 250},
    ]


def test_allocation_ties_go_by_delivery_then_serial():
    segments = canonical_price_segments(
        [
            {"delivery_id": "d1", "serial_start": 1, "serial_end": 2, "unit_price_cents": 100},
            {"delivery_id": "d2", "serial_start": 1, "serial_end": 2, "unit_price_cents": 100},
        ]
    )
    # Every bottle has the same remainder; the two spare cents go to d1/1 and d1/2.
    assert allocate_amount(2, segments) == [
        {"delivery_id": "d1", "serial_start": 1, "serial_end": 2, "per_bottle_cents": 1},
        {"delivery_id": "d2", "serial_start": 1, "serial_end": 2, "per_bottle_cents": 0},
    ]


def test_allocation_prefers_larger_remainder_and_respects_zero():
    segments = canonical_price_segments(
        [
            {"delivery_id": "d", "serial_start": 1, "serial_end": 1, "unit_price_cents": 1},
            {"delivery_id": "d", "serial_start": 2, "serial_end": 2, "unit_price_cents": 2},
        ]
    )
    assert allocate_amount(1, segments) == [
        {"delivery_id": "d", "serial_start": 1, "serial_end": 1, "per_bottle_cents": 0},
        {"delivery_id": "d", "serial_start": 2, "serial_end": 2, "per_bottle_cents": 1},
    ]
    assert allocate_amount(0, segments) == [
        {"delivery_id": "d", "serial_start": 1, "serial_end": 2, "per_bottle_cents": 0},
    ]
    with pytest.raises(Unprocessable):
        allocate_amount(4, segments)


def test_canonical_forms_ignore_order_and_equivalent_splitting():
    a = canonical_price_segments(
        [
            {"delivery_id": "d", "serial_start": 1, "serial_end": 4, "unit_price_cents": 100},
            {"delivery_id": "e", "serial_start": 1, "serial_end": 2, "unit_price_cents": 300},
        ]
    )
    b = canonical_price_segments(
        [
            {"delivery_id": "e", "serial_start": 2, "serial_end": 2, "unit_price_cents": 300},
            {"delivery_id": "d", "serial_start": 3, "serial_end": 4, "unit_price_cents": 100},
            {"delivery_id": "e", "serial_start": 1, "serial_end": 1, "unit_price_cents": 300},
            {"delivery_id": "d", "serial_start": 2, "serial_end": 2, "unit_price_cents": 100},
            {"delivery_id": "d", "serial_start": 1, "serial_end": 1, "unit_price_cents": 100},
        ]
    )
    assert a == b
    assert allocate_amount(7, a) == allocate_amount(7, b)

    with pytest.raises(Conflict):
        canonical_price_segments(
            [
                {"delivery_id": "d", "serial_start": 1, "serial_end": 3, "unit_price_cents": 1},
                {"delivery_id": "d", "serial_start": 3, "serial_end": 4, "unit_price_cents": 1},
            ]
        )
    with pytest.raises(Unprocessable):
        canonical_price_segments(
            [{"delivery_id": "d", "serial_start": 1, "serial_end": 1, "unit_price_cents": 0}]
        )
    assert canonical_bottle_ranges(
        [
            {"delivery_id": "d", "serial_start": 5, "serial_end": 6},
            {"delivery_id": "d", "serial_start": 1, "serial_end": 2},
        ]
    ) == [{"delivery_id": "d", "serial_start": 1, "serial_end": 2},
          {"delivery_id": "d", "serial_start": 5, "serial_end": 6}]


# --------------------------------------------------------------------- sales


def test_sale_deducts_stock_and_keeps_a_credential(svc):
    a = make_delivery(svc, "A-", 1, 4)
    other = svc.custody.create_location(name="other", actor="clerk")
    credential, created = do_sale(
        svc,
        "S-1",
        a["location"],
        sale_items((a, 1, 3, 500)),
        1200,
    )
    assert created
    assert credential["sale_no"] == "S-1"
    assert credential["actual_amount_cents"] == 1200
    assert credential["list_total_cents"] == 1500
    assert credential["items"][0]["bottle_start"] == "A-0001"
    assert credential["items"][0]["unit_price_cents"] == 500
    assert credential["allocations"] == [
        {
            "delivery_id": a["delivery"]["id"],
            "segment_id": a["segment"]["id"],
            "serial_start": 1,
            "serial_end": 3,
            "bottle_start": "A-0001",
            "bottle_end": "A-0003",
            "bottle_count": 3,
            "per_bottle_cents": 400,
            "amount_cents": 1200,
        }
    ]

    inventory = svc.custody.location_inventory(a["location"]["id"])
    assert inventory["totals"]["available"] == 1
    assert [(h["serial_start"], h["serial_end"]) for h in inventory["buckets"]["available"]] == [
        (4, 4)
    ]
    assert svc.custody.location_inventory(other["id"])["totals"]["available"] == 0
    # The sold bottles are in no location's stock at all.
    assert all(
        h["serial_start"] > 3 or h["serial_end"] < 1 for h in svc.custody.list_holdings()
    )
    assert svc.sales.get_sale("S-1")["refunds"] == []
    assert svc.sales.get_sale("S-1")["refunded_items"] == []


def test_sale_requires_available_unquarantined_bottles_and_rejects_whole_request(svc):
    a = make_delivery(svc, "A-", 1, 4)
    b = make_delivery(svc, "B-", 1, 2)
    before = svc.custody.location_inventory(a["location"]["id"])["totals"]["available"]

    with pytest.raises(Conflict):
        do_sale(
            svc,
            "S-out",
            a["location"],
            sale_items((a, 1, 5, 100)),
            100,
        )
    with pytest.raises(Conflict):
        # b is held at another location.
        do_sale(
            svc,
            "S-elsewhere",
            a["location"],
            sale_items((b, 1, 1, 100)),
            100,
        )
    with pytest.raises(Unprocessable):
        do_sale(svc, "S-price", a["location"], sale_items((a, 1, 1, 0)), 0)
    with pytest.raises(Unprocessable):
        do_sale(svc, "S-over", a["location"], sale_items((a, 1, 2, 100)), 201)
    with pytest.raises(Conflict):
        do_sale(
            svc,
            "S-dup",
            a["location"],
            sale_items((a, 1, 2, 100), (a, 2, 3, 100)),
            100,
        )
    assert svc.custody.location_inventory(a["location"]["id"])["totals"]["available"] == before
    assert svc.sales.list_sales() == []

    # Quarantined bottles cannot be sold either.
    choose_quarantine(svc, b)
    with pytest.raises(Conflict):
        do_sale(svc, "S-q", b["location"], sale_items((b, 1, 1, 100)), 100)
    assert svc.sales.list_sales() == []


def test_sale_rejects_reserved_and_already_sold_bottles(svc):
    a = make_delivery(svc, "A-", 1, 4)
    line = svc.custody.create_location(name="line", actor="clerk")
    svc.custody.create_transfer(
        origin_location_id=a["location"]["id"],
        destination_location_id=line["id"],
        items=[{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2}],
        note=None,
        actor="clerk",
        idempotency_key="t1",
        request_fingerprint="fp-t1",
    )
    with pytest.raises(Conflict):
        do_sale(svc, "S-reserved", a["location"], sale_items((a, 1, 1, 100)), 100)
    assert svc.custody.location_inventory(a["location"]["id"])["totals"]["reserved"] == 2

    do_sale(svc, "S-ok", a["location"], sale_items((a, 3, 3, 100)), 100)
    with pytest.raises(Conflict):
        do_sale(svc, "S-again", a["location"], sale_items((a, 3, 3, 100)), 100)


def test_sale_zero_actual_amount_is_allowed(svc):
    a = make_delivery(svc, "A-", 1, 2)
    credential, _ = do_sale(svc, "S-free", a["location"], sale_items((a, 1, 2, 250)), 0)
    assert credential["actual_amount_cents"] == 0
    assert credential["allocations"] == [
        {
            "delivery_id": a["delivery"]["id"],
            "segment_id": a["segment"]["id"],
            "serial_start": 1,
            "serial_end": 2,
            "bottle_start": "A-0001",
            "bottle_end": "A-0002",
            "bottle_count": 2,
            "per_bottle_cents": 0,
            "amount_cents": 0,
        }
    ]


def test_equivalent_sale_requests_allocate_identically(svc):
    """Reordered and re-split price segments store the same allocation."""

    a = make_delivery(svc, "A-", 1, 4)
    b = make_delivery(svc, "B-", 1, 2)
    move_to(svc, b, a["location"], "b1")
    first_items = [
        {"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2,
         "unit_price_cents": 333},
        {"delivery_id": a["delivery"]["id"], "serial_start": 3, "serial_end": 4,
         "unit_price_cents": 333},
        {"delivery_id": b["delivery"]["id"], "serial_start": 1, "serial_end": 2,
         "unit_price_cents": 334},
    ]
    sale, _ = do_sale(svc, "S-a", a["location"], first_items, 1000)
    # The stored allocation is exactly the pure allocation of the canonical
    # (merged, sorted) price segments.
    canonical = canonical_price_segments(first_items)
    expected = allocate_amount(1000, canonical)
    assert [
        (r["delivery_id"], r["serial_start"], r["serial_end"], r["per_bottle_cents"])
        for r in sale["allocations"]
    ] == [
        (r["delivery_id"], r["serial_start"], r["serial_end"], r["per_bottle_cents"])
        for r in expected
    ]
    # A differently ordered, differently split spelling has the same canonical
    # segments, so it allocates identically and is the same sale request.
    other_spelling = [
        {"delivery_id": b["delivery"]["id"], "serial_start": 2, "serial_end": 2,
         "unit_price_cents": 334},
        {"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 4,
         "unit_price_cents": 333},
        {"delivery_id": b["delivery"]["id"], "serial_start": 1, "serial_end": 1,
         "unit_price_cents": 334},
    ]
    assert canonical_price_segments(other_spelling) == canonical
    assert allocate_amount(1000, canonical_price_segments(other_spelling)) == expected
    replay, created = do_sale(svc, "S-a", a["location"], other_spelling, 1000)
    assert not created and replay == sale


# ------------------------------------------------------------------- refunds


def test_refund_requires_quarantine_notice(svc):
    a = make_delivery(svc, "A-", 1, 3)
    do_sale(svc, "S-1", a["location"], sale_items((a, 1, 3, 100)), 300)
    with pytest.raises(Conflict):
        do_refund(svc, "S-1", "R-1", a["location"], plain_ranges((a, 1, 1)))
    assert svc.sales.get_sale("S-1")["refunds"] == []


def test_partial_refunds_use_original_allocated_shares_and_quarantine_stock(svc):
    a = make_delivery(svc, "A-", 1, 4)
    b = make_delivery(svc, "B-", 1, 2)
    move_to(svc, b, a["location"], "b2")
    do_sale(
        svc,
        "S-1",
        a["location"],
        [
            {"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 3,
             "unit_price_cents": 100},
            {"delivery_id": b["delivery"]["id"], "serial_start": 1, "serial_end": 2,
             "unit_price_cents": 100},
        ],
        5,  # 5 cents over 5 bottles: one cent each
    )
    choose_quarantine(svc, a)
    choose_quarantine(svc, b)

    returns = svc.custody.create_location(name="returns", actor="clerk")
    first, created = do_refund(
        svc, "S-1", "R-1", returns, plain_ranges((a, 1, 3), (b, 1, 1))
    )
    assert created
    assert first["sale_no"] == "S-1"
    assert first["location_id"] == returns["id"]
    assert first["amount_cents"] == 4
    assert sorted(
        (i["delivery_id"], i["serial_start"], i["serial_end"], i["amount_cents"])
        for i in first["items"]
    ) == sorted([
        (a["delivery"]["id"], 1, 3, 3),
        (b["delivery"]["id"], 1, 1, 1),
    ])

    view = svc.sales.get_sale("S-1")
    assert sorted(
        (i["delivery_id"], i["serial_start"], i["serial_end"], i["amount_cents"])
        for i in view["refunded_items"]
    ) == sorted([
        (a["delivery"]["id"], 1, 3, 3),
        (b["delivery"]["id"], 1, 1, 1),
    ])
    assert view["total_refunded_cents"] == 4
    assert [r["refund_no"] for r in view["refunds"]] == ["R-1"]

    # Returned bottles are in the receiving location's quarantine stock and
    # keep the original delivery identity.
    inventory = svc.custody.location_inventory(returns["id"])
    assert inventory["totals"]["available"] == 0
    assert inventory["totals"]["quarantined"] == 4
    held = {(h["delivery_id"], h["serial_start"], h["serial_end"]) for h in inventory["quarantined"]}
    assert held == {
        (a["delivery"]["id"], 1, 3),
        (b["delivery"]["id"], 1, 1),
    }
    # Nothing is left behind in the selling shop.
    # Serial 4 of A was never sold and stays at the shop, quarantined because
    # the recall covers the whole original delivery.
    assert svc.custody.location_inventory(a["location"]["id"])["totals"] == {
        "available": 0, "reserved": 0, "in_transit": 0, "pending_return": 0,
        "quarantined": 1,
    }

    # A second refund can redeem the remaining bottle; a repeated bottle fails.
    with pytest.raises(Conflict):
        do_refund(svc, "S-1", "R-dup", returns, plain_ranges((a, 2, 2)))
    second, _ = do_refund(svc, "S-1", "R-2", returns, plain_ranges((b, 2, 2)))
    assert second["amount_cents"] == 1
    assert svc.sales.get_sale("S-1")["total_refunded_cents"] == 5


def test_refund_rejects_unqualified_out_of_bounds_and_repeated_bottles_atomically(svc):
    a = make_delivery(svc, "A-", 1, 4)
    b = make_delivery(svc, "B-", 1, 2)
    move_to(svc, b, a["location"], "b3")
    do_sale(
        svc,
        "S-1",
        a["location"],
        [
            {"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2,
             "unit_price_cents": 100},
            {"delivery_id": b["delivery"]["id"], "serial_start": 1, "serial_end": 2,
             "unit_price_cents": 100},
        ],
        400,
    )
    choose_quarantine(svc, a)  # b stays un-quarantined
    returns = svc.custody.create_location(name="returns", actor="clerk")

    # One ineligible bottle fails the whole refund.
    with pytest.raises(Conflict):
        do_refund(svc, "S-1", "R-mixed", returns, plain_ranges((a, 1, 1), (b, 1, 1)))
    # Out of bounds.
    with pytest.raises(Conflict):
        do_refund(svc, "S-1", "R-oob", returns, plain_ranges((a, 1, 5)))
    # Not part of the sale.
    with pytest.raises(Conflict):
        do_refund(svc, "S-1", "R-unsold", returns, plain_ranges((a, 3, 3)))
    # Repeated/overlapping bottles inside one request.
    with pytest.raises(Conflict):
        do_refund(svc, "S-1", "R-overlap", returns, plain_ranges((a, 1, 2), (a, 2, 2)))
    assert svc.sales.get_sale("S-1")["refunds"] == []
    assert svc.custody.location_inventory(returns["id"])["totals"]["quarantined"] == 0

    # The valid bottle still works afterwards; the failed requests booked nothing.
    refund, _ = do_refund(svc, "S-1", "R-ok", returns, plain_ranges((a, 1, 1)))
    assert refund["amount_cents"] == 100
    with pytest.raises(NotFound):
        svc.sales.get_refund("S-1", "R-mixed")


def test_zero_amount_refund_is_recorded(svc):
    a = make_delivery(svc, "A-", 1, 2)
    do_sale(svc, "S-free", a["location"], sale_items((a, 1, 2, 500)), 0)
    choose_quarantine(svc, a)
    returns = svc.custody.create_location(name="returns", actor="clerk")
    refund, created = do_refund(svc, "S-free", "R-free", returns, plain_ranges((a, 1, 2)))
    assert created and refund["amount_cents"] == 0
    assert [(i["serial_start"], i["serial_end"], i["amount_cents"])
            for i in refund["items"]] == [(1, 2, 0)]
    assert svc.sales.get_sale("S-free")["total_refunded_cents"] == 0
    assert svc.custody.location_inventory(returns["id"])["totals"]["quarantined"] == 2


def test_refunded_bottles_cannot_be_sold_again_because_they_are_quarantined(svc):
    a = make_delivery(svc, "A-", 1, 2)
    do_sale(svc, "S-1", a["location"], sale_items((a, 1, 2, 100)), 200)
    choose_quarantine(svc, a)
    do_refund(svc, "S-1", "R-1", a["location"], plain_ranges((a, 1, 2)))
    with pytest.raises(Conflict):
        do_sale(svc, "S-2", a["location"], sale_items((a, 1, 2, 100)), 200)


# --------------------------------------------------------------- idempotency


def test_sale_and_refund_requests_are_idempotent_and_conflict_on_change(svc):
    a = make_delivery(svc, "A-", 1, 4)
    items = [
        {"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2,
         "unit_price_cents": 100},
        {"delivery_id": a["delivery"]["id"], "serial_start": 3, "serial_end": 4,
         "unit_price_cents": 100},
    ]
    first, created = do_sale(svc, "S-1", a["location"], items, 250)
    assert created
    # Reordered equivalent content returns the original credential.
    replay, created = do_sale(
        svc,
        "S-1",
        a["location"],
        [
            {"delivery_id": a["delivery"]["id"], "serial_start": 3, "serial_end": 4,
             "unit_price_cents": 100},
            {"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2,
             "unit_price_cents": 100},
        ],
        250,
    )
    assert not created and replay == first
    assert len(svc.sales.list_sales()) == 1
    # Even an equivalent merge of adjacent same-price segments is the same request.
    _, created = do_sale(
        svc, "S-1", a["location"],
        [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 4,
          "unit_price_cents": 100}],
        250,
    )
    assert not created
    with pytest.raises(IdempotencyConflict):
        do_sale(svc, "S-1", a["location"], items, 251)
    with pytest.raises(IdempotencyConflict):
        do_sale(svc, "S-1", a["location"], sale_items((a, 1, 4, 200)), 250)

    choose_quarantine(svc, a)
    refund_items = [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2}]
    refund, created = do_refund(svc, "S-1", "R-1", a["location"], refund_items)
    assert created
    again, created = do_refund(
        svc, "S-1", "R-1", a["location"],
        [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 1},
         {"delivery_id": a["delivery"]["id"], "serial_start": 2, "serial_end": 2}],
    )
    assert not created and again == refund
    with pytest.raises(IdempotencyConflict):
        do_refund(
            svc, "S-1", "R-1", a["location"],
            [{"delivery_id": a["delivery"]["id"], "serial_start": 3, "serial_end": 3}],
        )
    # A refund number that belongs to another sale is a conflict, not a probe.
    b = make_delivery(svc, "B-", 1, 1)
    do_sale(svc, "S-2", b["location"], sale_items((b, 1, 1, 100)), 100)
    choose_quarantine(svc, b)
    with pytest.raises(IdempotencyConflict):
        do_refund(svc, "S-2", "R-1", b["location"], plain_ranges((b, 1, 1)))
    # Query by sale + refund number.
    assert svc.sales.get_refund("S-1", "R-1") == refund
    with pytest.raises(NotFound):
        svc.sales.get_refund("S-2", "R-1")


# -------------------------------------------------------------------- scale


def test_continuous_same_price_ranges_cost_constant_work_and_storage(svc):
    """A 60k-bottle same-price range is one tier: no per-bottle work or rows."""

    a = make_delivery(svc, "A-", 1, 60_000)
    started = time.monotonic()
    sale, _ = do_sale(
        svc, "S-big", a["location"], sale_items((a, 1, 60_000, 100)), 100 * 60_000
    )
    choose_quarantine(svc, a)
    refund, _ = do_refund(
        svc, "S-big", "R-big", a["location"], plain_ranges((a, 1, 60_000))
    )
    elapsed = time.monotonic() - started
    assert sale["allocations"] == [
        {**sale["allocations"][0], "per_bottle_cents": 100, "amount_cents": 6_000_000}
    ]
    assert refund["amount_cents"] == 6_000_000
    assert len(refund["items"]) == 1

    with svc.db.read() as conn:
        counts = {
            "sale_items": conn.execute("SELECT COUNT(*) AS n FROM sale_items").fetchone()["n"],
            "sale_allocations": conn.execute(
                "SELECT COUNT(*) AS n FROM sale_allocations"
            ).fetchone()["n"],
            "sale_refund_items": conn.execute(
                "SELECT COUNT(*) AS n FROM sale_refund_items"
            ).fetchone()["n"],
            "bottle_holdings": conn.execute(
                "SELECT COUNT(*) AS n FROM bottle_holdings"
            ).fetchone()["n"],
        }
    # 59,999 bottles were sold; one row per tier/segment, plus the returned
    # quarantine holding.  Nothing grows with the bottle count.
    assert counts == {
        "sale_items": 1,
        "sale_allocations": 1,
        "sale_refund_items": 1,
        "bottle_holdings": 1,  # only the returned quarantine range
    }
    assert len(svc.sales.get_sale("S-big")["refunded_items"]) == 1
    refunded = svc.custody.location_inventory(a["location"]["id"])
    assert refunded["totals"]["quarantined"] == 60_000
    assert elapsed < 2.0


def test_replaying_a_sale_after_refunds_returns_the_original_credential(svc):
    a = make_delivery(svc, "A-", 1, 3)
    sale, _ = do_sale(svc, "S-1", a["location"], sale_items((a, 1, 3, 100)), 250)
    choose_quarantine(svc, a)
    returns = svc.custody.create_location(name="returns", actor="clerk")
    do_refund(svc, "S-1", "R-1", returns, plain_ranges((a, 1, 2)))
    replay, created = do_sale(svc, "S-1", a["location"], sale_items((a, 1, 3, 100)), 250)
    assert not created and replay == sale
    # The live sale view additionally shows the redemption overlay.
    view = svc.sales.get_sale("S-1")
    assert view["allocations"] == sale["allocations"]
    assert view["refunded_items"] == [
        {
            "delivery_id": a["delivery"]["id"],
            "segment_id": a["segment"]["id"],
            "serial_start": 1,
            "serial_end": 2,
            "bottle_start": "A-0001",
            "bottle_end": "A-0002",
            "bottle_count": 2,
            # 250 cents over 3 bottles: 83/83/84, the spare cent to serial 3.
            "amount_cents": 167,
        }
    ]
    assert view["total_refunded_cents"] == 167


def test_refund_partial_overlap_with_redeemed_range_is_rejected(svc):
    a = make_delivery(svc, "A-", 1, 4)
    do_sale(svc, "S-1", a["location"], sale_items((a, 1, 4, 100)), 400)
    choose_quarantine(svc, a)
    returns = svc.custody.create_location(name="returns", actor="clerk")
    do_refund(svc, "S-1", "R-1", returns, plain_ranges((a, 2, 3)))
    with pytest.raises(Conflict):
        # Partly overlaps 2..3; any overlap with redeemed bottles fails whole.
        do_refund(svc, "S-1", "R-2", returns, plain_ranges((a, 1, 2)))
    # A fully disjoint range still works.
    refund, _ = do_refund(svc, "S-1", "R-3", returns, plain_ranges((a, 1, 1), (a, 4, 4)))
    assert refund["amount_cents"] == 200
    assert [(i["serial_start"], i["serial_end"]) for i in refund["items"]] == [(1, 1), (4, 4)]

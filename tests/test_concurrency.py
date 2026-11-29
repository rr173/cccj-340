import os
import sys
import threading
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db import Database  # noqa: E402
from app.service import Conflict, Service  # noqa: E402

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def at(minutes: float) -> datetime:
    return BASE + timedelta(minutes=minutes)


def build(tmp_path):
    db = Database(str(tmp_path / "conc.db"))
    db.initialize()
    svc = Service(db)
    profile = svc.create_qc_profile(
        name="p",
        threshold_c=85,
        required_seconds=600,
        max_gap_seconds=60,
        actor="qa",
    )
    device = svc.create_device(name="probe", actor="qa")
    run = svc.create_tank_run(
        material_lot="L",
        device_id=device["id"],
        qc_profile_id=profile["id"],
        actor="qa",
    )
    svc.record_event(run_id=run["id"], event_type="open", occurred_at=at(0), actor="op")
    for minute in range(0, 16):
        svc.record_temperature(
            device_id=device["id"], observed_at=at(minute), celsius=87, actor="p"
        )
    segment = svc.create_segment(
        run_id=run["id"],
        started_at=at(12),
        ended_at=at(13),
        bottle_prefix="B",
        bottle_start=1,
        bottle_end=2,
        bottle_pad_width=5,
        actor="op",
    )
    return svc, segment


def run_concurrently(fn, count):
    results = [None] * count
    barrier = threading.Barrier(count)

    def worker(index):
        barrier.wait()
        try:
            results[index] = ("ok", fn(index))
        except Exception as exc:  # noqa: BLE001
            results[index] = ("error", exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def test_concurrent_claims_produce_one_delivery(tmp_path):
    svc, segment = build(tmp_path)
    cert, _ = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
    )

    def claim(index):
        return svc.claim_segment(
            segment_id=segment["id"],
            claimed_by=f"worker-{index}",
            idempotency_key=f"key-{index}",
            request_fingerprint=f"fp-{index}",
            observed_certificate_id=cert["id"],
        )

    results = run_concurrently(lambda index: claim(index), 8)
    successes = [r for r in results if r[0] == "ok"]
    conflicts = [r for r in results if r[0] == "error" and isinstance(r[1], Conflict)]
    assert len(successes) == 1
    assert len(conflicts) == 7
    with svc.db.read() as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM deliveries").fetchone()["n"]
    assert count == 1


def test_concurrent_retries_same_key_are_idempotent(tmp_path):
    svc, segment = build(tmp_path)
    cert, _ = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
    )

    def claim():
        return svc.claim_segment(
            segment_id=segment["id"],
            claimed_by="worker",
            idempotency_key="same-key",
            request_fingerprint="same-fp",
            observed_certificate_id=cert["id"],
        )

    results = run_concurrently(lambda index: claim(), 8)
    assert all(r[0] == "ok" for r in results)
    created = [r[1][1] for r in results if r[1][1]]
    assert sum(created) == 1
    delivery_ids = {r[1][0]["id"] for r in results}
    assert len(delivery_ids) == 1


def test_concurrent_certificate_issuance_yields_one(tmp_path):
    svc, segment = build(tmp_path)

    def issue(index):
        return svc.issue_certificate(
            segment_id=segment["id"],
            issued_by="lead",
            note=None,
            idempotency_key=f"issue-{index}",
        )

    results = run_concurrently(lambda index: issue(index), 6)
    successes = [r for r in results if r[0] == "ok"]
    conflicts = [r for r in results if r[0] == "error" and isinstance(r[1], Conflict)]
    assert len(successes) == 1
    assert len(conflicts) == 5
    assert svc.list_certificates(segment_id=segment["id"])[0]["status"] == "active"


def test_concurrent_correction_and_claim_never_both_succeed(tmp_path):
    """A correction that invalidates must not race past a claim.

    Either the claim wins and the correction quarantines it, or the
    correction wins and the claim is refused.  A successful claim may never
    sit alongside a certificate that was already revoked.
    """

    svc, segment = build(tmp_path)
    cert, _ = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
    )
    with svc.db.read() as conn:
        record_id = conn.execute(
            "SELECT id FROM temperature_records WHERE observed_at = ?",
            (at(6).isoformat(timespec="microseconds"),),
        ).fetchone()["id"]

    def claim():
        return svc.claim_segment(
            segment_id=segment["id"],
            claimed_by="worker",
            idempotency_key="c1",
            request_fingerprint="fp",
            observed_certificate_id=cert["id"],
        )

    def correct():
        return svc.correct_temperature(
            record_id=record_id, celsius=80, reason="drift", actor="qa"
        )

    run_concurrently(lambda index: (claim, correct)[index % 2](), 6)
    status = svc.get_certificate(cert["id"])["status"]
    delivery = svc.get_certificate(cert["id"])["delivery"]
    if delivery is not None:
        # Claimed first: correction must have converted it to quarantine.
        assert status == "quarantined"
    else:
        assert status == "revoked"
    # A delivered-but-unnoticed certificate would be the failure mode.
    assert not (status == "delivered")


# ---------------------------------------------------------------------------
# Cross-location transfer concurrency
# ---------------------------------------------------------------------------


def _custody_setup(tmp_path):
    svc, segment = build(tmp_path)
    cert, _ = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
    )
    delivery, _ = svc.claim_segment(
        segment_id=segment["id"],
        claimed_by="worker",
        idempotency_key="claim",
        request_fingerprint="fp",
        observed_certificate_id=cert["id"],
    )
    origin = svc.custody.create_location(name="wh", actor="clerk")
    destination = svc.custody.create_location(name="line", actor="clerk")
    svc.custody.intake_delivery(
        delivery_id=delivery["id"],
        location_id=origin["id"],
        actor="clerk",
        idempotency_key="intake",
        request_fingerprint="fp-intake",
    )
    return svc, delivery, origin, destination


def _create_transfer(svc, origin, destination, index):
    return svc.custody.create_transfer(
        origin_location_id=origin["id"],
        destination_location_id=destination["id"],
        items=[{"delivery_id": _DELIVERY_ID[0], "serial_start": 1, "serial_end": 2}],
        note=None,
        actor="clerk",
        idempotency_key=f"create-{index}",
        request_fingerprint=f"fp-create-{index}",
    )


_DELIVERY_ID = [None]


def test_concurrent_transfer_creation_never_double_books(tmp_path):
    svc, delivery, origin, destination = _custody_setup(tmp_path)
    _DELIVERY_ID[0] = delivery["id"]

    results = run_concurrently(lambda index: _create_transfer(svc, origin, destination, index), 8)
    successes = [r for r in results if r[0] == "ok"]
    conflicts = [r for r in results if r[0] == "error" and isinstance(r[1], Conflict)]
    assert len(successes) == 1
    assert len(conflicts) == 7
    # Exactly the two reserved bottles, no duplicated rows.
    with svc.db.read() as conn:
        rows = conn.execute(
            "SELECT serial_start, serial_end, status FROM bottle_holdings"
        ).fetchall()
    assert sorted((r["serial_start"], r["serial_end"], r["status"]) for r in rows) == [
        (1, 2, "reserved"),
    ]


def test_concurrent_same_key_transfer_retries_are_idempotent(tmp_path):
    svc, delivery, origin, destination = _custody_setup(tmp_path)

    def create():
        return svc.custody.create_transfer(
            origin_location_id=origin["id"],
            destination_location_id=destination["id"],
            items=[{"delivery_id": delivery["id"], "serial_start": 1, "serial_end": 2}],
            note=None,
            actor="clerk",
            idempotency_key="same",
            request_fingerprint="fp-same",
        )

    results = run_concurrently(lambda index: create(), 8)
    assert all(r[0] == "ok" for r in results)
    assert sum(1 for r in results if r[1][1]) == 1
    assert len({r[1][0]["id"] for r in results}) == 1
    with svc.db.read() as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM transfer_orders").fetchone()["n"]
    assert count == 1


def test_concurrent_receipts_split_or_refuse_without_partial_state(tmp_path):
    svc, delivery, origin, destination = _custody_setup(tmp_path)
    order, _ = svc.custody.create_transfer(
        origin_location_id=origin["id"],
        destination_location_id=destination["id"],
        items=[{"delivery_id": delivery["id"], "serial_start": 1, "serial_end": 2}],
        note=None,
        actor="clerk",
        idempotency_key="create",
        request_fingerprint="fp-create",
    )
    svc.custody.dispatch_transfer(
        transfer_id=order["id"],
        manifest=[{"delivery_id": delivery["id"], "serial_start": 1, "serial_end": 2}],
        actor="clerk",
        note=None,
        idempotency_key="dispatch",
        request_fingerprint="fp-dispatch",
    )

    def receive(index):
        return svc.custody.record_receipts(
            transfer_id=order["id"],
            receive=[{"delivery_id": delivery["id"], "serial_start": 1, "serial_end": 1}],
            reject=[],
            actor="receiver",
            note=None,
            idempotency_key=f"rx-{index}",
            request_fingerprint=f"fp-rx-{index}",
        )

    results = run_concurrently(lambda index: receive(index), 6)
    successes = [r for r in results if r[0] == "ok"]
    conflicts = [r for r in results if r[0] == "error" and isinstance(r[1], Conflict)]
    assert len(successes) == 1
    assert len(conflicts) == 5
    with svc.db.read() as conn:
        rows = conn.execute(
            "SELECT serial_start, serial_end, status FROM bottle_holdings ORDER BY serial_start"
        ).fetchall()
    # Serial 1 received once, serial 2 still in transit: no duplicate receipt.
    assert [(r["serial_start"], r["serial_end"], r["status"]) for r in rows] == [
        (1, 1, "available"),
        (2, 2, "in_transit"),
    ]


def test_concurrent_dispatch_and_quarantine_never_dispatch_quarantined(tmp_path):
    """A quarantine landing in the same window as a dispatch must win or lose
    atomically: either the dispatch misses the affected bottles, or the
    dispatch happens first and the quarantine is still flagged on them."""

    svc, delivery, origin, destination = _custody_setup(tmp_path)
    with svc.db.read() as conn:
        record_id = conn.execute(
            "SELECT id FROM temperature_records WHERE observed_at = ?",
            (at(6).isoformat(timespec="microseconds"),),
        ).fetchone()["id"]
    order, _ = svc.custody.create_transfer(
        origin_location_id=origin["id"],
        destination_location_id=destination["id"],
        items=[{"delivery_id": delivery["id"], "serial_start": 1, "serial_end": 1}],
        note=None,
        actor="clerk",
        idempotency_key="create",
        request_fingerprint="fp-create",
    )

    def dispatch():
        return svc.custody.dispatch_transfer(
            transfer_id=order["id"],
            manifest=[{"delivery_id": delivery["id"], "serial_start": 1, "serial_end": 1}],
            actor="clerk",
            note=None,
            idempotency_key="dispatch",
            request_fingerprint="fp-dispatch",
        )

    def quarantine():
        return svc.correct_temperature(
            record_id=record_id, celsius=80, reason="drift", actor="qa"
        )

    run_concurrently(lambda index: (dispatch, quarantine)[index % 2](), 6)

    with svc.db.read() as conn:
        holding = conn.execute(
            "SELECT * FROM bottle_holdings WHERE serial_start = 1 AND serial_end = 1"
        ).fetchone()
    # Whatever the interleaving, the quarantine is recorded on the bottle and
    # the bottle is not available for another transfer.
    assert holding["quarantined"] == 1
    if holding["status"] == "available":
        assert svc.custody.get_transfer(order["id"])["status"] == "reserved"
    else:
        assert holding["status"] == "in_transit"
        assert svc.custody.get_transfer(order["id"])["status"] == "dispatched"
    with svc.db.read() as conn:
        notices = conn.execute("SELECT COUNT(*) AS n FROM quarantine_notices").fetchone()["n"]
    assert notices == 1


# ---------------------------------------------------------------------------
# Store sales and refund concurrency
# ---------------------------------------------------------------------------


def test_concurrent_sales_never_double_sell_bottles(tmp_path):
    svc, delivery, shop, _ = _custody_setup(tmp_path)
    warehouse = svc.custody.create_location(name="line", actor="clerk")
    other = svc.custody.create_location(name="other", actor="clerk")

    def sell(index):
        return svc.sales.register_sale(
            sale_no=f"sale-{index}",
            location_id=shop["id"],
            items=[
                {
                    "delivery_id": delivery["id"],
                    "serial_start": 1,
                    "serial_end": 2,
                    "unit_price_cents": 100,
                }
            ],
            actual_amount_cents=200,
            actor="clerk",
        )

    results = run_concurrently(sell, 8)
    successes = [r for r in results if r[0] == "ok"]
    conflicts = [r for r in results if r[0] == "error" and isinstance(r[1], Conflict)]
    assert len(successes) == 1
    assert len(conflicts) == 7
    with svc.db.read() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM sales").fetchone()["n"] == 1
        assert conn.execute(
            "SELECT COUNT(*) AS n FROM bottle_holdings"
        ).fetchone()["n"] == 0


def test_concurrent_same_sale_number_retries_return_one_credential(tmp_path):
    svc, delivery, shop, _ = _custody_setup(tmp_path)

    def sell():
        return svc.sales.register_sale(
            sale_no="same-sale",
            location_id=shop["id"],
            items=[
                {
                    "delivery_id": delivery["id"],
                    "serial_start": 1,
                    "serial_end": 1,
                    "unit_price_cents": 100,
                }
            ],
            actual_amount_cents=100,
            actor="clerk",
        )

    results = run_concurrently(lambda index: sell(), 8)
    assert all(r[0] == "ok" for r in results)
    assert sum(1 for r in results if r[1][1]) == 1
    assert len({r[1][0]["sale_no"] for r in results}) == 1
    with svc.db.read() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM sales").fetchone()["n"] == 1


def test_concurrent_refunds_redeem_each_bottle_once(tmp_path):
    svc, delivery, shop, _ = _custody_setup(tmp_path)
    svc.sales.register_sale(
        sale_no="sale-1",
        location_id=shop["id"],
        items=[
            {
                "delivery_id": delivery["id"],
                "serial_start": 1,
                "serial_end": 2,
                "unit_price_cents": 100,
            }
        ],
        actual_amount_cents=200,
        actor="clerk",
    )
    with svc.db.read() as conn:
        record_id = conn.execute(
            "SELECT id FROM temperature_records WHERE observed_at = ?",
            (at(6).isoformat(timespec="microseconds"),),
        ).fetchone()["id"]
    svc.correct_temperature(record_id=record_id, celsius=80, reason="recall", actor="qa")
    returns = svc.custody.create_location(name="returns", actor="clerk")

    def refund(index):
        return svc.sales.refund_sale(
            sale_no="sale-1",
            refund_no=f"refund-{index}",
            location_id=returns["id"],
            items=[
                {
                    "delivery_id": delivery["id"],
                    "serial_start": 1,
                    "serial_end": 2,
                }
            ],
            actor="clerk",
        )

    results = run_concurrently(refund, 8)
    successes = [r for r in results if r[0] == "ok"]
    conflicts = [r for r in results if r[0] == "error" and isinstance(r[1], Conflict)]
    assert len(successes) == 1
    assert len(conflicts) == 7
    assert svc.sales.get_sale("sale-1")["total_refunded_cents"] == 200
    inventory = svc.custody.location_inventory(returns["id"])
    assert inventory["totals"]["quarantined"] == 2

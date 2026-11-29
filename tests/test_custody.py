"""Cross-location custody, transfer hand-off and quarantine interaction."""

import os
import sys
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db import Database  # noqa: E402
from app.errors import Conflict, IdempotencyConflict, NotFound  # noqa: E402
from app.service import Service  # noqa: E402

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def at(minutes: float) -> datetime:
    return BASE + timedelta(minutes=minutes)


@pytest.fixture()
def svc(tmp_path):
    db = Database(str(tmp_path / "custody.db"))
    db.initialize()
    return Service(db)


def _segment(svc, prefix, start=1, end=3, run_minutes=12):
    """Build a qualified tank run and a claimed delivery for a bottle range."""

    profile = svc.create_qc_profile(
        name="p", threshold_c=85, required_seconds=600, max_gap_seconds=60, actor="qa"
    )
    device = svc.create_device(name="probe", actor="qa")
    run = svc.create_tank_run(
        material_lot="L", device_id=device["id"], qc_profile_id=profile["id"], actor="qa"
    )
    svc.record_event(run_id=run["id"], event_type="open", occurred_at=at(0), actor="op")
    records = {}
    for minute in range(0, 16):
        records[minute] = svc.record_temperature(
            device_id=device["id"], observed_at=at(minute), celsius=87, actor="probe"
        )["id"]
    segment = svc.create_segment(
        run_id=run["id"],
        started_at=at(run_minutes),
        ended_at=at(run_minutes + 1),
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
    return {"run": run, "records": records, "segment": segment, "delivery": delivery}


def _location(svc, name):
    return svc.custody.create_location(name=name, actor="clerk")


def _intake(svc, delivery, location, key=None):
    return svc.custody.intake_delivery(
        delivery_id=delivery["id"],
        location_id=location["id"],
        actor="clerk",
        idempotency_key=key or "intake-" + delivery["id"],
        request_fingerprint="fp-" + delivery["id"],
    )


def _transfer(svc, origin, destination, items, key="t1", note=None, fingerprint=None):
    return svc.custody.create_transfer(
        origin_location_id=origin["id"],
        destination_location_id=destination["id"],
        items=items,
        note=note,
        actor="clerk",
        idempotency_key=key,
        request_fingerprint=fingerprint or "fp-" + key,
    )


def _manifest(delivery, start, end):
    return [
        {
            "delivery_id": delivery["id"],
            "serial_start": start,
            "serial_end": end,
        }
    ]


# --------------------------------------------------------------- intake


def test_intake_registers_first_location_once(svc):
    item = _segment(svc, "A-", 1, 3)
    wh = _location(svc, "cold-1")
    intake, created = _intake(svc, item["delivery"], wh)
    assert created
    assert intake["location_id"] == wh["id"]
    assert intake["bottle_start"] == "A-0001"
    assert intake["bottle_end"] == "A-0003"
    assert intake["quarantined"] is False

    again, created = _intake(svc, item["delivery"], wh)
    assert not created
    assert again["id"] == intake["id"]

    other = _location(svc, "cold-2")
    with pytest.raises(Conflict):
        svc.custody.intake_delivery(
            delivery_id=item["delivery"]["id"],
            location_id=other["id"],
            actor="clerk",
            idempotency_key="second-intake",
            request_fingerprint="fp-second",
        )


def test_intake_same_key_different_content_conflicts(svc):
    item = _segment(svc, "A-", 1, 3)
    wh = _location(svc, "wh")
    other = _location(svc, "other")
    _intake(svc, item["delivery"], wh, key="k")
    with pytest.raises(IdempotencyConflict):
        svc.custody.intake_delivery(
            delivery_id=item["delivery"]["id"],
            location_id=other["id"],
            actor="clerk",
            idempotency_key="k",
            request_fingerprint="different",
        )


def test_historical_quarantined_delivery_can_be_intaken_as_quarantined(svc):
    item = _segment(svc, "A-", 1, 3)
    svc.correct_temperature(
        record_id=item["records"][6], celsius=70, reason="drift", actor="qa"
    )
    assert svc.get_delivery(item["delivery"]["id"])["status"] == "quarantined"
    wh = _location(svc, "wh")
    intake, _ = _intake(svc, item["delivery"], wh)
    assert intake["quarantined"] is True
    assert all(h["quarantined"] for h in intake["holdings"])


# ------------------------------------------------------- reservation rules


def test_mixed_delivery_transfer_reserves_and_dispatches(svc):
    a = _segment(svc, "A-", 1, 5)
    b = _segment(svc, "B-", 1, 4)
    wh = _location(svc, "wh")
    line = _location(svc, "line")
    _intake(svc, a["delivery"], wh)
    _intake(svc, b["delivery"], wh)

    order, created = _transfer(
        svc,
        wh,
        line,
        [
            {"delivery_id": a["delivery"]["id"], "serial_start": 2, "serial_end": 4},
            {"delivery_id": a["delivery"]["id"], "serial_start": 5, "serial_end": 5},
            {"delivery_id": b["delivery"]["id"], "serial_start": 1, "serial_end": 3},
        ],
    )
    assert created and order["status"] == "reserved"
    pending = {(h["delivery_id"], h["serial_start"], h["serial_end"]) for h in order["pending_manifest"]}
    assert pending == {
        (a["delivery"]["id"], 2, 4),
        (a["delivery"]["id"], 5, 5),
        (b["delivery"]["id"], 1, 3),
    }
    # Reserved bottles leave the available pool immediately.
    inventory = svc.custody.location_inventory(wh["id"])
    assert inventory["totals"]["available"] == 2
    assert inventory["totals"]["reserved"] == 7

    manifest = [
        {"delivery_id": a["delivery"]["id"], "serial_start": 2, "serial_end": 3},
        {"delivery_id": a["delivery"]["id"], "serial_start": 4, "serial_end": 5},
        {"delivery_id": b["delivery"]["id"], "serial_start": 1, "serial_end": 3},
    ]
    dispatched, _ = svc.custody.dispatch_transfer(
        transfer_id=order["id"],
        manifest=manifest,
        actor="clerk",
        note=None,
        idempotency_key="dispatch-1",
        request_fingerprint="fp-dispatch-1",
    )
    assert dispatched["transfer"]["status"] == "dispatched"
    # One dispatch record per reserved row: A-2..4, A-5..5 and B-1..3.
    assert len(dispatched["handoffs"]) == 3
    assert svc.custody.location_inventory(line["id"])["totals"]["in_transit"] == 7


def test_overlapping_or_out_of_bounds_ranges_reject_whole_order(svc):
    a = _segment(svc, "A-", 1, 5)
    wh = _location(svc, "wh")
    line = _location(svc, "line")
    _intake(svc, a["delivery"], wh)

    with pytest.raises(Conflict):
        _transfer(
            svc,
            wh,
            line,
            [
                {"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 3},
                {"delivery_id": a["delivery"]["id"], "serial_start": 3, "serial_end": 4},
            ],
            key="overlap",
        )
    with pytest.raises(Conflict):
        _transfer(
            svc,
            wh,
            line,
            [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 6}],
            key="bounds",
        )
    # The rejected requests reserved nothing.
    assert svc.custody.location_inventory(wh["id"])["totals"]["available"] == 5
    assert svc.custody.list_transfers() == []


def test_already_booked_bottles_cannot_be_taken_by_another_order(svc):
    a = _segment(svc, "A-", 1, 5)
    wh = _location(svc, "wh")
    line = _location(svc, "line")
    _intake(svc, a["delivery"], wh)
    _transfer(
        svc,
        wh,
        line,
        [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2}],
        key="first",
    )
    with pytest.raises(Conflict):
        _transfer(
            svc,
            wh,
            line,
            [{"delivery_id": a["delivery"]["id"], "serial_start": 2, "serial_end": 3}],
            key="second",
        )


def test_dispatch_requires_manifest_to_match_live_pending_list(svc):
    a = _segment(svc, "A-", 1, 4)
    wh = _location(svc, "wh")
    line = _location(svc, "line")
    _intake(svc, a["delivery"], wh)
    order, _ = _transfer(
        svc,
        wh,
        line,
        [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 3}],
    )
    with pytest.raises(Conflict):
        svc.custody.dispatch_transfer(
            transfer_id=order["id"],
            manifest=_manifest(a["delivery"], 1, 2),
            actor="clerk",
            note=None,
            idempotency_key="short",
            request_fingerprint="fp-short",
        )
    assert svc.custody.get_transfer(order["id"])["status"] == "reserved"


def test_cancel_releases_only_undispatched_reservations(svc):
    a = _segment(svc, "A-", 1, 4)
    wh = _location(svc, "wh")
    line = _location(svc, "line")
    _intake(svc, a["delivery"], wh)
    order, _ = _transfer(
        svc,
        wh,
        line,
        [{"delivery_id": a["delivery"]["id"], "serial_start": 2, "serial_end": 3}],
    )
    result, created = svc.custody.cancel_transfer(
        transfer_id=order["id"],
        actor="clerk",
        reason="wrong line",
        idempotency_key="cancel",
        request_fingerprint="fp-cancel",
    )
    assert created and result["transfer"]["status"] == "cancelled"
    assert svc.custody.location_inventory(wh["id"])["totals"]["available"] == 4
    assert svc.custody.location_inventory(wh["id"])["totals"]["reserved"] == 0
    # Released bottles are reservable again.
    again, _ = _transfer(
        svc,
        wh,
        line,
        [{"delivery_id": a["delivery"]["id"], "serial_start": 2, "serial_end": 3}],
        key="again",
    )
    assert again["status"] == "reserved"


# ---------------------------------------------------- receive / reject / return


def _dispatched_order(svc):
    a = _segment(svc, "A-", 1, 5)
    wh = _location(svc, "wh")
    line = _location(svc, "line")
    _intake(svc, a["delivery"], wh)
    order, _ = _transfer(
        svc,
        wh,
        line,
        [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 5}],
    )
    svc.custody.dispatch_transfer(
        transfer_id=order["id"],
        manifest=_manifest(a["delivery"], 1, 5),
        actor="clerk",
        note=None,
        idempotency_key="disp",
        request_fingerprint="fp-disp",
    )
    return a, wh, line, order


def test_partial_receipts_and_rejects_then_return(svc):
    a, wh, line, order = _dispatched_order(svc)
    receive, _ = svc.custody.record_receipts(
        transfer_id=order["id"],
        receive=_manifest(a["delivery"], 1, 2),
        reject=[],
        actor="receiver",
        note=None,
        idempotency_key="rx1",
        request_fingerprint="fp-rx1",
    )
    assert receive["transfer"]["status"] == "dispatched"
    assert receive["handoffs"][0]["action"] == "receive"
    assert receive["handoffs"][0]["location_id"] == line["id"]

    response, _ = svc.custody.record_receipts(
        transfer_id=order["id"],
        receive=[],
        reject=_manifest(a["delivery"], 3, 4),
        actor="receiver",
        note="damaged label",
        idempotency_key="rx2",
        request_fingerprint="fp-rx2",
    )
    assert response["handoffs"][0]["action"] == "reject"
    # Unhandled bottle 5 is still in transit.
    assert svc.custody.get_transfer(order["id"])["in_transit"] == [
        {**svc.custody.get_transfer(order["id"])["in_transit"][0]}
    ]
    assert [
        h["serial_start"] for h in svc.custody.get_transfer(order["id"])["in_transit"]
    ] == [5]
    pending_return = svc.custody.get_transfer(order["id"])["pending_return"]
    assert [(h["serial_start"], h["serial_end"]) for h in pending_return] == [(3, 4)]

    # Only the origin can turn rejected bottles back into origin stock.
    returned, _ = svc.custody.record_returns(
        transfer_id=order["id"],
        items=_manifest(a["delivery"], 3, 4),
        actor="clerk",
        note=None,
        idempotency_key="ret",
        request_fingerprint="fp-ret",
    )
    assert returned["handoffs"][0]["action"] == "return"
    assert returned["handoffs"][0]["location_id"] == wh["id"]
    assert svc.custody.location_inventory(wh["id"])["totals"]["available"] == 2

    final, _ = svc.custody.record_receipts(
        transfer_id=order["id"],
        receive=_manifest(a["delivery"], 5, 5),
        reject=[],
        actor="receiver",
        note=None,
        idempotency_key="rx3",
        request_fingerprint="fp-rx3",
    )
    assert final["transfer"]["status"] == "closed"


def test_receive_and_reject_overlap_rejected(svc):
    a, wh, line, order = _dispatched_order(svc)
    with pytest.raises(Conflict):
        svc.custody.record_receipts(
            transfer_id=order["id"],
            receive=_manifest(a["delivery"], 1, 2),
            reject=_manifest(a["delivery"], 2, 3),
            actor="receiver",
            note=None,
            idempotency_key="bad",
            request_fingerprint="fp-bad",
        )
    assert svc.custody.get_transfer(order["id"])["in_transit"][0]["serial_start"] == 1


def test_received_bottles_can_be_transferred_again(svc):
    a, wh, line, order = _dispatched_order(svc)
    svc.custody.record_receipts(
        transfer_id=order["id"],
        receive=_manifest(a["delivery"], 1, 5),
        reject=[],
        actor="receiver",
        note=None,
        idempotency_key="rx",
        request_fingerprint="fp-rx",
    )
    next_loc = _location(svc, "next")
    again, created = _transfer(
        svc,
        line,
        next_loc,
        [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2}],
        key="next-hop",
    )
    assert created and again["status"] == "reserved"
    assert svc.custody.location_inventory(line["id"])["totals"]["available"] == 3
    assert svc.custody.location_inventory(line["id"])["totals"]["reserved"] == 2


def test_steps_outside_current_state_are_rejected(svc):
    a, wh, line, order = _dispatched_order(svc)
    svc.custody.record_receipts(
        transfer_id=order["id"],
        receive=_manifest(a["delivery"], 1, 2),
        reject=[],
        actor="receiver",
        note=None,
        idempotency_key="rx",
        request_fingerprint="fp-rx",
    )
    # Bottle 1 was already received: cannot receive it again.
    with pytest.raises(Conflict):
        svc.custody.record_receipts(
            transfer_id=order["id"],
            receive=_manifest(a["delivery"], 1, 1),
            reject=[],
            actor="receiver",
            note=None,
            idempotency_key="dup",
            request_fingerprint="fp-dup",
        )
    # Not yet rejected bottles cannot be returned.
    with pytest.raises(Conflict):
        svc.custody.record_returns(
            transfer_id=order["id"],
            items=_manifest(a["delivery"], 3, 3),
            actor="clerk",
            note=None,
            idempotency_key="early-return",
            request_fingerprint="fp-early",
        )


# ------------------------------------------------------------- idempotency


def test_successful_writes_are_idempotent_and_conflict_on_new_content(svc):
    a = _segment(svc, "A-", 1, 3)
    wh = _location(svc, "wh")
    line = _location(svc, "line")
    _intake(svc, a["delivery"], wh, key="intake-key")
    order, created = _transfer(
        svc,
        wh,
        line,
        [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2}],
        key="create-key",
    )
    retried, created_again = _transfer(
        svc,
        wh,
        line,
        [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2}],
        key="create-key",
    )
    assert not created_again and retried["id"] == order["id"]
    # Reusing the key with different content is a conflict, not a new order.
    with pytest.raises(IdempotencyConflict):
        _transfer(
            svc,
            wh,
            line,
            [{"delivery_id": a["delivery"]["id"], "serial_start": 2, "serial_end": 2}],
            key="create-key",
            fingerprint="fp-create-key-different",
        )

    dispatched, _ = svc.custody.dispatch_transfer(
        transfer_id=order["id"],
        manifest=_manifest(a["delivery"], 1, 2),
        actor="clerk",
        note=None,
        idempotency_key="dispatch-key",
        request_fingerprint="fp-dispatch-key",
    )
    retry, created_again = svc.custody.dispatch_transfer(
        transfer_id=order["id"],
        manifest=_manifest(a["delivery"], 1, 2),
        actor="clerk",
        note=None,
        idempotency_key="dispatch-key",
        request_fingerprint="fp-dispatch-key",
    )
    assert not created_again and retry["transfer"]["status"] == "dispatched"
    assert len(retry["handoffs"]) == len(dispatched["handoffs"])


# ---------------------------------------------------------------- quarantine


def test_quarantine_removes_only_affected_reservations_from_an_order(svc):
    a = _segment(svc, "A-", 1, 5)
    b = _segment(svc, "B-", 1, 3)
    wh = _location(svc, "wh")
    line = _location(svc, "line")
    _intake(svc, a["delivery"], wh)
    _intake(svc, b["delivery"], wh)
    order, _ = _transfer(
        svc,
        wh,
        line,
        [
            {"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2},
            {"delivery_id": b["delivery"]["id"], "serial_start": 1, "serial_end": 2},
        ],
    )
    assert order["status"] == "reserved"

    svc.correct_temperature(
        record_id=a["records"][6], celsius=70, reason="drift", actor="qa"
    )
    after = svc.custody.get_transfer(order["id"])
    # Bottles of the quarantined delivery left the order; the other delivery
    # can still be dispatched.
    assert after["status"] == "reserved"
    assert all(h["delivery_id"] == b["delivery"]["id"] for h in after["pending_manifest"])

    dispatched, _ = svc.custody.dispatch_transfer(
        transfer_id=order["id"],
        manifest=_manifest(b["delivery"], 1, 2),
        actor="clerk",
        note=None,
        idempotency_key="disp",
        request_fingerprint="fp-disp",
    )
    assert dispatched["transfer"]["status"] == "dispatched"

    # The quarantined bottles are no longer available and cannot be reserved.
    with pytest.raises(Conflict):
        _transfer(
            svc,
            wh,
            line,
            [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 1}],
            key="blocked",
        )


def test_in_transit_quarantined_bottles_still_follow_handoff_and_stay_isolated(svc):
    a, wh, line, order = _dispatched_order(svc)
    svc.correct_temperature(
        record_id=a["records"][6], celsius=70, reason="drift", actor="qa"
    )
    in_transit = svc.custody.get_transfer(order["id"])["in_transit"]
    assert in_transit[0]["quarantined"] is True

    received, _ = svc.custody.record_receipts(
        transfer_id=order["id"],
        receive=_manifest(a["delivery"], 1, 2),
        reject=_manifest(a["delivery"], 3, 4),
        actor="receiver",
        note=None,
        idempotency_key="rx",
        request_fingerprint="fp-rx",
    )
    assert received["transfer"]["status"] == "dispatched"

    # Received bottles are held at the destination but stay quarantined (not
    # available for a new transfer).  Bottles 1..2 are signed for at the
    # destination, 3..4 are rejected there awaiting return, and 5 is inbound;
    # none of them count as available.
    line_inventory = svc.custody.location_inventory(line["id"])
    assert line_inventory["totals"]["available"] == 0
    assert line_inventory["totals"]["quarantined"] == 5
    with pytest.raises(Conflict):
        _transfer(
            svc,
            line,
            wh,
            [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 1}],
            key="no-move",
        )

    returned, _ = svc.custody.record_returns(
        transfer_id=order["id"],
        items=_manifest(a["delivery"], 3, 4),
        actor="clerk",
        note=None,
        idempotency_key="ret",
        request_fingerprint="fp-ret",
    )
    # Bottle 5 is still inbound, so the order is not closed yet.
    assert returned["transfer"]["status"] == "dispatched"
    # Back at the origin but still quarantined.
    origin_inventory = svc.custody.location_inventory(wh["id"])
    assert origin_inventory["totals"]["available"] == 0
    assert origin_inventory["totals"]["quarantined"] == 2

    final, _ = svc.custody.record_receipts(
        transfer_id=order["id"],
        receive=_manifest(a["delivery"], 5, 5),
        reject=[],
        actor="receiver",
        note=None,
        idempotency_key="rx-final",
        request_fingerprint="fp-rx-final",
    )
    assert final["transfer"]["status"] == "closed"


def test_quarantine_preserves_history_and_bottle_whereabouts(svc):
    a, wh, line, order = _dispatched_order(svc)
    svc.custody.record_receipts(
        transfer_id=order["id"],
        receive=_manifest(a["delivery"], 3, 5),
        reject=[],
        actor="receiver",
        note=None,
        idempotency_key="rx",
        request_fingerprint="fp-rx",
    )
    svc.correct_temperature(
        record_id=a["records"][6], celsius=70, reason="drift", actor="qa"
    )
    custody = svc.custody.delivery_custody(a["delivery"]["id"])
    assert custody["quarantined"] is True
    # Bottles 3..5 are at the destination, 1..2 still in transit.
    locations = {(h["serial_start"], h["location_id"]) for h in custody["holdings"]}
    assert (3, line["id"]) in locations
    assert (1, line["id"]) in locations
    # The pre-quarantine hand-off records are untouched.
    handoffs = svc.custody.list_handoffs(transfer_id=order["id"])
    assert [h["action"] for h in handoffs] == ["dispatch", "receive"]


def test_unknown_delivery_or_never_intaken_delivery(svc):
    with pytest.raises(NotFound):
        svc.custody.get_intake("missing")
    a = _segment(svc, "A-", 1, 2)
    with pytest.raises(NotFound):
        svc.custody.delivery_custody(a["delivery"]["id"])
    with pytest.raises(NotFound):
        svc.custody.location_inventory("missing")


# ------------------------------------------------------------- edge cases


def test_dispatch_refused_when_quarantine_emptied_the_order(svc):
    a = _segment(svc, "A-", 1, 3)
    wh = _location(svc, "wh")
    line = _location(svc, "line")
    _intake(svc, a["delivery"], wh)
    order, _ = _transfer(
        svc,
        wh,
        line,
        [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2}],
    )
    svc.correct_temperature(
        record_id=a["records"][6], celsius=70, reason="drift", actor="qa"
    )
    assert svc.custody.get_transfer(order["id"])["pending_manifest"] == []
    with pytest.raises(Conflict):
        svc.custody.dispatch_transfer(
            transfer_id=order["id"],
            manifest=_manifest(a["delivery"], 1, 2),
            actor="clerk",
            note=None,
            idempotency_key="disp",
            request_fingerprint="fp-disp",
        )


def test_receipts_and_returns_require_a_dispatched_order(svc):
    a = _segment(svc, "A-", 1, 3)
    wh = _location(svc, "wh")
    line = _location(svc, "line")
    _intake(svc, a["delivery"], wh)
    order, _ = _transfer(
        svc,
        wh,
        line,
        [{"delivery_id": a["delivery"]["id"], "serial_start": 1, "serial_end": 2}],
    )
    with pytest.raises(Conflict):
        svc.custody.record_receipts(
            transfer_id=order["id"],
            receive=_manifest(a["delivery"], 1, 2),
            reject=[],
            actor="receiver",
            note=None,
            idempotency_key="rx",
            request_fingerprint="fp-rx",
        )
    with pytest.raises(Conflict):
        svc.custody.record_returns(
            transfer_id=order["id"],
            items=_manifest(a["delivery"], 1, 2),
            actor="clerk",
            note=None,
            idempotency_key="ret",
            request_fingerprint="fp-ret",
        )


def test_cancel_after_dispatch_is_refused(svc):
    a, wh, line, order = _dispatched_order(svc)
    with pytest.raises(Conflict):
        svc.custody.cancel_transfer(
            transfer_id=order["id"],
            actor="clerk",
            reason="too late",
            idempotency_key="cancel",
            request_fingerprint="fp-cancel",
        )
    assert svc.custody.get_transfer(order["id"])["status"] == "dispatched"


def test_range_beyond_sealed_bottles_of_another_delivery_rejected(svc):
    a = _segment(svc, "A-", 1, 3)
    b = _segment(svc, "B-", 1, 2)
    wh = _location(svc, "wh")
    line = _location(svc, "line")
    _intake(svc, a["delivery"], wh)
    _intake(svc, b["delivery"], wh)
    # Requesting a delivery that was never intaken anywhere is not available.
    with pytest.raises(Conflict):
        _transfer(
            svc,
            wh,
            line,
            [{"delivery_id": b["delivery"]["id"], "serial_start": 4, "serial_end": 4}],
            key="bad",
        )

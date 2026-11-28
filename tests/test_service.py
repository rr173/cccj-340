import os
import sys
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db import Database  # noqa: E402
from app.domain import (  # noqa: E402
    EffectiveEvent,
    QcProfile,
    Sample,
    evaluate,
)
from app.service import Service  # noqa: E402

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)
MIN = 60_000_000


def at(minutes: float) -> datetime:
    return BASE + timedelta(minutes=minutes)


def us(minutes: float) -> int:
    return int(minutes * MIN)


PROFILE = QcProfile(
    id="p",
    name="test",
    threshold_c=85.0,
    required_us=10 * MIN,
    max_gap_us=1 * MIN,
)


def open_event(minutes: float = 0.0, event_id: str = "open") -> EffectiveEvent:
    return EffectiveEvent(
        id=event_id,
        root_event_id=event_id,
        event_type="open",
        occurred_us=us(minutes),
        revision=1,
        created_at="2026-01-01T00:00:00.000000+00:00",
    )


def refill(minutes: float, event_id: str | None = None) -> EffectiveEvent:
    event_id = event_id or f"refill-{minutes}"
    return EffectiveEvent(
        id=event_id,
        root_event_id=event_id,
        event_type="refill",
        occurred_us=us(minutes),
        revision=1,
        created_at="2026-01-01T00:00:00.000000+00:00",
    )


def samples(values: dict[float, float]) -> list[Sample]:
    return [
        Sample(observed_us=us(m), celsius=c, revision=1)
        for m, c in sorted(values.items())
    ]


def steady(start: float, end: float, celsius: float = 87.0, step: float = 1.0):
    n = int(round((end - start) / step))
    return samples({start + i * step: celsius for i in range(n + 1)})


# ---------------------------------------------------------------- domain rules


def test_merges_contiguous_qualified_intervals():
    result = evaluate([open_event()], steady(0, 12), PROFILE, us(12))
    assert result.qualified
    # The interval 11..12 ends exactly at the segment start and is complete.
    assert result.best_duration_us == us(12)
    assert result.selected_run.interval_count == 12


def test_requires_two_sided_records_and_never_guesses():
    # Records stop at minute 5; the 5..12 stretch is unsampled and must not count.
    result = evaluate([open_event()], steady(0, 5), PROFILE, us(12))
    assert not result.qualified
    assert result.reason == "qualified_period_too_short"
    assert result.best_duration_us == us(5)


def test_no_records_at_all():
    result = evaluate([open_event()], [], PROFILE, us(12))
    assert not result.qualified
    assert result.reason == "no_temperature_records"


def test_single_record_cannot_bound_an_interval():
    result = evaluate([open_event()], samples({0: 90}), PROFILE, us(12))
    assert not result.qualified
    assert result.reason == "no_sampled_interval_in_window"


def test_gap_over_allowance_is_not_bridged():
    data = steady(0, 5) + steady(8, 12)
    result = evaluate([open_event()], data, PROFILE, us(12))
    assert not result.qualified
    # Two separate runs of 5 and 4 minutes; neither reaches 10 and they are
    # never summed.
    assert result.best_duration_us == us(5)
    assert result.gap_exceeded_intervals >= 1


def test_lower_endpoint_is_conservative_temperature():
    # Endpoint at minute 4 is 80 < 85; both adjacent intervals are excluded
    # even though the other endpoints are hot.
    values = {float(m): 87.0 for m in range(0, 15)}
    values[4.0] = 80.0
    result = evaluate([open_event()], samples(values), PROFILE, us(14))
    assert not result.qualified
    assert result.best_duration_us == us(9)


def test_threshold_is_inclusive():
    result = evaluate([open_event()], steady(0, 12, celsius=85.0), PROFILE, us(12))
    assert result.qualified


def test_sampling_interval_exactly_at_limit_is_usable():
    data = samples({0: 90, 1: 90, 2: 90})
    result = evaluate([open_event()], data, PROFILE, us(2))
    assert result.qualified is False  # only 2 minutes < 10
    assert result.best_duration_us == us(2)


def test_just_over_limit_is_rejected():
    data = samples({0: 90, 1.000002: 90, 2.000004: 90})
    result = evaluate([open_event()], data, PROFILE, us(2))
    assert result.best_duration_us == 0


def test_anchor_is_latest_refill_not_tank_open():
    events = [open_event(0), refill(8)]
    result = evaluate(events, steady(0, 12), PROFILE, us(12))
    assert not result.qualified
    assert result.best_duration_us == us(4)
    assert result.window_start_us == us(8)


def test_lid_open_resets_like_refill():
    events = [open_event(0), refill(8, "r1")]
    lid = EffectiveEvent(
        id="lid",
        root_event_id="lid",
        event_type="lid_open",
        occurred_us=us(9),
        revision=1,
        created_at="2026-01-01T00:00:00.000000+00:00",
    )
    events.append(lid)
    result = evaluate(events, steady(0, 12), PROFILE, us(12))
    assert result.best_duration_us == us(3)


def test_refill_after_segment_start_is_ignored():
    events = [open_event(0), refill(20)]
    result = evaluate(events, steady(0, 12), PROFILE, us(12))
    assert result.qualified
    assert result.anchor.event_type == "open"


def test_interval_after_segment_start_does_not_complete_period():
    # Samples only at minute 5 and 15; the interval is 10 minutes but it is not
    # complete when discharge starts at minute 12, so nothing qualifies.
    result = evaluate([open_event()], samples({5: 90, 15: 90}), PROFILE, us(12))
    assert not result.qualified
    assert result.best_duration_us == 0


def test_second_disjoint_run_can_still_support_segment():
    # Two continuous hot stretches separated by a cold record: 0..5 and 6..15.
    values = {float(m): 87.0 for m in range(0, 16)}
    values[5.0] = 60.0
    result = evaluate([open_event()], samples(values), PROFILE, us(15))
    assert not result.qualified  # longest run is 9 minutes, under 10
    assert len(result.runs) == 2
    assert result.best_duration_us == us(9)

    # With a 5 minute requirement, the later disjoint run independently
    # qualifies; runs are never summed.
    shorter = QcProfile("p", "test", 85.0, 5 * MIN, 1 * MIN)
    result2 = evaluate([open_event()], samples(values), shorter, us(15))
    assert result2.qualified
    assert result2.best_duration_us == us(9)
    assert len(result2.runs) == 2


# ---------------------------------------------------------------- integration


@pytest.fixture()
def svc(tmp_path):
    db = Database(str(tmp_path / "test.db"))
    db.initialize()
    return Service(db)


def setup_run(svc, threshold=85.0, required=600, max_gap=60):
    profile = svc.create_qc_profile(
        name="workshop",
        threshold_c=threshold,
        required_seconds=required,
        max_gap_seconds=max_gap,
        actor="qa",
    )
    device = svc.create_device(name="probe", actor="qa")
    run = svc.create_tank_run(
        material_lot="LOT-1",
        device_id=device["id"],
        qc_profile_id=profile["id"],
        actor="qa",
    )
    svc.record_event(
        run_id=run["id"], event_type="open", occurred_at=at(0), actor="op"
    )
    return run, device


def add_samples(svc, device, minutes, celsius=87.0):
    record_ids = {}
    for minute in minutes:
        record = svc.record_temperature(
            device_id=device["id"],
            observed_at=at(minute),
            celsius=celsius,
            actor="probe",
        )
        record_ids[minute] = record["id"]
    return record_ids


def add_segment(svc, run, start=12, end=13):
    return svc.create_segment(
        run_id=run["id"],
        started_at=at(start),
        ended_at=at(end),
        bottle_prefix="B-",
        bottle_start=1,
        bottle_end=3,
        bottle_pad_width=4,
        actor="op",
    )


def test_full_release_flow(svc):
    run, device = setup_run(svc)
    add_samples(svc, device, range(0, 16))
    segment = add_segment(svc, run)
    assert svc.segment_status(segment["id"])["stage"] == "unreleased"

    cert, created = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key="k1"
    )
    assert created and cert["status"] == "active"
    assert svc.list_bottles(segment["id"]) == ["B-0001", "B-0002", "B-0003"]

    delivery, created = svc.claim_segment(
        segment_id=segment["id"],
        claimed_by="worker",
        idempotency_key="c1",
        request_fingerprint="fp",
        observed_certificate_id=cert["id"],
    )
    assert created and delivery["status"] == "delivered"
    assert delivery["bottles"] == ["B-0001", "B-0002", "B-0003"]

    again, created = svc.claim_segment(
        segment_id=segment["id"],
        claimed_by="worker",
        idempotency_key="c1",
        request_fingerprint="fp",
        observed_certificate_id=cert["id"],
    )
    assert not created and again["id"] == delivery["id"]

    with pytest.raises(Exception):
        svc.claim_segment(
            segment_id=segment["id"],
            claimed_by="worker",
            idempotency_key="c2",
            request_fingerprint="fp",
            observed_certificate_id=cert["id"],
        )


def test_issue_refuses_unqualified_segment(svc):
    run, device = setup_run(svc)
    add_samples(svc, device, range(0, 10))
    segment = add_segment(svc, run)
    from app.service import Unprocessable

    with pytest.raises(Unprocessable):
        svc.issue_certificate(
            segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
        )


def test_temperature_correction_quarantines_delivered_but_keeps_delivery(svc):
    run, device = setup_run(svc)
    records = add_samples(svc, device, range(0, 16))
    segment = add_segment(svc, run)
    cert, _ = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
    )
    delivery, _ = svc.claim_segment(
        segment_id=segment["id"],
        claimed_by="worker",
        idempotency_key="c1",
        request_fingerprint="fp",
        observed_certificate_id=cert["id"],
    )

    svc.correct_temperature(
        record_id=records[6], celsius=80.0, reason="probe drift", actor="qa"
    )

    updated = svc.get_certificate(cert["id"])
    assert updated["status"] == "quarantined"
    assert updated["delivery"]["id"] == delivery["id"]
    notices = svc.list_quarantine_notices()
    assert len(notices) == 1
    assert notices[0]["bottles"] == ["B-0001", "B-0002", "B-0003"]
    assert svc.get_delivery(delivery["id"])["status"] == "quarantined"
    assert svc.segment_status(segment["id"])["stage"] == "delivered_quarantined"


def test_unclaimed_certificate_is_stopped_immediately(svc):
    run, device = setup_run(svc)
    add_samples(svc, device, range(0, 16))
    segment = add_segment(svc, run)
    cert, _ = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
    )
    svc.record_event(
        run_id=run["id"], event_type="open", occurred_at=at(0), actor="op"
    ) if False else None
    # A correction moving the anchor forward breaks the 10 minute period.
    # Move the tank open to minute 6; qualification window shrinks to 6..12.
    svc.correct_event_time(
        event_id=svc.get_tank_run(run["id"]) and _open_id(svc, run["id"]),
        occurred_at=at(6),
        reason="open recorded late",
        actor="qa",
    )
    updated = svc.get_certificate(cert["id"])
    assert updated["status"] == "revoked"
    assert updated["delivery"] is None
    assert svc.segment_status(segment["id"])["stage"] == "revoked_unclaimed"
    from app.service import Conflict

    with pytest.raises(Conflict):
        svc.claim_segment(
            segment_id=segment["id"],
            claimed_by="worker",
            idempotency_key="c1",
            request_fingerprint="fp",
            observed_certificate_id=cert["id"],
        )
    assert svc.list_quarantine_notices() == []


def _open_id(svc, run_id):
    with svc.db.read() as conn:
        row = conn.execute(
            "SELECT id FROM tank_events WHERE tank_run_id=? AND event_type='open' "
            "AND superseded_by IS NULL",
            (run_id,),
        ).fetchone()
        return row["id"]


def test_new_refill_event_invalidates_active_certificate(svc):
    run, device = setup_run(svc)
    add_samples(svc, device, range(0, 16))
    segment = add_segment(svc, run)
    cert, _ = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
    )
    # A refill recorded at minute 9 leaves only a 3 minute window.
    svc.record_event(
        run_id=run["id"], event_type="refill", occurred_at=at(9), actor="op"
    )
    assert svc.get_certificate(cert["id"])["status"] == "revoked"
    assert svc.segment_status(segment["id"])["stage"] == "revoked_unclaimed"


def test_recorded_sample_can_split_and_revoke(svc):
    run, device = setup_run(svc)
    add_samples(svc, device, range(0, 11))
    segment = add_segment(svc, run, start=10, end=11)
    cert, _ = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
    )
    assert cert["status"] == "active"
    # A newly recorded cold sample at minute 5.5 splits the run; both halves
    # now have a below-threshold endpoint and the longest run falls short.
    svc.record_temperature(
        device_id=device["id"], observed_at=at(5.5), celsius=70, actor="probe"
    )
    assert svc.get_certificate(cert["id"])["status"] == "revoked"


def test_reissue_after_revocation_is_allowed_once_qualified(svc):
    run, device = setup_run(svc)
    add_samples(svc, device, range(0, 16))
    segment = add_segment(svc, run)
    first, _ = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
    )
    refill = svc.record_event(
        run_id=run["id"], event_type="refill", occurred_at=at(9), actor="op"
    )
    assert svc.get_certificate(first["id"])["status"] == "revoked"
    # Correcting the refill time away restores the qualification basis, but the
    # revoked certificate is not silently reactivated; a fresh one is issued.
    svc.correct_event_time(
        event_id=refill["id"], occurred_at=at(0.5), reason="clock drift", actor="qa"
    )
    assert svc.get_certificate(first["id"])["status"] == "revoked"
    second, created = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key="k2"
    )
    assert created and second["status"] == "active"
    assert svc.segment_status(segment["id"])["stage"] == "released_unclaimed"


def test_correction_restoring_other_run_keeps_certificate(svc):
    run, device = setup_run(svc, required=5 * 60)
    values = list(range(0, 20))
    records = add_samples(svc, device, values)
    segment = add_segment(svc, run, start=18, end=19)
    cert, _ = svc.issue_certificate(
        segment_id=segment["id"], issued_by="lead", note=None, idempotency_key=None
    )
    # Break the run right before the segment; an earlier 5-minute run remains.
    svc.correct_temperature(
        record_id=records[14], celsius=70.0, reason="drift", actor="qa"
    )
    assert svc.get_certificate(cert["id"])["status"] == "active"


def test_release_blocks_overlapping_segments(svc):
    run, device = setup_run(svc)
    add_samples(svc, device, range(0, 20))
    add_segment(svc, run, start=12, end=14)
    from app.service import Conflict

    with pytest.raises(Conflict):
        svc.create_segment(
            run_id=run["id"],
            started_at=at(13),
            ended_at=at(15),
            bottle_prefix="B-",
            bottle_start=10,
            bottle_end=12,
            bottle_pad_width=4,
            actor="op",
        )


def test_bottle_numbers_cannot_be_reused_within_run(svc):
    run, device = setup_run(svc)
    add_samples(svc, device, range(0, 20))
    add_segment(svc, run, start=12, end=14)
    from app.service import Conflict

    # Non-overlapping in time, but bottles B-0001..3 are already sealed into
    # the first segment.
    with pytest.raises(Conflict):
        svc.create_segment(
            run_id=run["id"],
            started_at=at(15),
            ended_at=at(16),
            bottle_prefix="B-",
            bottle_start=3,
            bottle_end=5,
            bottle_pad_width=4,
            actor="op",
        )


def test_segment_cannot_start_before_open(svc):
    run, device = setup_run(svc)
    add_samples(svc, device, range(0, 20))
    from app.service import Unprocessable

    with pytest.raises(Unprocessable):
        add_segment(svc, run, start=-1, end=1)


def test_superseded_temperature_revision_is_not_used(svc):
    run, device = setup_run(svc)
    records = add_samples(svc, device, range(0, 16))
    # Make every record cold, then correct them all back to hot one by one.
    # First correct minute 6 to 80 (breaks), then correct the newer revision
    # to 87 (restores).
    first = svc.correct_temperature(
        record_id=records[6], celsius=80.0, reason="bad", actor="qa"
    )
    assert svc.segment_status(add_segment(svc, run)["id"])["evaluation"][
        "qualified"
    ] is False
    svc.correct_temperature(
        record_id=first["id"], celsius=87.0, reason="fix", actor="qa"
    )
    # The segment was already created inside the assert; fetch it back.
    with svc.db.read() as conn:
        seg = conn.execute("SELECT id FROM segments").fetchone()["id"]
    assert svc.segment_status(seg)["evaluation"]["qualified"] is True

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

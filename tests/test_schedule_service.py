"""Service-level tests for shift scheduling, tokens and tank-run starts."""

import os
import sys
import threading
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db import Database  # noqa: E402
from app.errors import Conflict, NotFound, Unprocessable  # noqa: E402
from app.service import Service  # noqa: E402

BASE = datetime(2026, 7, 1, 8, 0, tzinfo=timezone.utc)
MIN = 60


def at(minutes: float) -> datetime:
    return BASE + timedelta(minutes=minutes)


@pytest.fixture()
def svc(tmp_path):
    db = Database(str(tmp_path / "sched.db"))
    db.initialize()
    return Service(db)


@pytest.fixture()
def workshop(svc):
    """Three tanks, each bound to a distinct device, plus a QC profile."""

    profile = svc.create_qc_profile(
        name="p",
        threshold_c=85,
        required_seconds=600,
        max_gap_seconds=60,
        actor="qa",
    )
    tanks = []
    for i in range(3):
        device = svc.create_device(name=f"dev-{i}", actor="qa")
        tanks.append(
            svc.schedule.create_tank(
                tank_id=f"T{i}",
                device_id=device["id"],
                name=f"tank-{i}",
                actor="qa",
            )
        )
    return profile, tanks


def make_shift(svc, tanks, start=0, end=480):
    return svc.schedule.create_shift(
        starts_at=at(start),
        ends_at=at(end),
        tank_ids=[t["id"] for t in tanks],
        actor="planner",
    )


def make_order(svc, profile, no, *, tanks=("T0", "T1", "T2"), duration=1800,
               earliest=0, latest=480, lot="LOT"):
    return svc.schedule.create_trial_order(
        order_no=no,
        material_lot=lot,
        qc_profile_id=profile["id"],
        allowed_tank_ids=list(tanks),
        earliest_start=at(earliest),
        latest_finish=at(latest),
        duration_seconds=duration,
        actor="planner",
    )


# --------------------------------------------------------------------- setup


def test_tank_is_one_to_one_with_device(svc, workshop):
    profile, tanks = workshop
    device_id = tanks[0]["device_id"]
    with pytest.raises(Conflict):
        svc.schedule.create_tank(
            tank_id="TDUP", device_id=device_id, name="dup", actor="qa"
        )


def test_shift_rejects_overlap_and_oversize(svc, workshop):
    _, tanks = workshop
    make_shift(svc, tanks, 0, 480)
    with pytest.raises(Conflict):
        make_shift(svc, tanks, 240, 720)
    with pytest.raises(Unprocessable):
        make_shift(svc, tanks, 1000, 1000 + 481)
    with pytest.raises(Unprocessable):
        svc.schedule.create_shift(
            starts_at=at(2000),
            ends_at=at(2000 + 30),
            tank_ids=[t["id"] for t in tanks] + ["NOPE"],
            actor="p",
        )


def test_shift_offers_at_most_three_tanks(svc, workshop):
    profile, tanks = workshop
    extra_device = svc.create_device(name="dev-x", actor="qa")
    fourth = svc.schedule.create_tank(
        tank_id="TX", device_id=extra_device["id"], name="x", actor="qa"
    )
    with pytest.raises(Unprocessable):
        svc.schedule.create_shift(
            starts_at=at(0),
            ends_at=at(480),
            tank_ids=[t["id"] for t in tanks] + [fourth["id"]],
            actor="p",
        )


def test_grid_alignment_enforced(svc, workshop):
    _, tanks = workshop
    with pytest.raises(Unprocessable):
        svc.schedule.create_shift(
            starts_at=at(0),
            ends_at=at(47).replace(second=30),
            tank_ids=[tanks[0]["id"]],
            actor="p",
        )


def test_order_needs_ten_minute_minimum(svc, workshop):
    profile, tanks = workshop
    make_shift(svc, tanks)
    with pytest.raises(Unprocessable):
        make_order(svc, profile, "SHORT", duration=300)


# ------------------------------------------------------------- acceptance


def test_new_order_is_scheduled_with_token(svc, workshop):
    profile, tanks = workshop
    make_shift(svc, tanks)
    order = make_order(svc, profile, "O-100")
    assert order["status"] == "accepted"
    assert order["slot_tank_id"] in {"T0", "T1", "T2"}
    assert order["slot_starts_at"] is not None
    assert order["slot_version"] == 1
    assert len(order["confirmation_token"]) >= 16


def test_duplicate_order_number_conflicts(svc, workshop):
    profile, tanks = workshop
    make_shift(svc, tanks)
    make_order(svc, profile, "DUP")
    with pytest.raises(Conflict):
        make_order(svc, profile, "DUP")


def test_order_with_no_capacity_returns_conflict_and_keeps_schedule(svc, workshop):
    profile, tanks = workshop
    # A 30-minute single-tank shift holds at most one 30-minute order.
    make_shift(svc, [tanks[0]], 0, 30)
    o1 = make_order(
        svc, profile, "O1", tanks=("T0",), duration=1800, earliest=0, latest=30
    )
    before_tank = svc.schedule.get_trial_order("O1")["slot_tank_id"]
    with pytest.raises(Conflict):
        make_order(
            svc, profile, "O2", tanks=("T0",), duration=1800, earliest=0, latest=30
        )
    after = svc.schedule.get_trial_order("O1")
    assert after["slot_tank_id"] == before_tank
    assert after["slot_version"] == o1["slot_version"]
    with pytest.raises(NotFound):
        svc.schedule.get_trial_order("O2")


def test_maintenance_conflict_preserves_existing_schedule(svc, workshop):
    profile, tanks = workshop
    shift = make_shift(svc, [tanks[0]], 0, 30)
    make_order(
        svc, profile, "O1", tanks=("T0",), duration=1800, earliest=0, latest=30
    )
    # The order occupies the whole shift; maintenance cannot fit anywhere.
    with pytest.raises(Conflict):
        svc.schedule.register_maintenance(
            shift_id=shift["id"],
            tank_id="T0",
            starts_at=at(0),
            ends_at=at(20),
            note=None,
            actor="maintainer",
        )
    # Maintenance row must not exist either (transaction rolled back).
    assert svc.schedule.list_maintenance() == []
    assert svc.schedule.get_trial_order("O1")["slot_version"] == 1


def test_maintenance_moves_orders_and_rotates_tokens(svc, workshop):
    profile, tanks = workshop
    shift = make_shift(svc, tanks)
    o1 = make_order(
        svc, profile, "O1", tanks=("T0", "T1"), earliest=0, latest=120
    )
    original_token = o1["confirmation_token"]
    original_tank = o1["slot_tank_id"]
    svc.schedule.register_maintenance(
        shift_id=shift["id"],
        tank_id=original_tank,
        starts_at=at(0),
        ends_at=at(30),
        note="seal",
        actor="m",
    )
    moved = svc.schedule.get_trial_order("O1")
    assert moved["confirmation_token"] != original_token
    assert moved["slot_version"] == o1["slot_version"] + 1


def test_unchanged_slot_keeps_token(svc, workshop):
    profile, tanks = workshop
    shift = make_shift(svc, tanks)
    o1 = make_order(svc, profile, "O1", tanks=("T0",), earliest=0, latest=60)
    # Maintenance on a different tank that O1 cannot use anyway.
    svc.schedule.register_maintenance(
        shift_id=shift["id"],
        tank_id="T2",
        starts_at=at(0),
        ends_at=at(30),
        note=None,
        actor="m",
    )
    same = svc.schedule.get_trial_order("O1")
    assert same["slot_tank_id"] == o1["slot_tank_id"]
    assert same["slot_starts_at"] == o1["slot_starts_at"]
    assert same["confirmation_token"] == o1["confirmation_token"]
    assert same["slot_version"] == o1["slot_version"]


# ------------------------------------------------------------- start flow


def test_start_creates_tank_run_and_consumes_token(svc, workshop):
    profile, tanks = workshop
    make_shift(svc, tanks)
    order = make_order(svc, profile, "O1")
    token = order["confirmation_token"]
    view, created = svc.schedule.start_trial_order(
        order_no="O1", confirmation_token=token, actor="operator"
    )
    assert created is True
    run = view["tank_run"]
    assert run["material_lot"] == order["material_lot"]
    assert run["qc_profile_id"] == profile["id"]
    # The run uses the tank's device and opens at the slot start.
    tank = next(t for t in tanks if t["id"] == order["slot_tank_id"])
    assert run["temperature_device_id"] == tank["device_id"]
    assert view["open_event"]["occurred_at"] == order["slot_starts_at"]
    # The order now references the run and the token is consumed.
    refreshed = svc.schedule.get_trial_order("O1")
    assert refreshed["status"] == "started"
    assert refreshed["tank_run_id"] == run["id"]
    assert refreshed["confirmation_token"] is None
    # The run is reachable from the order and vice versa.
    assert svc.get_tank_run(run["id"])["trial_order_no"] == "O1"


def test_start_retry_returns_original_run(svc, workshop):
    profile, tanks = workshop
    make_shift(svc, tanks)
    order = make_order(svc, profile, "O1")
    view, created = svc.schedule.start_trial_order(
        order_no="O1",
        confirmation_token=order["confirmation_token"],
        actor="operator",
    )
    again, created_again = svc.schedule.start_trial_order(
        order_no="O1",
        confirmation_token=order["confirmation_token"],
        actor="operator",
    )
    assert created_again is False
    assert again["tank_run"]["id"] == view["tank_run"]["id"]


def test_stale_token_after_reschedule_is_rejected(svc, workshop):
    profile, tanks = workshop
    shift = make_shift(svc, tanks)
    order = make_order(svc, profile, "O1", tanks=("T0", "T1"), latest=120)
    stale_token = order["confirmation_token"]
    svc.schedule.register_maintenance(
        shift_id=shift["id"],
        tank_id=order["slot_tank_id"],
        starts_at=at(0),
        ends_at=at(30),
        note=None,
        actor="m",
    )
    with pytest.raises(Conflict):
        svc.schedule.start_trial_order(
            order_no="O1", confirmation_token=stale_token, actor="op"
        )
    # No run was created.
    assert svc.schedule.get_trial_order("O1")["tank_run_id"] is None


def test_token_invalid_even_if_slot_restored(svc, workshop):
    profile, tanks = workshop
    shift = make_shift(svc, tanks)
    order = make_order(svc, profile, "O1", tanks=("T0", "T1"), latest=120)
    first_token = order["confirmation_token"]
    original = (order["slot_tank_id"], order["slot_starts_at"])
    # First maintenance moves it.
    svc.schedule.register_maintenance(
        shift_id=shift["id"],
        tank_id=original[0],
        starts_at=at(0),
        ends_at=at(30),
        note="a",
        actor="m",
    )
    moved = svc.schedule.get_trial_order("O1")
    assert (moved["slot_tank_id"], moved["slot_starts_at"]) != original
    # A second maintenance that happens to restore the original time/tank.
    # Build it on the new tank so the order can move back.
    svc.schedule.register_maintenance(
        shift_id=shift["id"],
        tank_id=moved["slot_tank_id"],
        starts_at=at(0),
        ends_at=at(30),
        note="b",
        actor="m",
    )
    restored = svc.schedule.get_trial_order("O1")
    # The very first token must remain unusable regardless.
    with pytest.raises(Conflict):
        svc.schedule.start_trial_order(
            order_no="O1", confirmation_token=first_token, actor="op"
        )


def test_started_order_is_a_fixed_anchor(svc, workshop):
    profile, tanks = workshop
    shift = make_shift(svc, tanks)
    o1 = make_order(svc, profile, "O1", tanks=("T0",), latest=120)
    svc.schedule.start_trial_order(
        order_no="O1",
        confirmation_token=o1["confirmation_token"],
        actor="op",
    )
    # A new order is scheduled around the started occupation rather than on
    # top of it.
    o2 = make_order(svc, profile, "O2", tanks=("T0", "T1"), latest=120)
    started = svc.schedule.get_trial_order("O1")
    newcomer = svc.schedule.get_trial_order("O2")
    if newcomer["slot_tank_id"] == "T0":
        assert newcomer["slot_starts_at"] >= started["slot_ends_at"]
    # Maintenance directly overlapping the started order is rejected.
    start = datetime.fromisoformat(started["slot_starts_at"])
    end = datetime.fromisoformat(started["slot_ends_at"])
    with pytest.raises(Conflict):
        svc.schedule.register_maintenance(
            shift_id=shift["id"],
            tank_id="T0",
            starts_at=start,
            ends_at=end,
            note=None,
            actor="m",
        )


# ------------------------------------------------------------- concurrency


def test_concurrent_reschedule_and_start(svc, workshop):
    profile, tanks = workshop
    shift = make_shift(svc, tanks)
    order = make_order(svc, profile, "O1", tanks=("T0", "T1"), latest=120)
    token = order["confirmation_token"]
    errors: list[Exception] = []

    def start():
        try:
            svc.schedule.start_trial_order(
                order_no="O1", confirmation_token=token, actor="op"
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(("start", exc))

    def reschedule():
        try:
            svc.schedule.register_maintenance(
                shift_id=shift["id"],
                tank_id=order["slot_tank_id"],
                starts_at=at(0),
                ends_at=at(30),
                note=None,
                actor="m",
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(("reschedule", exc))

    t1 = threading.Thread(target=start)
    t2 = threading.Thread(target=reschedule)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    final = svc.schedule.get_trial_order("O1")
    # Serialised by the write lock, the two operations commit in a definite
    # order.  If the start committed first, the later maintenance either moved
    # nothing conflicting or failed; if reschedule committed first, the stale
    # token start failed.  In every case there is at most one tank run and it
    # always corresponds to the order.
    run_count = sum(
        1
        for o in svc.schedule.list_trial_orders()
        if o["tank_run_id"] is not None
    )
    assert run_count <= 1
    if final["status"] == "started":
        run = svc.get_tank_run(final["tank_run_id"])
        assert run["trial_order_no"] == "O1"
        # A run created with the captured token only exists if the start ran
        # before any reschedule that changed the slot.
        started_orders = [tag for tag, _ in errors if tag == "start"]
        assert started_orders == [] or final["slot_version"] == order["slot_version"]
    else:
        # Still accepted: the reschedule won and the stale-token start failed.
        assert any(tag == "start" for tag, _ in errors)


def test_no_duplicate_or_orphan_tank_runs_under_contention(svc, workshop):
    profile, tanks = workshop
    make_shift(svc, tanks)
    order = make_order(svc, profile, "O1")
    token = order["confirmation_token"]
    results = []

    def worker():
        try:
            view, _ = svc.schedule.start_trial_order(
                order_no="O1", confirmation_token=token, actor="op"
            )
            results.append(view["tank_run"]["id"])
        except Conflict:
            results.append("conflict")

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    successful = [r for r in results if r != "conflict"]
    assert len(set(successful)) == 1
    assert len(successful) >= 1


# ------------------------------------------------------------- views


def test_shift_view_lists_orders_with_status_and_token(svc, workshop):
    profile, tanks = workshop
    shift = make_shift(svc, tanks)
    order = make_order(svc, profile, "O1")
    view = svc.schedule.shift_view(shift["id"])
    assert view["trial_order_count"] == 1
    entry = view["orders"][0]
    assert entry["order_no"] == "O1"
    assert entry["tank_id"] == order["slot_tank_id"]
    assert entry["started"] is False
    assert entry["confirmation_token"] == order["confirmation_token"]
    assert "starts_at" in entry and "ends_at" in entry


def test_started_order_hides_token_in_shift_view(svc, workshop):
    profile, tanks = workshop
    shift = make_shift(svc, tanks)
    order = make_order(svc, profile, "O1")
    svc.schedule.start_trial_order(
        order_no="O1",
        confirmation_token=order["confirmation_token"],
        actor="op",
    )
    view = svc.schedule.shift_view(shift["id"])
    entry = view["orders"][0]
    assert entry["started"] is True
    assert entry["confirmation_token"] is None
    assert entry["tank_run_id"] is not None


def test_maintenance_inside_shift_validation(svc, workshop):
    profile, tanks = workshop
    shift = make_shift(svc, tanks)
    with pytest.raises(Unprocessable):
        svc.schedule.register_maintenance(
            shift_id=shift["id"],
            tank_id="T0",
            starts_at=at(470),
            ends_at=at(490),
            note=None,
            actor="m",
        )
    with pytest.raises(Unprocessable):
        svc.schedule.register_maintenance(
            shift_id=shift["id"],
            tank_id="T0",
            starts_at=at(0),
            ends_at=at(5),  # too short
            note=None,
            actor="m",
        )

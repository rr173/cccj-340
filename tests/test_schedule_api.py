"""HTTP API tests for shift scheduling endpoints."""

import os
import sys
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import create_app  # noqa: E402

BASE = datetime(2026, 8, 3, 9, 0, tzinfo=timezone.utc)


def at(minutes: float) -> str:
    return (BASE + timedelta(minutes=minutes)).isoformat()


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(str(tmp_path / "api-sched.db")))


def setup_workshop(client, tank_count=3):
    profile = client.post(
        "/qc-profiles",
        json={
            "name": "p",
            "temperature_threshold_c": 85,
            "required_duration_seconds": 600,
            "max_sample_gap_seconds": 60,
            "actor": "qa",
        },
    ).json()
    tank_ids = []
    for i in range(tank_count):
        device = client.post("/devices", json={"name": f"dev-{i}", "actor": "qa"}).json()
        tank = client.post(
            "/tanks",
            json={
                "id": f"T{i}",
                "temperature_device_id": device["id"],
                "name": f"tank-{i}",
                "actor": "qa",
            },
        ).json()
        tank_ids.append(tank["id"])
    shift = client.post(
        "/shifts",
        json={
            "starts_at": at(0),
            "ends_at": at(480),
            "tank_ids": tank_ids,
            "actor": "planner",
        },
    ).json()
    return profile, tank_ids, shift


def order_payload(profile, no, *, tanks=("T0", "T1", "T2"), duration=1800,
                  earliest=0, latest=480):
    return {
        "order_no": no,
        "material_lot": f"LOT-{no}",
        "qc_profile_id": profile["id"],
        "allowed_tank_ids": list(tanks),
        "earliest_start": at(earliest),
        "latest_finish": at(latest),
        "duration_seconds": duration,
        "actor": "planner",
    }


# --------------------------------------------------------------------- setup


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_create_tank_and_list(client):
    device = client.post("/devices", json={"name": "d", "actor": "qa"}).json()
    resp = client.post(
        "/tanks",
        json={
            "id": "T1",
            "temperature_device_id": device["id"],
            "name": "tank",
            "actor": "qa",
        },
    )
    assert resp.status_code == 201
    assert resp.json()["id"] == "T1"
    listed = client.get("/tanks").json()
    assert any(t["id"] == "T1" for t in listed)


def test_tank_duplicate_device_conflict(client):
    device = client.post("/devices", json={"name": "d", "actor": "qa"}).json()
    body = {
        "temperature_device_id": device["id"],
        "name": "tank",
        "actor": "qa",
    }
    assert client.post("/tanks", json=body).status_code == 201
    resp = client.post("/tanks", json=body)
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "conflict"


def test_shift_overlap_conflict(client):
    _, tank_ids, _ = setup_workshop(client)
    resp = client.post(
        "/shifts",
        json={
            "starts_at": at(240),
            "ends_at": at(720),
            "tank_ids": tank_ids,
            "actor": "p",
        },
    )
    assert resp.status_code == 409


def test_shift_validation_error(client):
    _, tank_ids, _ = setup_workshop(client)
    # Nine-hour shift exceeds the eight-hour limit.
    resp = client.post(
        "/shifts",
        json={
            "starts_at": at(1000),
            "ends_at": at(1000 + 540),
            "tank_ids": tank_ids,
            "actor": "p",
        },
    )
    assert resp.status_code == 422


def test_naive_timestamp_rejected(client):
    _, tank_ids, _ = setup_workshop(client)
    resp = client.post(
        "/shifts",
        json={
            "starts_at": "2026-08-03T09:00:00",
            "ends_at": "2026-08-03T10:00:00",
            "tank_ids": tank_ids,
            "actor": "p",
        },
    )
    assert resp.status_code == 422


# ------------------------------------------------------------- orders


def test_submit_order_returns_schedule_and_token(client):
    profile, _, shift = setup_workshop(client)
    resp = client.post("/trial-orders", json=order_payload(profile, "O-1"))
    assert resp.status_code == 201
    body = resp.json()
    assert body["order_no"] == "O-1"
    assert body["status"] == "accepted"
    assert body["slot_shift_id"] == shift["id"]
    assert body["confirmation_token"]
    assert body["slot_version"] == 1


def test_unschedulable_order_conflicts_and_keeps_schedule(client):
    profile, tank_ids, shift = setup_workshop(client, tank_count=1)
    first = client.post(
        "/trial-orders",
        json=order_payload(
            profile, "O1", tanks=("T0",), duration=1800, earliest=0, latest=30
        ),
    ).json()
    resp = client.post(
        "/trial-orders",
        json=order_payload(
            profile, "O2", tanks=("T0",), duration=1800, earliest=0, latest=30
        ),
    )
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "conflict"
    # Existing order untouched.
    view = client.get("/shifts/" + shift["id"]).json()
    assert [o["order_no"] for o in view["orders"]] == ["O1"]
    assert view["orders"][0]["slot_version"] == first["slot_version"]


def test_maintenance_reschedules_and_rotates_token(client):
    profile, _, shift = setup_workshop(client)
    order = client.post(
        "/trial-orders",
        json=order_payload(profile, "O1", tanks=("T0", "T1"), latest=120),
    ).json()
    old_token = order["confirmation_token"]
    resp = client.post(
        "/maintenance",
        json={
            "shift_id": shift["id"],
            "tank_id": order["slot_tank_id"],
            "starts_at": at(0),
            "ends_at": at(30),
            "note": "gasket",
            "actor": "m",
        },
    )
    assert resp.status_code == 201
    moved = client.get("/trial-orders/O1").json()
    assert moved["confirmation_token"] != old_token
    assert moved["slot_version"] == order["slot_version"] + 1
    assert client.get("/maintenance").json()[0]["note"] == "gasket"


def test_maintenance_conflict_rolls_back(client):
    profile, tank_ids, shift = setup_workshop(client, tank_count=1)
    client.post(
        "/trial-orders",
        json=order_payload(
            profile, "O1", tanks=("T0",), duration=1800, earliest=0, latest=30
        ),
    )
    resp = client.post(
        "/maintenance",
        json={
            "shift_id": shift["id"],
            "tank_id": "T0",
            "starts_at": at(0),
            "ends_at": at(20),
            "note": None,
            "actor": "m",
        },
    )
    assert resp.status_code == 409
    assert client.get("/maintenance").json() == []


# ------------------------------------------------------------- start


def test_start_with_token_creates_tank_run(client):
    profile, _, _ = setup_workshop(client)
    order = client.post("/trial-orders", json=order_payload(profile, "O1")).json()
    resp = client.post(
        "/trial-orders/O1/start",
        json={"confirmation_token": order["confirmation_token"], "actor": "op"},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == "started"
    run = body["tank_run"]
    assert run["material_lot"] == order["material_lot"]
    assert body["open_event"]["occurred_at"] == order["slot_starts_at"]
    # Reachable from the trial order.
    detail = client.get("/trial-orders/O1").json()
    assert detail["tank_run_id"] == run["id"]
    assert client.get(f"/tank-runs/{run['id']}").status_code == 200


def test_start_retry_is_idempotent(client):
    profile, _, _ = setup_workshop(client)
    order = client.post("/trial-orders", json=order_payload(profile, "O1")).json()
    payload = {
        "confirmation_token": order["confirmation_token"],
        "actor": "op",
    }
    first = client.post("/trial-orders/O1/start", json=payload)
    second = client.post("/trial-orders/O1/start", json=payload)
    assert first.status_code == 201
    assert second.status_code == 200
    assert first.json()["tank_run"]["id"] == second.json()["tank_run"]["id"]


def test_start_with_wrong_token_conflicts(client):
    profile, _, _ = setup_workshop(client)
    client.post("/trial-orders", json=order_payload(profile, "O1"))
    resp = client.post(
        "/trial-orders/O1/start",
        json={"confirmation_token": "deadbeef", "actor": "op"},
    )
    assert resp.status_code == 409


def test_stale_token_after_reschedule_rejected(client):
    profile, _, shift = setup_workshop(client)
    order = client.post(
        "/trial-orders",
        json=order_payload(profile, "O1", tanks=("T0", "T1"), latest=120),
    ).json()
    stale = order["confirmation_token"]
    client.post(
        "/maintenance",
        json={
            "shift_id": shift["id"],
            "tank_id": order["slot_tank_id"],
            "starts_at": at(0),
            "ends_at": at(30),
            "note": None,
            "actor": "m",
        },
    )
    resp = client.post(
        "/trial-orders/O1/start",
        json={"confirmation_token": stale, "actor": "op"},
    )
    assert resp.status_code == 409
    # Current token still works.
    current = client.get("/trial-orders/O1").json()["confirmation_token"]
    ok = client.post(
        "/trial-orders/O1/start",
        json={"confirmation_token": current, "actor": "op"},
    )
    assert ok.status_code == 201


def test_start_unknown_order_404(client):
    setup_workshop(client)
    resp = client.post(
        "/trial-orders/NOPE/start",
        json={"confirmation_token": "x", "actor": "op"},
    )
    assert resp.status_code == 404


# ------------------------------------------------------------- views


def test_shift_view_shape(client):
    profile, _, shift = setup_workshop(client)
    order = client.post(
        "/trial-orders", json=order_payload(profile, "O1")
    ).json()
    view = client.get(f"/shifts/{shift['id']}").json()
    assert view["id"] == shift["id"]
    assert len(view["tanks"]) == 3
    entry = view["orders"][0]
    assert entry == {
        "order_no": "O1",
        "tank_id": order["slot_tank_id"],
        "starts_at": order["slot_starts_at"],
        "ends_at": order["slot_ends_at"],
        "status": "accepted",
        "started": False,
        "slot_version": 1,
        "confirmation_token": order["confirmation_token"],
        "tank_run_id": None,
    }
    assert view["maintenance"] == []


def test_trial_orders_listing(client):
    profile, _, _ = setup_workshop(client)
    client.post("/trial-orders", json=order_payload(profile, "O1"))
    client.post("/trial-orders", json=order_payload(profile, "O2"))
    listing = client.get("/trial-orders").json()
    assert [o["order_no"] for o in listing] == ["O1", "O2"]


def test_extra_field_rejected(client):
    profile, _, _ = setup_workshop(client)
    payload = order_payload(profile, "O1")
    payload["unexpected"] = 123
    resp = client.post("/trial-orders", json=payload)
    assert resp.status_code == 422

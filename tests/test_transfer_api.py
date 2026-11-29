"""HTTP-level tests for locations, intake, transfers, handoffs and inventory."""

import os
import sys
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import create_app  # noqa: E402

BASE = datetime(2026, 5, 4, tzinfo=timezone.utc)


def at(minutes: float) -> str:
    return (BASE + timedelta(minutes=minutes)).isoformat()


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(str(tmp_path / "api.db")))


def make_delivery(client, prefix="B-", start=1, end=3):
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
    device = client.post("/devices", json={"name": "d", "actor": "qa"}).json()
    run = client.post(
        "/tank-runs",
        json={
            "material_lot": "L",
            "temperature_device_id": device["id"],
            "qc_profile_id": profile["id"],
            "actor": "qa",
        },
    ).json()
    client.post(
        f"/tank-runs/{run['id']}/events",
        json={"event_type": "open", "occurred_at": at(0), "actor": "op"},
    )
    for minute in range(0, 16):
        client.post(
            "/temperature-records",
            json={
                "device_id": device["id"],
                "observed_at": at(minute),
                "celsius": 87,
                "actor": "p",
            },
        )
    segment = client.post(
        f"/tank-runs/{run['id']}/segments",
        json={
            "started_at": at(12),
            "ended_at": at(13),
            "bottle_prefix": prefix,
            "bottle_start": start,
            "bottle_end": end,
            "bottle_pad_width": 4,
            "actor": "op",
        },
    ).json()
    cert = client.post(
        f"/segments/{segment['id']}/certificates", json={"issued_by": "lead"}
    ).json()
    delivery = client.post(
        f"/segments/{segment['id']}/claims",
        json={"claimed_by": "w"},
        headers={"Idempotency-Key": f"claim-{segment['id']}"},
    ).json()
    return delivery


def make_location(client, name):
    return client.post("/locations", json={"name": name, "actor": "clerk"}).json()


def intake(client, delivery, location, key):
    return client.post(
        f"/deliveries/{delivery['id']}/intake",
        json={"location_id": location["id"], "actor": "clerk"},
        headers={"Idempotency-Key": key},
    )


RANGE = lambda delivery, start, end: {  # noqa: E731
    "delivery_id": delivery["id"],
    "serial_start": start,
    "serial_end": end,
}


def test_transfer_lifecycle_over_http(client):
    d1 = make_delivery(client, "A-", 1, 5)
    d2 = make_delivery(client, "B-", 1, 4)
    wh = make_location(client, "cold-room")
    line = make_location(client, "line-2")
    assert intake(client, d1, wh, "intake-1").status_code == 201
    assert intake(client, d2, wh, "intake-2").status_code == 201

    created = client.post(
        "/transfers",
        json={
            "origin_location_id": wh["id"],
            "destination_location_id": line["id"],
            "items": [
                RANGE(d1, 2, 4),
                RANGE(d1, 5, 5),
                RANGE(d2, 1, 2),
            ],
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "transfer-1"},
    )
    assert created.status_code == 201
    transfer = created.json()
    assert transfer["status"] == "reserved"
    assert {h["bottle_start"] for h in transfer["pending_manifest"]} == {
        "A-0002",
        "A-0005",
        "B-0001",
    }

    # Same request replayed returns the same order, 200, no second order.
    replay = client.post(
        "/transfers",
        json={
            "origin_location_id": wh["id"],
            "destination_location_id": line["id"],
            "items": [
                RANGE(d1, 2, 4),
                RANGE(d1, 5, 5),
                RANGE(d2, 1, 2),
            ],
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "transfer-1"},
    )
    assert replay.status_code == 200
    assert replay.json()["id"] == transfer["id"]
    assert len(client.get("/transfers").json()) == 1

    # Same key, different content => 409 idempotency_conflict.
    clash = client.post(
        "/transfers",
        json={
            "origin_location_id": wh["id"],
            "destination_location_id": line["id"],
            "items": [RANGE(d1, 2, 3)],
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "transfer-1"},
    )
    assert clash.status_code == 409
    assert clash.json()["error"]["code"] == "idempotency_conflict"

    dispatch = client.post(
        f"/transfers/{transfer['id']}/dispatch",
        json={
            "manifest": [
                RANGE(d1, 2, 3),
                RANGE(d1, 4, 5),
                RANGE(d2, 1, 2),
            ],
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "dispatch-1"},
    )
    assert dispatch.status_code == 200
    assert dispatch.json()["transfer"]["status"] == "dispatched"
    assert [h["action"] for h in dispatch.json()["handoffs"]] == [
        "dispatch",
        "dispatch",
        "dispatch",
    ]

    receipts = client.post(
        f"/transfers/{transfer['id']}/receipts",
        json={
            "receive": [RANGE(d1, 2, 3), RANGE(d2, 1, 1)],
            "reject": [RANGE(d2, 2, 2)],
            "actor": "receiver",
        },
        headers={"Idempotency-Key": "receipts-1"},
    )
    assert receipts.status_code == 200
    assert {h["action"] for h in receipts.json()["handoffs"]} == {"receive", "reject"}

    returns = client.post(
        f"/transfers/{transfer['id']}/returns",
        json={"items": [RANGE(d2, 2, 2)], "actor": "clerk"},
        headers={"Idempotency-Key": "returns-1"},
    )
    assert returns.status_code == 200
    assert returns.json()["handoffs"][0]["location_id"] == wh["id"]

    inventory = client.get(f"/locations/{line['id']}/inventory").json()
    assert inventory["totals"]["available"] == 3
    inbox = client.get(f"/locations/{wh['id']}/inventory").json()
    assert inbox["totals"]["available"] >= 3

    handoffs = client.get(
        "/handoffs", params={"transfer_id": transfer["id"]}
    ).json()
    assert {h["action"] for h in handoffs} == {
        "dispatch",
        "receive",
        "reject",
        "return",
    }
    assert all(h["bottle_start"].startswith(("A-", "B-")) for h in handoffs)


def test_transfer_validation_errors(client):
    d1 = make_delivery(client, "A-", 1, 3)
    wh = make_location(client, "wh")
    line = make_location(client, "line")
    intake(client, d1, wh, "intake")
    # Missing Idempotency-Key is refused by the schema.
    assert client.post(
        "/transfers",
        json={
            "origin_location_id": wh["id"],
            "destination_location_id": line["id"],
            "items": [RANGE(d1, 1, 2)],
            "actor": "clerk",
        },
    ).status_code == 422
    # Out-of-bounds and overlapping ranges are 409 and reserve nothing.
    out = client.post(
        "/transfers",
        json={
            "origin_location_id": wh["id"],
            "destination_location_id": line["id"],
            "items": [RANGE(d1, 1, 9)],
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "out"},
    )
    assert out.status_code == 409
    overlap = client.post(
        "/transfers",
        json={
            "origin_location_id": wh["id"],
            "destination_location_id": line["id"],
            "items": [RANGE(d1, 1, 2), RANGE(d1, 2, 3)],
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "overlap"},
    )
    assert overlap.status_code == 409
    assert client.get("/holdings").json()[0]["status"] == "available"


def test_inventory_and_custody_views_distinguish_states(client):
    d1 = make_delivery(client, "A-", 1, 3)
    wh = make_location(client, "wh")
    line = make_location(client, "line")
    intake(client, d1, wh, "intake")
    client.post(
        "/transfers",
        json={
            "origin_location_id": wh["id"],
            "destination_location_id": line["id"],
            "items": [RANGE(d1, 2, 3)],
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "t1"},
    )
    inventory = client.get(f"/locations/{wh['id']}/inventory").json()
    assert [h["bottle_start"] for h in inventory["buckets"]["available"]] == ["A-0001"]
    assert [h["bottle_start"] for h in inventory["buckets"]["reserved"]] == ["A-0002"]
    custody = client.get(f"/deliveries/{d1['id']}/custody").json()
    assert custody["serial_range"] == {"start": 1, "end": 3}
    assert custody["bottle_start"] == "A-0001"
    assert custody["bottle_end"] == "A-0003"


def test_quarantine_blocks_transfer_and_flags_delivery(client):
    d1 = make_delivery(client, "A-", 1, 4)
    wh = make_location(client, "wh")
    line = make_location(client, "line")
    intake(client, d1, wh, "intake")
    order = client.post(
        "/transfers",
        json={
            "origin_location_id": wh["id"],
            "destination_location_id": line["id"],
            "items": [RANGE(d1, 1, 2)],
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "t1"},
    ).json()

    with client.app.state.db.read() as conn:
        record_id = conn.execute(
            "SELECT id FROM temperature_records ORDER BY observed_at LIMIT 1 OFFSET 6"
        ).fetchone()["id"]
    client.post(
        f"/temperature-records/{record_id}/corrections",
        json={"celsius": 80, "reason": "drift", "actor": "qa"},
    )

    after = client.get(f"/transfers/{order['id']}").json()
    assert after["pending_manifest"] == []
    assert client.get(f"/deliveries/{d1['id']}/custody").json()["quarantined"] is True

    blocked = client.post(
        "/transfers",
        json={
            "origin_location_id": wh["id"],
            "destination_location_id": line["id"],
            "items": [RANGE(d1, 1, 1)],
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "t2"},
    )
    assert blocked.status_code == 409

"""HTTP-level tests for store sales and recall refund redemption."""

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
    return TestClient(create_app(str(tmp_path / "sales-api.db")))


def make_delivery(client, prefix="S-", start=1, end=4):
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
    client.post(f"/segments/{segment['id']}/certificates", json={"issued_by": "lead"})
    delivery = client.post(
        f"/segments/{segment['id']}/claims",
        json={"claimed_by": "w"},
        headers={"Idempotency-Key": f"claim-{segment['id']}"},
    ).json()
    location = client.post(
        "/locations", json={"name": "shop-" + prefix, "actor": "clerk"}
    ).json()
    client.post(
        f"/deliveries/{delivery['id']}/intake",
        json={"location_id": location["id"], "actor": "clerk"},
        headers={"Idempotency-Key": f"intake-{delivery['id']}"},
    )
    return delivery, location


def item(delivery, start, end, price):
    return {
        "delivery_id": delivery["id"],
        "serial_start": start,
        "serial_end": end,
        "unit_price_cents": price,
    }


def refund_item(delivery, start, end):
    return {
        "delivery_id": delivery["id"],
        "serial_start": start,
        "serial_end": end,
    }


def sale_body(sale_no, location, items, actual):
    return {
        "sale_no": sale_no,
        "location_id": location["id"],
        "items": items,
        "actual_amount_cents": actual,
        "actor": "clerk",
    }


def quarantine(client, delivery):
    with client.app.state.db.read() as conn:
        record_id = conn.execute(
            "SELECT r.id FROM temperature_records r "
            "JOIN tank_runs t ON t.temperature_device_id = r.device_id "
            "JOIN segments s ON s.tank_run_id = t.id "
            "JOIN deliveries d ON d.segment_id = s.id WHERE d.id = ? "
            "ORDER BY r.observed_at LIMIT 1 OFFSET 6",
            (delivery["id"],),
        ).fetchone()["id"]
    response = client.post(
        f"/temperature-records/{record_id}/corrections",
        json={"celsius": 70, "reason": "recall", "actor": "qa"},
    )
    assert response.status_code == 201


def test_sale_refund_lifecycle_over_http(client):
    delivery, shop = make_delivery(client, "S-", 1, 4)
    returns = client.post(
        "/locations", json={"name": "returns", "actor": "clerk"}
    ).json()

    response = client.post(
        "/sales",
        json=sale_body(
            "SALE-1",
            shop,
            [item(delivery, 1, 2, 500), item(delivery, 3, 4, 500)],
            1200,
        ),
    )
    assert response.status_code == 201
    sale = response.json()
    assert sale["actual_amount_cents"] == 1200
    assert sale["list_total_cents"] == 2000
    assert [
        (a["bottle_start"], a["bottle_end"], a["per_bottle_cents"])
        for a in sale["allocations"]
    ] == [("S-0001", "S-0004", 300)]
    assert client.get(f"/locations/{shop['id']}/inventory").json()["totals"]["available"] == 0

    # Replaying the same sale (even reordered/split) returns the same credential.
    replay = client.post(
        "/sales",
        json=sale_body(
            "SALE-1", shop, [item(delivery, 3, 4, 500), item(delivery, 1, 2, 500)], 1200
        ),
    )
    assert replay.status_code == 200 and replay.json() == sale
    assert len(client.get("/sales").json()) == 1

    conflict = client.post(
        "/sales",
        json=sale_body("SALE-1", shop, [item(delivery, 1, 4, 500)], 1300),
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "idempotency_conflict"

    # A refund before the recall exists is refused.
    early = client.post(
        "/sales/SALE-1/refunds",
        json={
            "refund_no": "REF-0",
            "location_id": returns["id"],
            "items": [refund_item(delivery, 1, 1)],
            "actor": "clerk",
        },
    )
    assert early.status_code == 409

    quarantine(client, delivery)

    refund = client.post(
        "/sales/SALE-1/refunds",
        json={
            "refund_no": "REF-1",
            "location_id": returns["id"],
            "items": [refund_item(delivery, 1, 3)],
            "actor": "clerk",
        },
    )
    assert refund.status_code == 201
    credential = refund.json()
    assert credential["sale_no"] == "SALE-1"
    assert credential["location_id"] == returns["id"]
    assert credential["amount_cents"] == 900
    assert credential["items"] == [
        {
            "delivery_id": delivery["id"],
            "segment_id": credential["items"][0]["segment_id"],
            "serial_start": 1,
            "serial_end": 3,
            "bottle_start": "S-0001",
            "bottle_end": "S-0003",
            "bottle_count": 3,
            "amount_cents": 900,
        }
    ]

    # Same refund request (re-segmented) is idempotent; changing it conflicts.
    again = client.post(
        "/sales/SALE-1/refunds",
        json={
            "refund_no": "REF-1",
            "location_id": returns["id"],
            "items": [refund_item(delivery, 2, 3), refund_item(delivery, 1, 1)],
            "actor": "clerk",
        },
    )
    assert again.status_code == 200 and again.json() == credential
    changed = client.post(
        "/sales/SALE-1/refunds",
        json={
            "refund_no": "REF-1",
            "location_id": returns["id"],
            "items": [refund_item(delivery, 4, 4)],
            "actor": "clerk",
        },
    )
    assert changed.status_code == 409
    assert changed.json()["error"]["code"] == "idempotency_conflict"

    # Repeat redemption of the same bottle is refused.
    duplicate = client.post(
        "/sales/SALE-1/refunds",
        json={
            "refund_no": "REF-dup",
            "location_id": returns["id"],
            "items": [refund_item(delivery, 1, 1)],
            "actor": "clerk",
        },
    )
    assert duplicate.status_code == 409

    # The sale view shows original allocation, redeemed segments and credentials.
    view = client.get("/sales/SALE-1").json()
    assert [(i["serial_start"], i["serial_end"], i["amount_cents"])
            for i in view["refunded_items"]] == [(1, 3, 900)]
    assert [r["refund_no"] for r in view["refunds"]] == ["REF-1"]
    assert view["total_refunded_cents"] == 900
    assert client.get("/sales/SALE-1/refunds/REF-1").json() == credential

    # Returned bottles are quarantined stock at the receiving store.
    inventory = client.get(f"/locations/{returns['id']}/inventory").json()
    assert inventory["totals"]["quarantined"] == 3
    assert inventory["totals"]["available"] == 0
    assert {h["delivery_id"] for h in inventory["quarantined"]} == {delivery["id"]}


def test_sale_validation_over_http(client):
    delivery, shop = make_delivery(client, "V-", 1, 3)
    other, other_shop = make_delivery(client, "W-", 1, 2)

    # Non-positive price is rejected by the schema.
    assert client.post(
        "/sales",
        json=sale_body("S-zero-price", shop, [item(delivery, 1, 1, 0)], 0),
    ).status_code == 422
    # Actual over the list total is a business error.
    over = client.post(
        "/sales",
        json=sale_body("S-over", shop, [item(delivery, 1, 2, 100)], 201),
    )
    assert over.status_code == 422
    # Out of bounds / other shop / duplicate ranges are 409 and book nothing.
    for sale_no, items in [
        ("S-oob", [item(delivery, 1, 4, 100)]),
        ("S-elsewhere", [item(other, 1, 1, 100)]),
        ("S-overlap", [item(delivery, 1, 2, 100), item(delivery, 2, 3, 100)]),
    ]:
        response = client.post(
            "/sales", json=sale_body(sale_no, shop, items, 100)
        )
        assert response.status_code == 409, sale_no
    assert client.get("/sales").json() == []
    assert client.get(f"/locations/{shop['id']}/inventory").json()["totals"]["available"] == 3

    # Missing body fields and unknown fields are schema errors.
    assert client.post(
        "/sales",
        json={
            "sale_no": "S-missing",
            "location_id": shop["id"],
            "items": [item(delivery, 1, 1, 100)],
            "actor": "clerk",
        },
    ).status_code == 422
    assert client.post("/sales/S-unknown/refunds", json={}).status_code == 422
    assert client.get("/sales/S-unknown").status_code == 404
    assert client.get("/sales/S-unknown/refunds/R-1").status_code == 404

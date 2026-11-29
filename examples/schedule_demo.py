#!/usr/bin/env python3
"""End-to-end demonstration of shift scheduling for ad-hoc trial orders.

Run:  python3 examples/schedule_demo.py

Creates a throw-away SQLite database under a temporary directory and walks
through tanks/shifts, accepting trial orders, a maintenance-driven
reschedule (which rotates confirmation tokens), and starting an order to
open a tank run.
"""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402

BASE = datetime(2026, 4, 10, 8, 0, tzinfo=timezone.utc)


def at(minutes: float) -> str:
    return (BASE + timedelta(minutes=minutes)).isoformat()


def main() -> None:
    workdir = tempfile.mkdtemp(prefix="beverage-schedule-")
    client = TestClient(create_app(os.path.join(workdir, "schedule.db")))

    profile = client.post(
        "/qc-profiles",
        json={
            "name": "Trial hot hold",
            "temperature_threshold_c": 85,
            "required_duration_seconds": 600,
            "max_sample_gap_seconds": 60,
            "actor": "qa",
        },
    ).json()

    tank_ids = []
    for i in range(3):
        device = client.post(
            "/devices", json={"name": f"probe-{i}", "actor": "qa"}
        ).json()
        tank = client.post(
            "/tanks",
            json={
                "id": f"TANK-{i}",
                "temperature_device_id": device["id"],
                "name": f"trial tank {i}",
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
    print("shift:", shift["id"], "offers", len(shift["tanks"]), "tanks")

    def submit(no, allowed, latest=180):
        return client.post(
            "/trial-orders",
            json={
                "order_no": no,
                "material_lot": f"LOT-{no}",
                "qc_profile_id": profile["id"],
                "allowed_tank_ids": allowed,
                "earliest_start": at(0),
                "latest_finish": at(latest),
                "duration_seconds": 1800,
                "actor": "planner",
            },
        ).json()

    first = submit("TRIAL-1", ["TANK-0", "TANK-1"])
    print(
        "TRIAL-1 scheduled on",
        first["slot_tank_id"],
        "at",
        first["slot_starts_at"][11:16],
        "token",
        first["confirmation_token"][:8],
    )
    submit("TRIAL-2", ["TANK-0"])

    # Planned maintenance on the first tank forces a re-solve; the moved
    # order's confirmation token rotates.
    client.post(
        "/maintenance",
        json={
            "shift_id": shift["id"],
            "tank_id": first["slot_tank_id"],
            "starts_at": at(0),
            "ends_at": at(30),
            "note": "gasket replacement",
            "actor": "maintenance",
        },
    )
    moved = client.get("/trial-orders/TRIAL-1").json()
    print(
        "after maintenance TRIAL-1 moved to",
        moved["slot_tank_id"],
        "at",
        moved["slot_starts_at"][11:16],
        "new token:",
        moved["confirmation_token"][:8] != first["confirmation_token"][:8],
    )

    # The operator starts the order with its current token, opening a tank
    # run on the tank's device at the scheduled start.
    started = client.post(
        "/trial-orders/TRIAL-1/start",
        json={
            "confirmation_token": moved["confirmation_token"],
            "actor": "operator",
        },
    ).json()
    print(
        "opened tank run",
        started["tank_run"]["id"],
        "at",
        started["open_event"]["occurred_at"][11:16],
    )

    view = client.get(f"/shifts/{shift['id']}").json()
    for order in view["orders"]:
        print(
            " ",
            order["order_no"],
            order["tank_id"],
            order["starts_at"][11:16],
            "started" if order["started"] else "accepted",
        )
    print("maintenance entries:", len(view["maintenance"]))


if __name__ == "__main__":
    main()

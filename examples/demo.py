#!/usr/bin/env python3
"""Walk through the service with an in-process client.

Run:  python3 examples/demo.py

Creates a throw-away SQLite database under a temporary directory.  All QC
numbers below are illustrative workshop inputs, not recommendations.
"""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402

BASE = datetime(2026, 3, 2, 6, 0, tzinfo=timezone.utc)


def at(minutes: float) -> str:
    return (BASE + timedelta(minutes=minutes)).isoformat()


def main() -> None:
    workdir = tempfile.mkdtemp(prefix="beverage-demo-")
    client = TestClient(create_app(os.path.join(workdir, "demo.db")))

    profile = client.post(
        "/qc-profiles",
        json={
            "name": "Line A hot hold",
            "temperature_threshold_c": 85,
            "required_duration_seconds": 600,
            "max_sample_gap_seconds": 60,
            "actor": "qa",
        },
    ).json()
    device = client.post("/devices", json={"name": "probe-7", "actor": "qa"}).json()
    run = client.post(
        "/tank-runs",
        json={
            "material_lot": "LOT-2026-0302-A",
            "temperature_device_id": device["id"],
            "qc_profile_id": profile["id"],
            "actor": "qa",
        },
    ).json()

    client.post(
        f"/tank-runs/{run['id']}/events",
        json={"event_type": "open", "occurred_at": at(0), "actor": "operator"},
    )
    records = {}
    for minute in range(0, 16):
        records[minute] = client.post(
            "/temperature-records",
            json={
                "device_id": device["id"],
                "observed_at": at(minute),
                "celsius": 87.0,
                "actor": "probe-7",
            },
        ).json()["id"]

    segment = client.post(
        f"/tank-runs/{run['id']}/segments",
        json={
            "started_at": at(12),
            "ended_at": at(13),
            "bottle_prefix": "A-",
            "bottle_start": 1,
            "bottle_end": 24,
            "bottle_pad_width": 5,
            "actor": "operator",
        },
    ).json()
    print("segment status before release:", client.get(
        f"/segments/{segment['id']}"
    ).json()["stage"])

    certificate = client.post(
        f"/segments/{segment['id']}/certificates",
        json={"issued_by": "shift-lead", "note": "pre-dispatch check"},
        headers={"Idempotency-Key": "issue-A-1"},
    ).json()
    print("certificate:", certificate["status"])

    claim = client.post(
        f"/segments/{segment['id']}/claims",
        json={"claimed_by": "dispatch-3", "observed_certificate_id": certificate["id"]},
        headers={"Idempotency-Key": "claim-A-1"},
    ).json()
    print("delivered bottles:", claim["bottles"][0], "..", claim["bottles"][-1])

    # ------------------------------------------------------ cross-location
    cold = client.post("/locations", json={"name": "cold-room-1", "actor": "clerk"}).json()
    line = client.post("/locations", json={"name": "line-2", "actor": "clerk"}).json()
    intake = client.post(
        f"/deliveries/{claim['id']}/intake",
        json={"location_id": cold["id"], "actor": "clerk"},
        headers={"Idempotency-Key": "intake-A-1"},
    ).json()
    print("first holding location:", intake["location_id"] == cold["id"],
          "bottles", intake["bottle_start"], "..", intake["bottle_end"])

    order = client.post(
        "/transfers",
        json={
            "origin_location_id": cold["id"],
            "destination_location_id": line["id"],
            "items": [
                {
                    "delivery_id": claim["id"],
                    "serial_start": 1,
                    "serial_end": 3,
                }
            ],
            "note": "line 2 needs bottles",
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "transfer-A-1"},
    ).json()
    print("transfer reserved:", order["status"],
          [(h["bottle_start"], h["bottle_end"]) for h in order["pending_manifest"]])
    replayed = client.post(
        "/transfers",
        json={
            "origin_location_id": cold["id"],
            "destination_location_id": line["id"],
            "items": [
                {
                    "delivery_id": claim["id"],
                    "serial_start": 1,
                    "serial_end": 3,
                }
            ],
            "note": "line 2 needs bottles",
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "transfer-A-1"},
    )
    print("same key replay is one order:", replayed.json()["id"] == order["id"])

    dispatch = client.post(
        f"/transfers/{order['id']}/dispatch",
        json={
            "manifest": [
                {"delivery_id": claim["id"], "serial_start": 1, "serial_end": 3}
            ],
            "actor": "clerk",
        },
        headers={"Idempotency-Key": "dispatch-A-1"},
    ).json()
    print("dispatched:", dispatch["transfer"]["status"])

    receipt = client.post(
        f"/transfers/{order['id']}/receipts",
        json={
            "receive": [
                {"delivery_id": claim["id"], "serial_start": 1, "serial_end": 2}
            ],
            "reject": [
                {"delivery_id": claim["id"], "serial_start": 3, "serial_end": 3}
            ],
            "actor": "receiver",
        },
        headers={"Idempotency-Key": "receipts-A-1"},
    ).json()
    print("hand-off:", [(h["action"], h["bottle_start"], h["bottle_end"])
                        for h in receipt["handoffs"]])
    inventory = client.get(f"/locations/{line['id']}/inventory").json()
    print("line received:", [h["bottle_start"] for h in inventory["buckets"]["available"]])

    # Retrying the same request with the same key returns the same delivery.
    retry = client.post(
        f"/segments/{segment['id']}/claims",
        json={"claimed_by": "dispatch-3", "observed_certificate_id": certificate["id"]},
        headers={"Idempotency-Key": "claim-A-1"},
    ).json()
    print("retry is same delivery:", retry["id"] == claim["id"])

    # A later QC correction at minute 6 invalidates the basis of release.
    client.post(
        f"/temperature-records/{records[6]}/corrections",
        json={"celsius": 79.5, "reason": "probe calibration drift", "actor": "qa"},
    )
    certificate_after = client.get(
        f"/certificates/{certificate['id']}"
    ).json()
    notices = client.get("/quarantine-notices").json()
    print("certificate after correction:", certificate_after["status"])
    print("original delivery preserved:",
          certificate_after["delivery"]["id"] == claim["id"])
    print("quarantine notice covers:", len(notices[0]["bottles"]), "bottles")
    print("segment stage:", client.get(f"/segments/{segment['id']}").json()["stage"])

    # The quarantine follows the bottles across locations: the bottle received
    # on line 2 is still held there, but is no longer available or transferable.
    line_inventory = client.get(f"/locations/{line['id']}/inventory").json()
    print("line after quarantine: available", line_inventory["totals"]["available"],
          "quarantined", line_inventory["totals"]["quarantined"])
    print("delivery whereabouts preserved:",
          sorted({h["location_id"] for h in client.get(
              f"/deliveries/{claim['id']}/custody").json()["holdings"]})
          == sorted({cold["id"], line["id"]}))
    print("database:", os.path.join(workdir, "demo.db"))


if __name__ == "__main__":
    main()

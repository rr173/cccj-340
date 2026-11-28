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


def make_run(client, required=600):
    profile = client.post(
        "/qc-profiles",
        json={
            "name": "p",
            "temperature_threshold_c": 85,
            "required_duration_seconds": required,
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
            "bottle_prefix": "B-",
            "bottle_start": 1,
            "bottle_end": 3,
            "bottle_pad_width": 4,
            "actor": "op",
        },
    ).json()
    return run, segment


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_naive_timestamp_rejected(client):
    run, _ = make_run(client)
    response = client.post(
        f"/tank-runs/{run['id']}/events",
        json={"event_type": "refill", "occurred_at": "2026-05-04T00:05:00", "actor": "op"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_unknown_and_extra_fields_rejected(client):
    response = client.post(
        "/qc-profiles",
        json={
            "name": "p",
            "temperature_threshold_c": 85,
            "required_duration_seconds": 600,
            "max_sample_gap_seconds": 60,
            "actor": "qa",
            "sanitation_advice": "pasteurise longer",
        },
    )
    assert response.status_code == 422


def test_release_claim_and_retry(client):
    _, segment = make_run(client)
    issued = client.post(
        f"/segments/{segment['id']}/certificates",
        json={"issued_by": "lead"},
        headers={"Idempotency-Key": "issue-1"},
    )
    assert issued.status_code == 201
    assert issued.json()["status"] == "active"

    claim = client.post(
        f"/segments/{segment['id']}/claims",
        json={"claimed_by": "worker", "observed_certificate_id": issued.json()["id"]},
        headers={"Idempotency-Key": "claim-1"},
    )
    assert claim.status_code == 201
    assert claim.json()["status"] == "delivered"

    retry = client.post(
        f"/segments/{segment['id']}/claims",
        json={"claimed_by": "worker", "observed_certificate_id": issued.json()["id"]},
        headers={"Idempotency-Key": "claim-1"},
    )
    assert retry.status_code == 200
    assert retry.json()["id"] == claim.json()["id"]

    other = client.post(
        f"/segments/{segment['id']}/claims",
        json={"claimed_by": "worker"},
        headers={"Idempotency-Key": "claim-2"},
    )
    assert other.status_code == 409


def test_claim_requires_idempotency_key(client):
    _, segment = make_run(client)
    client.post(
        f"/segments/{segment['id']}/certificates",
        json={"issued_by": "lead"},
    )
    response = client.post(
        f"/segments/{segment['id']}/claims", json={"claimed_by": "worker"}
    )
    assert response.status_code == 422


def test_stale_observed_certificate_rejected(client):
    _, segment = make_run(client)
    cert = client.post(
        f"/segments/{segment['id']}/certificates", json={"issued_by": "lead"}
    ).json()
    response = client.post(
        f"/segments/{segment['id']}/claims",
        json={"claimed_by": "w", "observed_certificate_id": "some-other-cert"},
        headers={"Idempotency-Key": "claim-1"},
    )
    assert response.status_code == 409
    assert response.json()["error"]["detail"]["current_certificate_id"] == cert["id"]


def test_unqualified_release_returns_evaluation(client):
    run, _ = make_run(client, required=1800)  # needs 30 minutes, only 12 available
    segment = client.post(
        f"/tank-runs/{run['id']}/segments",
        json={
            "started_at": at(13),
            "ended_at": at(14),
            "bottle_start": 10,
            "bottle_end": 12,
            "actor": "op",
        },
    ).json()
    response = client.post(
        f"/segments/{segment['id']}/certificates", json={"issued_by": "lead"}
    )
    assert response.status_code == 422
    evaluation = response.json()["error"]["detail"]["evaluation"]
    assert evaluation["qualified"] is False
    assert evaluation["shortfall_seconds"] > 0


def test_missing_segment_returns_404(client):
    response = client.post(
        "/segments/does-not-exist/certificates", json={"issued_by": "lead"}
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_run_overview_lists_revisions_and_statuses(client):
    run, segment = make_run(client)
    client.post(
        f"/segments/{segment['id']}/certificates", json={"issued_by": "lead"}
    )
    overview = client.get(f"/tank-runs/{run['id']}/overview").json()
    assert overview["segments"][0]["stage"] == "released_unclaimed"
    assert overview["events"][0]["event_type"] == "open"

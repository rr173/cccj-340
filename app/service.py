"""Application service: persistence, evaluation snapshots and release flow."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime

from .custody import CustodyService, apply_delivery_quarantine
from .domain import Evaluation, QcProfile, EffectiveEvent, Sample, evaluate
from .errors import (
    Conflict,
    IdempotencyConflict,
    NotFound,
    ServiceError,
    Unprocessable,
)
from .sales import SalesService
from .schedule_service import ScheduleService
from .timeutil import format_dt, format_us, parse_us, to_us, utc_now


@dataclass(frozen=True)
class CertificateView:
    id: str
    segment_id: str
    status: str
    issued_by: str
    issued_at: str
    note: str | None
    latest_evaluation: dict
    last_evaluated_at: str
    revoked_reason: str | None
    delivery_id: str | None = None
    idempotency_key: str | None = None


class Service:
    def __init__(self, db) -> None:
        self.db = db
        # Cross-location custody shares the same database and write lock.
        self.custody = CustodyService(db)
        # Shift scheduling for ad-hoc trial orders and planned maintenance.
        self.schedule = ScheduleService(db)
        # Store sales and recall refund redemption on top of custody.
        self.sales = SalesService(db)

    # ------------------------------------------------------------------ setup

    def create_qc_profile(
        self,
        *,
        name: str,
        threshold_c: float,
        required_seconds: int,
        max_gap_seconds: float,
        actor: str,
    ) -> dict:
        profile_id = str(uuid.uuid4())
        created_at = format_dt(utc_now())
        with self.db.write() as conn:
            conn.execute(
                """
                INSERT INTO qc_profiles
                    (id, name, temperature_threshold_c,
                     required_duration_seconds, max_sample_gap_seconds,
                     created_at, created_by)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile_id,
                    name,
                    float(threshold_c),
                    int(required_seconds),
                    float(max_gap_seconds),
                    created_at,
                    actor,
                ),
            )
        return self.get_qc_profile(profile_id)

    def get_qc_profile(self, profile_id: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM qc_profiles WHERE id = ?", (profile_id,)
            ).fetchone()
        if row is None:
            raise NotFound(f"QC profile {profile_id!r} does not exist.")
        return dict(row)

    def create_device(self, *, name: str, actor: str) -> dict:
        device_id = str(uuid.uuid4())
        created_at = format_dt(utc_now())
        with self.db.write() as conn:
            conn.execute(
                "INSERT INTO devices (id, name, created_at, created_by) VALUES (?, ?, ?, ?)",
                (device_id, name, created_at, actor),
            )
        return {"id": device_id, "name": name, "created_at": created_at, "created_by": actor}

    def create_tank_run(
        self, *, material_lot: str, device_id: str, qc_profile_id: str, actor: str
    ) -> dict:
        run_id = str(uuid.uuid4())
        created_at = format_dt(utc_now())
        with self.db.write() as conn:
            self._require(conn, "devices", device_id, "Temperature device")
            self._require(conn, "qc_profiles", qc_profile_id, "QC profile")
            conn.execute(
                """
                INSERT INTO tank_runs
                    (id, material_lot, temperature_device_id, qc_profile_id,
                     created_at, created_by)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, material_lot, device_id, qc_profile_id, created_at, actor),
            )
        return self.get_tank_run(run_id)

    def get_tank_run(self, run_id: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM tank_runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None:
            raise NotFound(f"Tank run {run_id!r} does not exist.")
        return dict(row)

    # ------------------------------------------------------------------ events

    def record_event(
        self, *, run_id: str, event_type: str, occurred_at: datetime, actor: str
    ) -> dict:
        occurred_us = to_us(occurred_at)
        occurred = format_us(occurred_us)
        event_id = str(uuid.uuid4())
        created_at = format_dt(utc_now())
        with self.db.write() as conn:
            self._require(conn, "tank_runs", run_id, "Tank run")
            if event_type == "open":
                existing = conn.execute(
                    """
                    SELECT id FROM tank_events
                    WHERE tank_run_id = ? AND event_type = 'open'
                      AND superseded_by IS NULL
                    """,
                    (run_id,),
                ).fetchone()
                if existing:
                    raise Conflict(
                        "This tank run already has an effective open event; "
                        "correct it instead of recording another open."
                    )
            open_us = self._open_us(conn, run_id)
            if event_type != "open" and open_us is None:
                raise Unprocessable(
                    "Record the tank open event before refill or lid-open events."
                )
            if event_type != "open" and occurred_us < open_us:
                raise Unprocessable(
                    "A refill or lid-open event cannot precede the tank open event."
                )
            self._ensure_no_duplicate_event_time(conn, run_id, occurred_us, None)
            conn.execute(
                """
                INSERT INTO tank_events
                    (id, tank_run_id, event_type, occurred_at, revision,
                     root_event_id, superseded_by, reason, actor, created_at)
                VALUES (?, ?, ?, ?, 1, ?, NULL, NULL, ?, ?)
                """,
                (event_id, run_id, event_type, occurred, event_id, actor, created_at),
            )
            # A newly recorded refill/lid-open moves the qualification window
            # and can therefore invalidate certificates already issued.
            affected = self._affected_segment_starts(conn, run_id)
            self._revalidate_for_run(conn, run_id, "event_recorded", affected)
        return self.get_event(event_id)

    def get_event(self, event_id: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM tank_events WHERE id = ?", (event_id,)
            ).fetchone()
        if row is None:
            raise NotFound(f"Tank event {event_id!r} does not exist.")
        return dict(row)

    def correct_event_time(
        self, *, event_id: str, occurred_at: datetime, reason: str, actor: str
    ) -> dict:
        occurred = format_us(to_us(occurred_at))
        created_at = format_dt(utc_now())
        new_id = str(uuid.uuid4())
        with self.db.write() as conn:
            original = conn.execute(
                "SELECT * FROM tank_events WHERE id = ?", (event_id,)
            ).fetchone()
            if original is None:
                raise NotFound(f"Tank event {event_id!r} does not exist.")
            if original["superseded_by"] is not None:
                raise Conflict(
                    "This event revision is already superseded; correct the "
                    "current effective revision."
                )
            run_id = original["tank_run_id"]
            root_id = original["root_event_id"]
            newest = conn.execute(
                """
                SELECT MAX(revision) AS revision FROM tank_events
                WHERE root_event_id = ?
                """,
                (root_id,),
            ).fetchone()["revision"]
            revision = int(newest) + 1
            occurred_us = parse_us(occurred)

            if original["event_type"] == "open":
                open_us = occurred_us
                self._ensure_open_not_after_later_events(
                    conn, run_id, occurred_us
                )
                self._ensure_open_not_after_segments(conn, run_id, occurred_us)
            else:
                open_us = self._open_us(conn, run_id)
                if open_us is None:
                    raise Unprocessable("The tank has no effective open event.")
                if occurred_us < open_us:
                    raise Unprocessable(
                        "A refill or lid-open event cannot precede the tank open event."
                    )
            self._ensure_no_duplicate_event_time(conn, run_id, occurred_us, root_id)

            conn.execute(
                """
                INSERT INTO tank_events
                    (id, tank_run_id, event_type, occurred_at, revision,
                     root_event_id, superseded_by, reason, actor, created_at)
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                """,
                (
                    new_id,
                    run_id,
                    original["event_type"],
                    occurred,
                    revision,
                    root_id,
                    reason,
                    actor,
                    created_at,
                ),
            )
            conn.execute(
                "UPDATE tank_events SET superseded_by = ? WHERE id = ?",
                (new_id, event_id),
            )
            affected = self._affected_segment_starts(conn, run_id)
            self._revalidate_for_run(conn, run_id, "event_correction", affected)
        return self.get_event(new_id)

    def _ensure_no_duplicate_event_time(
        self, conn, run_id: str, occurred_us: int, exclude_root: str | None
    ) -> None:
        # Two effective events at the exactly same instant are ambiguous for
        # anchor selection; reject rather than pick one silently.
        rows = conn.execute(
            """
            SELECT root_event_id, occurred_at FROM tank_events
            WHERE tank_run_id = ? AND superseded_by IS NULL
            """,
            (run_id,),
        ).fetchall()
        for row in rows:
            if exclude_root and row["root_event_id"] == exclude_root:
                continue
            if parse_us(row["occurred_at"]) == occurred_us:
                raise Conflict(
                    "Another effective tank event already has this time; "
                    "event times in a run must be distinct."
                )

    def _ensure_open_not_after_later_events(
        self, conn, run_id: str, open_us: int
    ) -> None:
        rows = conn.execute(
            """
            SELECT root_event_id, occurred_at FROM tank_events
            WHERE tank_run_id = ? AND event_type != 'open'
              AND superseded_by IS NULL
            """,
            (run_id,),
        ).fetchall()
        earlier = [
            row["root_event_id"]
            for row in rows
            if parse_us(row["occurred_at"]) < open_us
        ]
        if earlier:
            raise Unprocessable(
                "Correcting the open event to this time would place it after "
                "existing refill/lid-open events in the same run.",
                detail={"event_roots_after_open": earlier},
            )

    def _ensure_open_not_after_segments(
        self, conn, run_id: str, open_us: int
    ) -> None:
        rows = conn.execute(
            "SELECT id, started_at FROM segments WHERE tank_run_id = ?",
            (run_id,),
        ).fetchall()
        earlier = [
            row["id"] for row in rows if parse_us(row["started_at"]) < open_us
        ]
        if earlier:
            raise Unprocessable(
                "Correcting the open event to this time would place it after "
                "existing discharge segments in the same run.",
                detail={"segment_ids_after_open": earlier},
            )

    def _open_us(self, conn, run_id: str) -> int | None:
        row = conn.execute(
            """
            SELECT occurred_at FROM tank_events
            WHERE tank_run_id = ? AND event_type = 'open'
              AND superseded_by IS NULL
            """,
            (run_id,),
        ).fetchone()
        return parse_us(row["occurred_at"]) if row else None

    # ----------------------------------------------------------------- samples

    def record_temperature(
        self,
        *,
        device_id: str,
        observed_at: datetime,
        celsius: float,
        actor: str,
    ) -> dict:
        observed = format_us(to_us(observed_at))
        record_id = str(uuid.uuid4())
        created_at = format_dt(utc_now())
        with self.db.write() as conn:
            self._require(conn, "devices", device_id, "Temperature device")
            clash = conn.execute(
                "SELECT id FROM temperature_records WHERE device_id = ? AND observed_at = ?",
                (device_id, observed),
            ).fetchone()
            if clash is not None:
                raise Conflict(
                    "A temperature record already exists for this device and "
                    "observation time; use the correction endpoint to revise it.",
                    detail={"record_id": clash["id"]},
                )
            conn.execute(
                """
                INSERT INTO temperature_records
                    (id, device_id, observed_at, celsius, revision, reason,
                     actor, created_at)
                VALUES (?, ?, ?, ?, 1, NULL, ?, ?)
                """,
                (record_id, device_id, observed, float(celsius), actor, created_at),
            )
            runs = self._runs_for_device(conn, device_id)
            for run in runs:
                affected = self._affected_segment_starts(conn, run["id"])
                self._revalidate_for_run(
                    conn, run["id"], "temperature_recorded", affected
                )
        return self.get_temperature(record_id)

    def get_temperature(self, record_id: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM temperature_records WHERE id = ?", (record_id,)
            ).fetchone()
        if row is None:
            raise NotFound(f"Temperature record {record_id!r} does not exist.")
        return dict(row)

    def correct_temperature(
        self,
        *,
        record_id: str,
        celsius: float,
        reason: str,
        actor: str,
    ) -> dict:
        created_at = format_dt(utc_now())
        new_id = str(uuid.uuid4())
        with self.db.write() as conn:
            original = conn.execute(
                "SELECT * FROM temperature_records WHERE id = ?", (record_id,)
            ).fetchone()
            if original is None:
                raise NotFound(f"Temperature record {record_id!r} does not exist.")
            newest = conn.execute(
                """
                SELECT MAX(revision) AS revision FROM temperature_records
                WHERE device_id = ? AND observed_at = ?
                """,
                (original["device_id"], original["observed_at"]),
            ).fetchone()["revision"]
            revision = int(newest) + 1
            conn.execute(
                """
                INSERT INTO temperature_records
                    (id, device_id, observed_at, celsius, revision, reason,
                     actor, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id,
                    original["device_id"],
                    original["observed_at"],
                    float(celsius),
                    revision,
                    reason,
                    actor,
                    created_at,
                ),
            )
            runs = self._runs_for_device(conn, original["device_id"])
            for run in runs:
                affected = self._affected_segment_starts(conn, run["id"])
                self._revalidate_for_run(
                    conn, run["id"], "temperature_correction", affected
                )
        return self.get_temperature(new_id)

    def _runs_for_device(self, conn, device_id: str) -> list[sqlite3.Row]:
        return conn.execute(
            "SELECT id FROM tank_runs WHERE temperature_device_id = ?", (device_id,)
        ).fetchall()

    def _effective_events(self, conn, run_id: str) -> list[EffectiveEvent]:
        rows = conn.execute(
            """
            SELECT * FROM tank_events
            WHERE tank_run_id = ? AND superseded_by IS NULL
            """,
            (run_id,),
        ).fetchall()
        return [
            EffectiveEvent(
                id=row["id"],
                root_event_id=row["root_event_id"],
                event_type=row["event_type"],
                occurred_us=parse_us(row["occurred_at"]),
                revision=row["revision"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def _effective_samples(self, conn, device_id: str) -> list[Sample]:
        rows = conn.execute(
            """
            SELECT observed_at, celsius, revision FROM temperature_records r
            WHERE device_id = ?
              AND revision = (
                  SELECT MAX(r2.revision) FROM temperature_records r2
                  WHERE r2.device_id = r.device_id
                    AND r2.observed_at = r.observed_at
              )
            ORDER BY observed_at
            """,
            (device_id,),
        ).fetchall()
        return [
            Sample(
                observed_us=parse_us(row["observed_at"]),
                celsius=row["celsius"],
                revision=row["revision"],
            )
            for row in rows
        ]

    def _profile(self, conn, profile_id: str) -> QcProfile:
        row = self._require(conn, "qc_profiles", profile_id, "QC profile")
        return QcProfile(
            id=row["id"],
            name=row["name"],
            threshold_c=row["temperature_threshold_c"],
            required_us=int(round(row["required_duration_seconds"] * 1_000_000)),
            max_gap_us=int(round(row["max_sample_gap_seconds"] * 1_000_000)),
        )

    def evaluate_segment_start(
        self, conn, run_id: str, segment_start_us: int
    ) -> Evaluation:
        run = self._require(conn, "tank_runs", run_id, "Tank run")
        profile = self._profile(conn, run["qc_profile_id"])
        events = self._effective_events(conn, run_id)
        samples = self._effective_samples(conn, run["temperature_device_id"])
        return evaluate(events, samples, profile, segment_start_us)

    # ---------------------------------------------------------------- segments

    def create_segment(
        self,
        *,
        run_id: str,
        started_at: datetime,
        ended_at: datetime,
        bottle_prefix: str,
        bottle_start: int,
        bottle_end: int,
        bottle_pad_width: int,
        actor: str,
    ) -> dict:
        start_us, end_us = to_us(started_at), to_us(ended_at)
        if start_us >= end_us:
            raise Unprocessable("A discharge segment must end after it starts.")
        if bottle_start > bottle_end:
            raise Unprocessable("Bottle range start must not exceed its end.")
        if bottle_end - bottle_start + 1 > 100_000:
            raise Unprocessable(
                "Bottle range is too large for one discharge segment.",
                detail={"maximum_bottles": 100_000},
            )
        segment_id = str(uuid.uuid4())
        created_at = format_dt(utc_now())
        with self.db.write() as conn:
            self._require(conn, "tank_runs", run_id, "Tank run")
            open_us = self._open_us(conn, run_id)
            if open_us is None:
                raise Unprocessable(
                    "Record the tank open event before adding discharge segments."
                )
            if start_us < open_us:
                raise Unprocessable(
                    "A discharge segment cannot start before the tank was opened."
                )
            overlapping = conn.execute(
                """
                SELECT id, started_at, ended_at FROM segments
                WHERE tank_run_id = ?
                  AND started_at < ? AND ended_at > ?
                """,
                (run_id, format_us(end_us), format_us(start_us)),
            ).fetchall()
            if overlapping:
                raise Conflict(
                    "Discharge segments of one tank run must not overlap in time.",
                    detail={
                        "conflicting_segment_ids": [row["id"] for row in overlapping]
                    },
                )
            # Bottle numbers identify what was sealed, so one physical bottle
            # cannot belong to two discharge segments.
            bottle_clash = conn.execute(
                """
                SELECT id FROM segments
                WHERE tank_run_id = ? AND bottle_prefix = ?
                  AND bottle_start <= ? AND bottle_end >= ?
                """,
                (run_id, bottle_prefix, bottle_end, bottle_start),
            ).fetchone()
            if bottle_clash is not None:
                raise Conflict(
                    "Another segment of this run already covers bottles in "
                    "this range.",
                    detail={"conflicting_segment_id": bottle_clash["id"]},
                )
            conn.execute(
                """
                INSERT INTO segments
                    (id, tank_run_id, started_at, ended_at, bottle_prefix,
                     bottle_start, bottle_end, bottle_pad_width, created_at,
                     created_by)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    segment_id,
                    run_id,
                    format_us(start_us),
                    format_us(end_us),
                    bottle_prefix,
                    bottle_start,
                    bottle_end,
                    bottle_pad_width,
                    created_at,
                    actor,
                ),
            )
        return self.get_segment(segment_id)

    def get_segment(self, segment_id: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM segments WHERE id = ?", (segment_id,)
            ).fetchone()
        if row is None:
            raise NotFound(f"Segment {segment_id!r} does not exist.")
        return dict(row)

    def list_bottles(self, segment_id: str) -> list[str]:
        segment = self.get_segment(segment_id)
        return self._bottles_from_row(segment)

    def run_overview(self, run_id: str) -> dict:
        with self.db.read() as conn:
            run = self._require(conn, "tank_runs", run_id, "Tank run")
            segment_rows = conn.execute(
                "SELECT id FROM segments WHERE tank_run_id = ? ORDER BY started_at",
                (run_id,),
            ).fetchall()
            events = conn.execute(
                "SELECT * FROM tank_events WHERE tank_run_id = ? "
                "ORDER BY occurred_at, revision",
                (run_id,),
            ).fetchall()
        return {
            "tank_run": dict(run),
            "events": [
                {
                    "id": row["id"],
                    "root_event_id": row["root_event_id"],
                    "event_type": row["event_type"],
                    "occurred_at": row["occurred_at"],
                    "revision": row["revision"],
                    "is_effective": row["superseded_by"] is None,
                    "reason": row["reason"],
                }
                for row in events
            ],
            "segments": [self.segment_status(row["id"]) for row in segment_rows],
        }

    def _affected_segment_starts(self, conn, run_id: str) -> list[int]:
        rows = conn.execute(
            "SELECT started_at FROM segments WHERE tank_run_id = ?",
            (run_id,),
        ).fetchall()
        return [parse_us(row["started_at"]) for row in rows]

    # ------------------------------------------------------------ certificates

    def issue_certificate(
        self,
        *,
        segment_id: str,
        issued_by: str,
        note: str | None,
        idempotency_key: str | None,
        request_fingerprint: str | None = None,
    ) -> tuple[dict, bool]:
        """Issue a release certificate. Returns (view, created)."""

        with self.db.write() as conn:
            segment = self._require(conn, "segments", segment_id, "Segment")
            if idempotency_key:
                existing = conn.execute(
                    "SELECT * FROM certificates WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    if existing["segment_id"] != segment_id:
                        raise IdempotencyConflict(
                            "This idempotency key was already used for a "
                            "different segment.",
                            detail={
                                "existing_certificate_id": existing["id"],
                                "existing_segment_id": existing["segment_id"],
                            },
                        )
                    if (
                        request_fingerprint is not None
                        and existing["request_fingerprint"] is not None
                        and existing["request_fingerprint"] != request_fingerprint
                    ):
                        raise IdempotencyConflict(
                            "This idempotency key was already used with "
                            "different certificate details.",
                            detail={"existing_certificate_id": existing["id"]},
                        )
                    return self._certificate_view(conn, existing), False

            evaluation = self.evaluate_segment_start(
                conn, segment["tank_run_id"], parse_us(segment["started_at"])
            )
            if not evaluation.qualified:
                raise Unprocessable(
                    "The segment does not meet the QC qualification requirements.",
                    detail={"evaluation": evaluation.to_dict()},
                )

            active = conn.execute(
                "SELECT id FROM certificates WHERE segment_id = ? AND status = 'active'",
                (segment_id,),
            ).fetchone()
            if active is not None:
                raise Conflict(
                    "An active certificate already exists for this segment.",
                    detail={"certificate_id": active["id"]},
                )

            certified = conn.execute(
                """
                SELECT id, status FROM certificates
                WHERE segment_id = ? AND status IN ('delivered', 'quarantined')
                """,
                (segment_id,),
            ).fetchone()
            if certified is not None:
                raise Conflict(
                    "This segment was already released or quarantined; "
                    "re-release is not permitted.",
                    detail={"certificate_id": certified["id"], "status": certified["status"]},
                )

            now = format_dt(utc_now())
            cert_id = str(uuid.uuid4())
            qc = self._qc_snapshot(conn, segment["tank_run_id"])
            evaluation_json = _json(evaluation.to_dict())
            conn.execute(
                """
                INSERT INTO certificates
                    (id, segment_id, status, issued_by, issued_at, note,
                     idempotency_key, request_fingerprint, qc_snapshot_json,
                     issued_evaluation_json, latest_evaluation_json,
                     last_evaluated_at, status_changed_at, revoked_reason)
                VALUES (?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    cert_id,
                    segment_id,
                    issued_by,
                    now,
                    note,
                    idempotency_key,
                    request_fingerprint,
                    _json(qc),
                    evaluation_json,
                    evaluation_json,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM certificates WHERE id = ?", (cert_id,)
            ).fetchone()
            return self._certificate_view(conn, row), True

    def get_certificate(self, certificate_id: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM certificates WHERE id = ?", (certificate_id,)
            ).fetchone()
            if row is None:
                raise NotFound(f"Certificate {certificate_id!r} does not exist.")
            return self._certificate_view(conn, row)

    def list_certificates(self, *, segment_id: str | None = None) -> list[dict]:
        with self.db.read() as conn:
            if segment_id:
                rows = conn.execute(
                    "SELECT * FROM certificates WHERE segment_id = ? ORDER BY issued_at",
                    (segment_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM certificates ORDER BY issued_at"
                ).fetchall()
            return [self._certificate_view(conn, row) for row in rows]

    def _qc_snapshot(self, conn, run_id: str) -> dict:
        run = self._require(conn, "tank_runs", run_id, "Tank run")
        profile = self._require(conn, "qc_profiles", run["qc_profile_id"], "QC profile")
        anchor_row = conn.execute(
            """
            SELECT occurred_at FROM tank_events
            WHERE tank_run_id = ? AND event_type = 'open'
              AND superseded_by IS NULL
            """,
            (run_id,),
        ).fetchone()
        return {
            "tank_run_id": run_id,
            "material_lot": run["material_lot"],
            "qc_profile": dict(profile),
            "device_id": run["temperature_device_id"],
            "effective_open_at": anchor_row["occurred_at"] if anchor_row else None,
            "captured_at": format_dt(utc_now()),
        }

    def _certificate_view(self, conn, row) -> dict:
        delivery = conn.execute(
            "SELECT id, claimed_by, claimed_at, idempotency_key FROM deliveries WHERE certificate_id = ?",
            (row["id"],),
        ).fetchone()
        notice = conn.execute(
            "SELECT id, created_at FROM quarantine_notices WHERE certificate_id = ?",
            (row["id"],),
        ).fetchone()
        return {
            "id": row["id"],
            "segment_id": row["segment_id"],
            "status": row["status"],
            "issued_by": row["issued_by"],
            "issued_at": row["issued_at"],
            "note": row["note"],
            "idempotency_key": row["idempotency_key"],
            "qc_snapshot": json.loads(row["qc_snapshot_json"]),
            "issued_evaluation": json.loads(row["issued_evaluation_json"]),
            "latest_evaluation": json.loads(row["latest_evaluation_json"]),
            "last_evaluated_at": row["last_evaluated_at"],
            "status_changed_at": row["status_changed_at"],
            "revoked_reason": row["revoked_reason"],
            "delivery": dict(delivery) if delivery else None,
            "quarantine_notice": dict(notice) if notice else None,
        }

    # ------------------------------------------------------------------ claim

    def claim_segment(
        self,
        *,
        segment_id: str,
        claimed_by: str,
        idempotency_key: str,
        request_fingerprint: str,
        observed_certificate_id: str | None,
    ) -> tuple[dict, bool]:
        """Claim (pick up) a certified segment exactly once.

        Returns (delivery_view, created).
        """

        with self.db.write() as conn:
            segment = self._require(conn, "segments", segment_id, "Segment")
            prior = conn.execute(
                "SELECT * FROM deliveries WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if prior is not None:
                if prior["request_fingerprint"] != request_fingerprint:
                    raise IdempotencyConflict(
                        "This idempotency key was already used with different "
                        "claim details.",
                        detail={"delivery_id": prior["id"]},
                    )
                return self._delivery_view(conn, prior), False

            existing = conn.execute(
                "SELECT * FROM deliveries WHERE segment_id = ?", (segment_id,)
            ).fetchone()
            if existing is not None:
                raise Conflict(
                    "This segment has already been picked up.",
                    detail={
                        "delivery_id": existing["id"],
                        "certificate_id": existing["certificate_id"],
                    },
                )

            cert = conn.execute(
                """
                SELECT * FROM certificates
                WHERE segment_id = ? ORDER BY issued_at DESC, rowid DESC LIMIT 1
                """,
                (segment_id,),
            ).fetchone()
            if cert is None:
                raise Unprocessable(
                    "The segment has no release certificate.",
                    detail={"segment_id": segment_id},
                )
            if observed_certificate_id and observed_certificate_id != cert["id"]:
                raise Conflict(
                    "The certificate you observed is no longer the current one "
                    "for this segment.",
                    detail={"current_certificate_id": cert["id"]},
                )

            evaluation = self.evaluate_segment_start(
                conn, segment["tank_run_id"], parse_us(segment["started_at"])
            )
            if cert["status"] == "revoked":
                raise Conflict(
                    "The certificate for this segment lost its QC basis and is "
                    "not claimable until re-issued.",
                    detail={
                        "certificate_id": cert["id"],
                        "revoked_reason": cert["revoked_reason"],
                        "evaluation": evaluation.to_dict(),
                    },
                )
            if cert["status"] != "active":
                raise Conflict(
                    "The certificate is not active.",
                    detail={"certificate_id": cert["id"], "status": cert["status"]},
                )
            if not evaluation.qualified:
                # Defensive: revalidation should already have revoked it.
                self._revoke_locked(conn, cert, "claim_recheck_failed", evaluation)
                raise Conflict(
                    "The certificate no longer meets the QC requirements.",
                    detail={
                        "certificate_id": cert["id"],
                        "evaluation": evaluation.to_dict(),
                    },
                )

            now = format_dt(utc_now())
            delivery_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO deliveries
                    (id, segment_id, certificate_id, claimed_by, claimed_at,
                     idempotency_key, request_fingerprint)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    delivery_id,
                    segment_id,
                    cert["id"],
                    claimed_by,
                    now,
                    idempotency_key,
                    request_fingerprint,
                ),
            )
            conn.execute(
                """
                UPDATE certificates
                SET status = 'delivered', status_changed_at = ?,
                    latest_evaluation_json = ?, last_evaluated_at = ?
                WHERE id = ?
                """,
                (now, _json(evaluation.to_dict()), now, cert["id"]),
            )
            delivery = conn.execute(
                "SELECT * FROM deliveries WHERE id = ?", (delivery_id,)
            ).fetchone()
            return self._delivery_view(conn, delivery), True

    def get_delivery(self, delivery_id: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM deliveries WHERE id = ?", (delivery_id,)
            ).fetchone()
            if row is None:
                raise NotFound(f"Delivery {delivery_id!r} does not exist.")
            return self._delivery_view(conn, row)

    def _delivery_view(self, conn, row) -> dict:
        segment = conn.execute(
            "SELECT * FROM segments WHERE id = ?", (row["segment_id"],)
        ).fetchone()
        bottles = [
            f"{segment['bottle_prefix']}{str(n).zfill(segment['bottle_pad_width'])}"
            for n in range(segment["bottle_start"], segment["bottle_end"] + 1)
        ]
        notice = conn.execute(
            "SELECT * FROM quarantine_notices WHERE delivery_id = ?", (row["id"],)
        ).fetchone()
        return {
            "id": row["id"],
            "segment_id": row["segment_id"],
            "certificate_id": row["certificate_id"],
            "claimed_by": row["claimed_by"],
            "claimed_at": row["claimed_at"],
            "idempotency_key": row["idempotency_key"],
            "status": "quarantined" if notice else "delivered",
            "bottles": bottles,
            "quarantine_notice": (
                self._notice_view(notice) if notice else None
            ),
        }

    def _notice_view(self, row) -> dict:
        return {
            "id": row["id"],
            "certificate_id": row["certificate_id"],
            "segment_id": row["segment_id"],
            "delivery_id": row["delivery_id"],
            "reason": row["reason"],
            "bottles": json.loads(row["bottle_numbers_json"]),
            "evaluation": json.loads(row["evaluation_json"]),
            "created_at": row["created_at"],
        }

    # ----------------------------------------------------------- revalidation

    def _revalidate_for_run(
        self, conn, run_id: str, trigger: str, segment_starts: list[int]
    ) -> list[dict]:
        if not segment_starts:
            return []
        certs = conn.execute(
            """
            SELECT c.* FROM certificates c
            JOIN segments s ON s.id = c.segment_id
            WHERE s.tank_run_id = ?
              AND c.status IN ('active', 'delivered', 'quarantined', 'revoked')
            """,
            (run_id,),
        ).fetchall()
        changes: list[dict] = []
        for cert in certs:
            segment = conn.execute(
                "SELECT * FROM segments WHERE id = ?", (cert["segment_id"],)
            ).fetchone()
            evaluation = self.evaluate_segment_start(
                conn, run_id, parse_us(segment["started_at"])
            )
            now = format_dt(utc_now())
            conn.execute(
                """
                UPDATE certificates
                SET latest_evaluation_json = ?, last_evaluated_at = ?
                WHERE id = ?
                """,
                (_json(evaluation.to_dict()), now, cert["id"]),
            )
            conn.execute(
                """
                INSERT INTO certificate_revalidations
                    (id, certificate_id, trigger, evaluated_at, qualified,
                     reason, detail_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    cert["id"],
                    trigger,
                    now,
                    1 if evaluation.qualified else 0,
                    evaluation.reason,
                    _json(evaluation.to_dict()),
                ),
            )
            if evaluation.qualified:
                continue
            if cert["status"] == "active":
                self._revoke_locked(conn, cert, trigger, evaluation)
                changes.append(
                    {
                        "certificate_id": cert["id"],
                        "segment_id": cert["segment_id"],
                        "action": "revoked",
                    }
                )
            elif cert["status"] == "delivered":
                notice = self._quarantine_locked(conn, cert, trigger, evaluation)
                changes.append(
                    {
                        "certificate_id": cert["id"],
                        "segment_id": cert["segment_id"],
                        "action": "quarantined",
                        "quarantine_notice_id": notice["id"],
                        "bottles": json.loads(notice["bottle_numbers_json"]),
                        "delivery_preserved": True,
                    }
                )
            # Already revoked or quarantined: the decision stands and the
            # original delivery record is untouched; only the latest
            # evaluation is refreshed above.
        return changes

    def _revoke_locked(self, conn, cert, trigger: str, evaluation: Evaluation) -> None:
        now = format_dt(utc_now())
        conn.execute(
            """
            UPDATE certificates
            SET status = 'revoked', status_changed_at = ?,
                revoked_reason = ?, latest_evaluation_json = ?,
                last_evaluated_at = ?
            WHERE id = ?
            """,
            (now, trigger, _json(evaluation.to_dict()), now, cert["id"]),
        )

    def _quarantine_locked(self, conn, cert, trigger: str, evaluation: Evaluation):
        already = conn.execute(
            "SELECT * FROM quarantine_notices WHERE certificate_id = ?",
            (cert["id"],),
        ).fetchone()
        now = format_dt(utc_now())
        if already is not None:
            return already
        delivery = conn.execute(
            "SELECT * FROM deliveries WHERE certificate_id = ?", (cert["id"],)
        ).fetchone()
        segment = conn.execute(
            "SELECT * FROM segments WHERE id = ?", (cert["segment_id"],)
        ).fetchone()
        if delivery is None or segment is None:
            raise Conflict(
                "Delivered certificate has no delivery or segment record.",
                detail={"certificate_id": cert["id"]},
            )
        bottles = [
            f"{segment['bottle_prefix']}{str(n).zfill(segment['bottle_pad_width'])}"
            for n in range(segment["bottle_start"], segment["bottle_end"] + 1)
        ]
        notice_id = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO quarantine_notices
                (id, certificate_id, segment_id, delivery_id,
                 bottle_numbers_json, reason, evaluation_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                notice_id,
                cert["id"],
                segment["id"],
                delivery["id"],
                json.dumps(bottles),
                trigger,
                _json(evaluation.to_dict()),
                now,
            ),
        )
        conn.execute(
            """
            UPDATE certificates
            SET status = 'quarantined', status_changed_at = ?,
                revoked_reason = ?, latest_evaluation_json = ?,
                last_evaluated_at = ?
            WHERE id = ?
            """,
            (now, trigger, _json(evaluation.to_dict()), now, cert["id"]),
        )
        # Cross-location custody: every bottle of this delivery stops being
        # available and transferable at once, wherever it is now.  Reserved
        # bottles are pulled from their open order; in-transit/pending-return
        # bottles keep their hand-off state but are flagged quarantined.
        apply_delivery_quarantine(conn, delivery["id"])
        return conn.execute(
            "SELECT * FROM quarantine_notices WHERE id = ?", (notice_id,)
        ).fetchone()

    def quarantine_notice(self, notice_id: str) -> dict:
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT * FROM quarantine_notices WHERE id = ?", (notice_id,)
            ).fetchone()
        if row is None:
            raise NotFound(f"Quarantine notice {notice_id!r} does not exist.")
        return self._notice_view(row)

    def list_quarantine_notices(self) -> list[dict]:
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT * FROM quarantine_notices ORDER BY created_at"
            ).fetchall()
        return [self._notice_view(row) for row in rows]

    def revalidate_run(self, run_id: str) -> list[dict]:
        """Explicit re-evaluation entry point (useful after configuration edits)."""

        with self.db.write() as conn:
            self._require(conn, "tank_runs", run_id, "Tank run")
            affected = self._affected_segment_starts(conn, run_id)
            return self._revalidate_for_run(conn, run_id, "manual_revalidation", affected)

    def segment_status(self, segment_id: str) -> dict:
        with self.db.read() as conn:
            segment = self._require(conn, "segments", segment_id, "Segment")
            evaluation = self.evaluate_segment_start(
                conn, segment["tank_run_id"], parse_us(segment["started_at"])
            )
            certs = conn.execute(
                "SELECT id, status FROM certificates WHERE segment_id = ? "
                "ORDER BY issued_at, rowid",
                (segment_id,),
            ).fetchall()
            delivery = conn.execute(
                "SELECT id FROM deliveries WHERE segment_id = ?", (segment_id,)
            ).fetchone()
            notice = None
            if delivery is not None:
                notice = conn.execute(
                    "SELECT id FROM quarantine_notices WHERE delivery_id = ?",
                    (delivery["id"],),
                ).fetchone()
        current = certs[-1] if certs else None
        if notice is not None:
            stage = "delivered_quarantined"
        elif delivery is not None:
            stage = "delivered"
        elif current is not None and current["status"] == "active":
            stage = "released_unclaimed"
        elif current is not None and current["status"] == "revoked":
            stage = "revoked_unclaimed"
        else:
            stage = "unreleased"
        return {
            "segment_id": segment_id,
            "stage": stage,
            "current_certificate_id": current["id"] if current else None,
            "current_certificate_status": current["status"] if current else None,
            "delivery_id": delivery["id"] if delivery else None,
            "quarantine_notice_id": notice["id"] if notice else None,
            "evaluation": evaluation.to_dict(),
            "bottles": self._bottles_from_row(segment),
        }

    def _bottles_from_row(self, segment) -> list[str]:
        return [
            f"{segment['bottle_prefix']}{str(n).zfill(segment['bottle_pad_width'])}"
            for n in range(segment["bottle_start"], segment["bottle_end"] + 1)
        ]

    # ------------------------------------------------------------------ misc

    def _require(self, conn, table: str, row_id: str, label: str):
        row = conn.execute(
            f"SELECT * FROM {table} WHERE id = ?", (row_id,)
        ).fetchone()
        if row is None:
            raise NotFound(f"{label} {row_id!r} does not exist.")
        return row


def _json(value) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)

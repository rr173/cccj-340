"""FastAPI surface for the beverage workshop release service."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .db import Database
from .service import Service, ServiceError
from .timeutil import to_us


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ActorModel(ApiModel):
    actor: str = Field(min_length=1, max_length=120)


def _require_offset(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include a UTC offset, e.g. +00:00")
    to_us(value)
    return value


class QcProfileIn(ActorModel):
    name: str = Field(min_length=1, max_length=200)
    temperature_threshold_c: float
    required_duration_seconds: Annotated[int, Field(gt=0)]
    max_sample_gap_seconds: Annotated[float, Field(gt=0)]


class DeviceIn(ActorModel):
    name: str = Field(min_length=1, max_length=200)


class TankRunIn(ActorModel):
    material_lot: str = Field(min_length=1, max_length=200)
    temperature_device_id: str
    qc_profile_id: str


class EventIn(ActorModel):
    event_type: str
    occurred_at: datetime
    _offset = field_validator("occurred_at")(_require_offset)

    @field_validator("event_type")
    @classmethod
    def _known_type(cls, value: str) -> str:
        if value not in {"open", "refill", "lid_open"}:
            raise ValueError("event_type must be one of open, refill, lid_open")
        return value


class EventCorrectionIn(ActorModel):
    occurred_at: datetime
    reason: str = Field(min_length=1, max_length=500)
    actor: str = Field(min_length=1, max_length=120)
    _offset = field_validator("occurred_at")(_require_offset)


class TemperatureIn(ActorModel):
    device_id: str
    observed_at: datetime
    celsius: float
    actor: str = Field(min_length=1, max_length=120)
    _offset = field_validator("observed_at")(_require_offset)


class TemperatureCorrectionIn(ActorModel):
    celsius: float
    reason: str = Field(min_length=1, max_length=500)
    actor: str = Field(min_length=1, max_length=120)


class SegmentIn(ActorModel):
    started_at: datetime
    ended_at: datetime
    bottle_prefix: str = Field(default="", max_length=40)
    bottle_start: Annotated[int, Field(ge=0)]
    bottle_end: Annotated[int, Field(ge=0)]
    bottle_pad_width: Annotated[int, Field(ge=0, le=12)] = 0
    actor: str = Field(min_length=1, max_length=120)
    _offset = field_validator("started_at", "ended_at")(_require_offset)


class CertificateIn(ApiModel):
    issued_by: str = Field(min_length=1, max_length=120)
    note: str | None = Field(default=None, max_length=1000)


class ClaimIn(ApiModel):
    claimed_by: str = Field(min_length=1, max_length=120)
    observed_certificate_id: str | None = None


def get_service(request: Request) -> Service:
    return request.app.state.service


Svc = Annotated[Service, Depends(get_service)]


def create_app(database_path: str | None = None) -> FastAPI:
    path = database_path or os.environ.get(
        "BEVERAGE_DB", os.path.join(os.getcwd(), "data", "beverage.db")
    )
    db = Database(path)
    db.initialize()

    app = FastAPI(
        title="Beverage Workshop Release Service",
        version="1.0.0",
        description=(
            "Applies workshop-supplied QC parameters to tank discharge "
            "segments and manages release certificates. No sanitation or "
            "process advice is produced."
        ),
    )
    app.state.db = db
    app.state.service = Service(db)

    # ------------------------------------------------------------- errors

    @app.exception_handler(ServiceError)
    async def _service_error(request: Request, exc: ServiceError):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {"code": exc.code, "message": exc.message, "detail": exc.detail}
            },
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request does not match the API schema.",
                    "detail": {"errors": json.loads(json.dumps(exc.errors(), default=str))},
                }
            },
        )

    # ------------------------------------------------------------- health

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    # ------------------------------------------------------------- setup

    @app.post("/qc-profiles", status_code=201)
    def create_qc_profile(body: QcProfileIn, svc: Svc) -> dict:
        return svc.create_qc_profile(
            name=body.name,
            threshold_c=body.temperature_threshold_c,
            required_seconds=body.required_duration_seconds,
            max_gap_seconds=body.max_sample_gap_seconds,
            actor=body.actor,
        )

    @app.get("/qc-profiles/{profile_id}")
    def get_qc_profile(profile_id: str, svc: Svc) -> dict:
        return svc.get_qc_profile(profile_id)

    @app.post("/devices", status_code=201)
    def create_device(body: DeviceIn, svc: Svc) -> dict:
        return svc.create_device(name=body.name, actor=body.actor)

    @app.post("/tank-runs", status_code=201)
    def create_tank_run(body: TankRunIn, svc: Svc) -> dict:
        return svc.create_tank_run(
            material_lot=body.material_lot,
            device_id=body.temperature_device_id,
            qc_profile_id=body.qc_profile_id,
            actor=body.actor,
        )

    @app.get("/tank-runs/{run_id}")
    def get_tank_run(run_id: str, svc: Svc) -> dict:
        return svc.get_tank_run(run_id)

    @app.get("/tank-runs/{run_id}/overview")
    def run_overview(run_id: str, svc: Svc) -> dict:
        return svc.run_overview(run_id)

    @app.post("/tank-runs/{run_id}/events", status_code=201)
    def record_event(run_id: str, body: EventIn, svc: Svc) -> dict:
        return svc.record_event(
            run_id=run_id,
            event_type=body.event_type,
            occurred_at=body.occurred_at,
            actor=body.actor,
        )

    @app.post("/tank-events/{event_id}/corrections", status_code=201)
    def correct_event(event_id: str, body: EventCorrectionIn, svc: Svc) -> dict:
        return svc.correct_event_time(
            event_id=event_id,
            occurred_at=body.occurred_at,
            reason=body.reason,
            actor=body.actor,
        )

    @app.post("/temperature-records", status_code=201)
    def record_temperature(body: TemperatureIn, svc: Svc) -> dict:
        return svc.record_temperature(
            device_id=body.device_id,
            observed_at=body.observed_at,
            celsius=body.celsius,
            actor=body.actor,
        )

    @app.post("/temperature-records/{record_id}/corrections", status_code=201)
    def correct_temperature(
        record_id: str, body: TemperatureCorrectionIn, svc: Svc
    ) -> dict:
        return svc.correct_temperature(
            record_id=record_id,
            celsius=body.celsius,
            reason=body.reason,
            actor=body.actor,
        )

    @app.post("/tank-runs/{run_id}/segments", status_code=201)
    def create_segment(run_id: str, body: SegmentIn, svc: Svc) -> dict:
        segment = svc.create_segment(
            run_id=run_id,
            started_at=body.started_at,
            ended_at=body.ended_at,
            bottle_prefix=body.bottle_prefix,
            bottle_start=body.bottle_start,
            bottle_end=body.bottle_end,
            bottle_pad_width=body.bottle_pad_width,
            actor=body.actor,
        )
        return {**segment, "bottles": svc.list_bottles(segment["id"])}

    @app.get("/segments/{segment_id}")
    def get_segment(segment_id: str, svc: Svc) -> dict:
        return svc.segment_status(segment_id)

    @app.post("/segments/{segment_id}/certificates", status_code=201)
    def issue_certificate(
        segment_id: str,
        body: CertificateIn,
        svc: Svc,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> Any:
        fingerprint = hashlib.sha256(
            json.dumps(
                {"segment_id": segment_id, "issued_by": body.issued_by, "note": body.note},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        view, created = svc.issue_certificate(
            segment_id=segment_id,
            issued_by=body.issued_by,
            note=body.note,
            idempotency_key=idempotency_key,
            request_fingerprint=fingerprint,
        )
        return JSONResponse(status_code=201 if created else 200, content=view)

    @app.get("/certificates/{certificate_id}")
    def get_certificate(certificate_id: str, svc: Svc) -> dict:
        return svc.get_certificate(certificate_id)

    @app.get("/certificates")
    def list_certificates(
        svc: Svc, segment_id: Annotated[str | None, Query()] = None
    ) -> list[dict]:
        return svc.list_certificates(segment_id=segment_id)

    @app.post("/segments/{segment_id}/claims", status_code=201)
    def claim_segment(
        segment_id: str,
        body: ClaimIn,
        svc: Svc,
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1)],
    ) -> Any:
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "segment_id": segment_id,
                    "claimed_by": body.claimed_by,
                    "observed_certificate_id": body.observed_certificate_id,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        delivery, created = svc.claim_segment(
            segment_id=segment_id,
            claimed_by=body.claimed_by,
            idempotency_key=idempotency_key,
            request_fingerprint=fingerprint,
            observed_certificate_id=body.observed_certificate_id,
        )
        return JSONResponse(status_code=201 if created else 200, content=delivery)

    @app.get("/deliveries/{delivery_id}")
    def get_delivery(delivery_id: str, svc: Svc) -> dict:
        return svc.get_delivery(delivery_id)

    @app.get("/quarantine-notices")
    def list_quarantine_notices(svc: Svc) -> list[dict]:
        return svc.list_quarantine_notices()

    @app.get("/quarantine-notices/{notice_id}")
    def get_quarantine_notice(notice_id: str, svc: Svc) -> dict:
        return svc.quarantine_notice(notice_id)

    @app.post("/tank-runs/{run_id}/revalidate")
    def revalidate_run(run_id: str, svc: Svc) -> dict:
        return {"run_id": run_id, "changes": svc.revalidate_run(run_id)}

    return app


app = create_app()

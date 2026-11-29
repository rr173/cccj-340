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


# ---------------------------------------------------------- custody & transfer


class LocationIn(ActorModel):
    name: str = Field(min_length=1, max_length=200)


class IntakeIn(ActorModel):
    location_id: str = Field(min_length=1)


class SerialRangeIn(ApiModel):
    delivery_id: str = Field(min_length=1)
    serial_start: Annotated[int, Field(ge=0)]
    serial_end: Annotated[int, Field(ge=0)]


class TransferCreateIn(ActorModel):
    origin_location_id: str = Field(min_length=1)
    destination_location_id: str = Field(min_length=1)
    items: list[SerialRangeIn] = Field(min_length=1)
    note: str | None = Field(default=None, max_length=1000)
    actor: str = Field(min_length=1, max_length=120)


class TransferCancelIn(ActorModel):
    reason: str | None = Field(default=None, max_length=1000)


class TransferDispatchIn(ActorModel):
    manifest: list[SerialRangeIn] = Field(min_length=1)
    note: str | None = Field(default=None, max_length=1000)


class TransferReceiptsIn(ActorModel):
    receive: list[SerialRangeIn] = Field(default_factory=list)
    reject: list[SerialRangeIn] = Field(default_factory=list)
    note: str | None = Field(default=None, max_length=1000)


class TransferReturnsIn(ActorModel):
    items: list[SerialRangeIn] = Field(min_length=1)
    note: str | None = Field(default=None, max_length=1000)


# ------------------------------------------------------- store sale & refund


class SaleItemIn(ApiModel):
    delivery_id: str = Field(min_length=1)
    serial_start: Annotated[int, Field(ge=0)]
    serial_end: Annotated[int, Field(ge=0)]
    unit_price_cents: Annotated[int, Field(gt=0)]


class SaleIn(ActorModel):
    sale_no: str = Field(min_length=1, max_length=120)
    location_id: str = Field(min_length=1)
    items: list[SaleItemIn] = Field(min_length=1)
    actual_amount_cents: Annotated[int, Field(ge=0)]


class RefundItemIn(ApiModel):
    delivery_id: str = Field(min_length=1)
    serial_start: Annotated[int, Field(ge=0)]
    serial_end: Annotated[int, Field(ge=0)]


class RefundIn(ActorModel):
    refund_no: str = Field(min_length=1, max_length=120)
    location_id: str = Field(min_length=1)
    items: list[RefundItemIn] = Field(min_length=1)


# ------------------------------------------------------------- shift scheduling


class TankIn(ActorModel):
    id: str | None = Field(default=None, min_length=1, max_length=64)
    temperature_device_id: str
    name: str = Field(min_length=1, max_length=200)


class ShiftIn(ActorModel):
    starts_at: datetime
    ends_at: datetime
    tank_ids: list[str] = Field(min_length=1)
    _offset = field_validator("starts_at", "ends_at")(_require_offset)


class TrialOrderIn(ActorModel):
    order_no: str = Field(min_length=1, max_length=80)
    material_lot: str = Field(min_length=1, max_length=200)
    qc_profile_id: str
    allowed_tank_ids: list[str] = Field(min_length=1)
    earliest_start: datetime
    latest_finish: datetime
    duration_seconds: Annotated[int, Field(ge=600)]
    _offset = field_validator("earliest_start", "latest_finish")(_require_offset)


class MaintenanceIn(ActorModel):
    shift_id: str = Field(min_length=1)
    tank_id: str = Field(min_length=1)
    starts_at: datetime
    ends_at: datetime
    note: str | None = Field(default=None, max_length=1000)
    _offset = field_validator("starts_at", "ends_at")(_require_offset)


class TrialOrderStartIn(ActorModel):
    confirmation_token: str = Field(min_length=1, max_length=120)


def _fingerprint(path: str, payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            {"path": path, "body": payload},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode()
    ).hexdigest()


def _ranges(items) -> list[dict]:
    return [
        {
            "delivery_id": item.delivery_id,
            "serial_start": item.serial_start,
            "serial_end": item.serial_end,
        }
        for item in items
    ]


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

    # ------------------------------------------------- custody & transfers

    @app.post("/locations", status_code=201)
    def create_location(body: LocationIn, svc: Svc) -> dict:
        return svc.custody.create_location(name=body.name, actor=body.actor)

    @app.get("/locations")
    def list_locations(svc: Svc) -> list[dict]:
        return svc.custody.list_locations()

    @app.get("/locations/{location_id}")
    def get_location(location_id: str, svc: Svc) -> dict:
        return svc.custody.get_location(location_id)

    @app.get("/locations/{location_id}/inventory")
    def location_inventory(
        location_id: str,
        svc: Svc,
        delivery_id: Annotated[str | None, Query()] = None,
    ) -> dict:
        return svc.custody.location_inventory(location_id, delivery_id=delivery_id)

    @app.post("/deliveries/{delivery_id}/intake", status_code=201)
    def intake_delivery(
        delivery_id: str,
        body: IntakeIn,
        svc: Svc,
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1)],
    ) -> Any:
        payload = {"delivery_id": delivery_id, "location_id": body.location_id, "actor": body.actor}
        view, created = svc.custody.intake_delivery(
            delivery_id=delivery_id,
            location_id=body.location_id,
            actor=body.actor,
            idempotency_key=idempotency_key,
            request_fingerprint=_fingerprint(f"/deliveries/{delivery_id}/intake", payload),
        )
        return JSONResponse(status_code=201 if created else 200, content=view)

    @app.get("/deliveries/{delivery_id}/custody")
    def delivery_custody(delivery_id: str, svc: Svc) -> dict:
        return svc.custody.delivery_custody(delivery_id)

    @app.get("/holdings")
    def list_holdings(
        svc: Svc,
        delivery_id: Annotated[str | None, Query()] = None,
        location_id: Annotated[str | None, Query()] = None,
        status: Annotated[str | None, Query()] = None,
        quarantined: Annotated[bool | None, Query()] = None,
    ) -> list[dict]:
        return svc.custody.list_holdings(
            delivery_id=delivery_id,
            location_id=location_id,
            status=status,
            quarantined=quarantined,
        )

    @app.post("/transfers", status_code=201)
    def create_transfer(
        body: TransferCreateIn,
        svc: Svc,
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1)],
    ) -> Any:
        payload = {
            "origin_location_id": body.origin_location_id,
            "destination_location_id": body.destination_location_id,
            "items": _ranges(body.items),
            "note": body.note,
            "actor": body.actor,
        }
        view, created = svc.custody.create_transfer(
            origin_location_id=body.origin_location_id,
            destination_location_id=body.destination_location_id,
            items=_ranges(body.items),
            note=body.note,
            actor=body.actor,
            idempotency_key=idempotency_key,
            request_fingerprint=_fingerprint("/transfers", payload),
        )
        return JSONResponse(status_code=201 if created else 200, content=view)

    @app.get("/transfers")
    def list_transfers(
        svc: Svc,
        origin_location_id: Annotated[str | None, Query()] = None,
        destination_location_id: Annotated[str | None, Query()] = None,
    ) -> list[dict]:
        return svc.custody.list_transfers(
            origin_location_id=origin_location_id,
            destination_location_id=destination_location_id,
        )

    @app.get("/transfers/{transfer_id}")
    def get_transfer(transfer_id: str, svc: Svc) -> dict:
        return svc.custody.get_transfer(transfer_id)

    @app.post("/transfers/{transfer_id}/cancel")
    def cancel_transfer(
        transfer_id: str,
        body: TransferCancelIn,
        svc: Svc,
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1)],
    ) -> Any:
        payload = {"transfer_id": transfer_id, "actor": body.actor, "reason": body.reason}
        view, created = svc.custody.cancel_transfer(
            transfer_id=transfer_id,
            actor=body.actor,
            reason=body.reason,
            idempotency_key=idempotency_key,
            request_fingerprint=_fingerprint(f"/transfers/{transfer_id}/cancel", payload),
        )
        return JSONResponse(status_code=200 if created else 200, content=view)

    @app.post("/transfers/{transfer_id}/dispatch")
    def dispatch_transfer(
        transfer_id: str,
        body: TransferDispatchIn,
        svc: Svc,
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1)],
    ) -> Any:
        payload = {
            "transfer_id": transfer_id,
            "manifest": _ranges(body.manifest),
            "note": body.note,
            "actor": body.actor,
        }
        view, created = svc.custody.dispatch_transfer(
            transfer_id=transfer_id,
            manifest=_ranges(body.manifest),
            actor=body.actor,
            note=body.note,
            idempotency_key=idempotency_key,
            request_fingerprint=_fingerprint(f"/transfers/{transfer_id}/dispatch", payload),
        )
        return JSONResponse(status_code=200 if created else 200, content=view)

    @app.post("/transfers/{transfer_id}/receipts")
    def record_receipts(
        transfer_id: str,
        body: TransferReceiptsIn,
        svc: Svc,
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1)],
    ) -> Any:
        payload = {
            "transfer_id": transfer_id,
            "receive": _ranges(body.receive),
            "reject": _ranges(body.reject),
            "note": body.note,
            "actor": body.actor,
        }
        view, _ = svc.custody.record_receipts(
            transfer_id=transfer_id,
            receive=_ranges(body.receive),
            reject=_ranges(body.reject),
            actor=body.actor,
            note=body.note,
            idempotency_key=idempotency_key,
            request_fingerprint=_fingerprint(f"/transfers/{transfer_id}/receipts", payload),
        )
        return JSONResponse(status_code=200, content=view)

    @app.post("/transfers/{transfer_id}/returns")
    def record_returns(
        transfer_id: str,
        body: TransferReturnsIn,
        svc: Svc,
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1)],
    ) -> Any:
        payload = {
            "transfer_id": transfer_id,
            "items": _ranges(body.items),
            "note": body.note,
            "actor": body.actor,
        }
        view, _ = svc.custody.record_returns(
            transfer_id=transfer_id,
            items=_ranges(body.items),
            actor=body.actor,
            note=body.note,
            idempotency_key=idempotency_key,
            request_fingerprint=_fingerprint(f"/transfers/{transfer_id}/returns", payload),
        )
        return JSONResponse(status_code=200, content=view)

    @app.get("/handoffs")
    def list_handoffs(
        svc: Svc,
        transfer_id: Annotated[str | None, Query()] = None,
        delivery_id: Annotated[str | None, Query()] = None,
        location_id: Annotated[str | None, Query()] = None,
    ) -> list[dict]:
        return svc.custody.list_handoffs(
            transfer_id=transfer_id,
            delivery_id=delivery_id,
            location_id=location_id,
        )

    # ------------------------------------------------- store sale & refund

    @app.post("/sales", status_code=201)
    def register_sale(body: SaleIn, svc: Svc) -> Any:
        view, created = svc.sales.register_sale(
            sale_no=body.sale_no,
            location_id=body.location_id,
            items=[item.model_dump() for item in body.items],
            actual_amount_cents=body.actual_amount_cents,
            actor=body.actor,
        )
        return JSONResponse(status_code=201 if created else 200, content=view)

    @app.get("/sales")
    def list_sales(svc: Svc) -> list[dict]:
        return svc.sales.list_sales()

    @app.get("/sales/{sale_no}")
    def get_sale(sale_no: str, svc: Svc) -> dict:
        return svc.sales.get_sale(sale_no)

    @app.post("/sales/{sale_no}/refunds", status_code=201)
    def refund_sale(sale_no: str, body: RefundIn, svc: Svc) -> Any:
        view, created = svc.sales.refund_sale(
            sale_no=sale_no,
            refund_no=body.refund_no,
            location_id=body.location_id,
            items=[item.model_dump() for item in body.items],
            actor=body.actor,
        )
        return JSONResponse(status_code=201 if created else 200, content=view)

    @app.get("/sales/{sale_no}/refunds/{refund_no}")
    def get_refund(sale_no: str, refund_no: str, svc: Svc) -> dict:
        return svc.sales.get_refund(sale_no, refund_no)

    # ------------------------------------------------- shift scheduling (trial)

    @app.post("/tanks", status_code=201)
    def create_tank(body: TankIn, svc: Svc) -> dict:
        return svc.schedule.create_tank(
            tank_id=body.id,
            device_id=body.temperature_device_id,
            name=body.name,
            actor=body.actor,
        )

    @app.get("/tanks")
    def list_tanks(svc: Svc) -> list[dict]:
        return svc.schedule.list_tanks()

    @app.get("/tanks/{tank_id}")
    def get_tank(tank_id: str, svc: Svc) -> dict:
        return svc.schedule.get_tank(tank_id)

    @app.post("/shifts", status_code=201)
    def create_shift(body: ShiftIn, svc: Svc) -> dict:
        return svc.schedule.create_shift(
            starts_at=body.starts_at,
            ends_at=body.ends_at,
            tank_ids=body.tank_ids,
            actor=body.actor,
        )

    @app.get("/shifts")
    def list_shifts(svc: Svc) -> list[dict]:
        return svc.schedule.list_shifts()

    @app.get("/shifts/{shift_id}")
    def get_shift(shift_id: str, svc: Svc) -> dict:
        return svc.schedule.shift_view(shift_id)

    @app.post("/trial-orders", status_code=201)
    def create_trial_order(body: TrialOrderIn, svc: Svc) -> dict:
        return svc.schedule.create_trial_order(
            order_no=body.order_no,
            material_lot=body.material_lot,
            qc_profile_id=body.qc_profile_id,
            allowed_tank_ids=body.allowed_tank_ids,
            earliest_start=body.earliest_start,
            latest_finish=body.latest_finish,
            duration_seconds=body.duration_seconds,
            actor=body.actor,
        )

    @app.get("/trial-orders")
    def list_trial_orders(svc: Svc) -> list[dict]:
        return svc.schedule.list_trial_orders()

    @app.get("/trial-orders/{order_no}")
    def get_trial_order(order_no: str, svc: Svc) -> dict:
        return svc.schedule.get_trial_order(order_no)

    @app.post("/trial-orders/{order_no}/start", status_code=201)
    def start_trial_order(order_no: str, body: TrialOrderStartIn, svc: Svc) -> Any:
        view, created = svc.schedule.start_trial_order(
            order_no=order_no,
            confirmation_token=body.confirmation_token,
            actor=body.actor,
        )
        return JSONResponse(status_code=201 if created else 200, content=view)

    @app.post("/maintenance", status_code=201)
    def register_maintenance(body: MaintenanceIn, svc: Svc) -> dict:
        return svc.schedule.register_maintenance(
            shift_id=body.shift_id,
            tank_id=body.tank_id,
            starts_at=body.starts_at,
            ends_at=body.ends_at,
            note=body.note,
            actor=body.actor,
        )

    @app.get("/maintenance")
    def list_maintenance(
        svc: Svc, shift_id: Annotated[str | None, Query()] = None
    ) -> list[dict]:
        return svc.schedule.list_maintenance(shift_id=shift_id)

    return app


app = create_app()

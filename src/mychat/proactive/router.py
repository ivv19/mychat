"""Proactive settings/jobs/deliveries API surface."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request

from mychat.proactive.schemas import (
    ProactiveDueInput,
    ProactiveJobCreate,
    ProactiveJobUpdate,
    ProactiveSettingsUpdate,
)
from mychat.proactive.scheduler import (
    DeliveryClaim,
    ProactiveScheduler,
)
from mychat.proactive.service import ProactiveService
from mychat.tools.service import ToolExecutionResult

router = APIRouter(prefix="/v1", tags=["proactive"])


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC).isoformat()
    return value.astimezone(UTC).isoformat()


def _settings_payload(item: object) -> dict[str, object]:
    return {
        "enabled": item.enabled,
        "timezone": item.timezone,
        "quiet_start_minutes": item.quiet_start_minutes,
        "quiet_end_minutes": item.quiet_end_minutes,
        "daily_max": item.daily_max,
    }


def _job_tool_request(item: object) -> dict[str, object] | None:
    if item.tool_request_name is None:
        return None
    try:
        arguments = json.loads(item.tool_request_arguments_json or "{}")
    except (TypeError, ValueError):
        arguments = {}
    return {"name": item.tool_request_name, "arguments": arguments}


def _job_payload(item: object) -> dict[str, object]:
    return {
        "id": str(item.id),
        "type": item.type,
        "title": item.title,
        "content": item.content,
        "enabled": item.enabled,
        "user_confirmed": item.user_confirmed,
        "confirmed_at": _iso(item.confirmed_at),
        "timezone": item.timezone,
        "next_run_at": _iso(item.next_run_at),
        "recurrence_seconds": item.recurrence_seconds,
        "tool_request": _job_tool_request(item),
        "created_at": _iso(item.created_at),
        "updated_at": _iso(item.updated_at),
    }


def _delivery_payload(item: object) -> dict[str, object]:
    return {
        "id": str(item.id),
        "job_id": str(item.job_id),
        "run_key": item.run_key,
        "local_date": item.local_date.isoformat(),
        "daily_slot": item.daily_slot,
        "state": item.state,
        "claimed_at": _iso(item.claimed_at),
        "delivered_at": _iso(item.delivered_at),
        "error_category": item.error_category,
    }


def _tool_execution_payload(
    result: ToolExecutionResult,
) -> dict[str, object]:
    if result.executed:
        return {"executed": True, "result": result.result}
    assert result.approval_id is not None
    return {
        "executed": False,
        "approval": {
            "id": str(result.approval_id),
            "state": result.state,
            "result_code": result.result_code,
        },
    }


def _claim_payload(claim: DeliveryClaim) -> dict[str, object]:
    return {
        "delivery_id": str(claim.delivery_id),
        "job_id": str(claim.job_id),
        "title": claim.title,
        "content": claim.content,
        "local_date": claim.local_date.isoformat(),
        "scheduled_at": (
            _iso(claim.scheduled_at) if claim.scheduled_at is not None else None
        ),
        "tool_request": (
            {
                "name": claim.tool_request.name,
                "arguments": claim.tool_request.arguments,
            }
            if claim.tool_request is not None
            else None
        ),
        "tool_execution": (
            _tool_execution_payload(claim.tool_execution)
            if claim.tool_execution is not None
            else None
        ),
    }


def _service(request: Request) -> ProactiveService:
    return request.app.state.proactive_service


def _scheduler(request: Request) -> ProactiveScheduler:
    return request.app.state.proactive_scheduler


@router.get("/proactive/settings")
async def get_settings(request: Request) -> dict[str, object]:
    return _settings_payload(await _service(request).get_settings())


@router.put("/proactive/settings")
async def put_settings(
    data: ProactiveSettingsUpdate,
    request: Request,
) -> dict[str, object]:
    return _settings_payload(await _service(request).update_settings(data))


@router.post("/proactive/jobs", status_code=201)
async def create_job(
    data: ProactiveJobCreate,
    request: Request,
) -> dict[str, object]:
    return _job_payload(await _service(request).create_job(data))


@router.get("/proactive/jobs")
async def list_jobs(request: Request) -> dict[str, object]:
    items = await _service(request).list_jobs()
    return {"object": "list", "data": [_job_payload(item) for item in items]}


@router.get("/proactive/jobs/{job_id}")
async def get_job(
    job_id: UUID,
    request: Request,
) -> dict[str, object]:
    item = await _service(request).get_job(job_id)
    return _job_payload(item)


@router.patch("/proactive/jobs/{job_id}")
async def patch_job(
    job_id: UUID,
    data: ProactiveJobUpdate,
    request: Request,
) -> dict[str, object]:
    item = await _service(request).update_job(job_id, data)
    return _job_payload(item)


@router.delete("/proactive/jobs/{job_id}", status_code=204)
async def delete_job(
    job_id: UUID,
    request: Request,
) -> None:
    await _service(request).delete_job(job_id)
    return None


@router.post("/proactive/jobs/{job_id}/confirm")
async def confirm_job(
    job_id: UUID,
    request: Request,
) -> dict[str, object]:
    item = await _service(request).confirm_job(job_id)
    return _job_payload(item)


@router.post("/proactive/due")
async def due(
    data: ProactiveDueInput,
    request: Request,
) -> dict[str, object]:
    claims = await _scheduler(request).due(at=data.at)
    return {
        "object": "list",
        "data": [_claim_payload(claim) for claim in claims],
    }


@router.post("/proactive/deliveries/{delivery_id}/ack")
async def ack_delivery(
    delivery_id: UUID,
    request: Request,
) -> dict[str, object]:
    item = await _service(request).ack(delivery_id)
    return _delivery_payload(item)

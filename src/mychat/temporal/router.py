"""HTTP routes for temporal source events."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.db import get_session
from mychat.temporal.models import TemporalEvent
from mychat.temporal.schemas import EventCreate
from mychat.temporal.service import TemporalService, as_utc

router = APIRouter(prefix="/v1/events", tags=["events"])


def serialize_event(event: TemporalEvent) -> dict[str, object]:
    return {
        "id": str(event.id),
        "canonical_key": event.canonical_key,
        "value": event.value,
        "occurred_at": as_utc(event.occurred_at),
        "timezone": event.timezone,
        "confidence": event.confidence,
        "status": event.status,
        "valid_from": as_utc(event.valid_from),
        "valid_to": as_utc(event.valid_to),
        "supersedes_id": str(event.supersedes_id) if event.supersedes_id else None,
        "conflicts_with_id": str(event.conflicts_with_id) if event.conflicts_with_id else None,
    }


@router.post("", status_code=201)
async def record_event(data: EventCreate, session: AsyncSession = Depends(get_session)) -> dict[str, object]:
    return serialize_event(await TemporalService(session).record(data))


@router.get("/{key}")
async def current_event(key: str, session: AsyncSession = Depends(get_session)) -> dict[str, object]:
    event = await TemporalService(session).current(key)
    if event is None:
        raise HTTPException(status_code=404, detail="event not found")
    return serialize_event(event)


@router.get("/{key}/history")
async def event_history(key: str, session: AsyncSession = Depends(get_session)) -> list[dict[str, object]]:
    return [serialize_event(event) for event in await TemporalService(session).history(key)]


@router.post("/{event_id}/accept")
async def accept_event(event_id: UUID, session: AsyncSession = Depends(get_session)) -> dict[str, object]:
    return serialize_event(await TemporalService(session).accept(event_id))

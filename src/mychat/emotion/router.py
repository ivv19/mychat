"""HTTP routes for bounded emotional state."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.db import get_session
from mychat.emotion.schemas import EmotionApplyInput, EmotionResetInput
from mychat.emotion.service import EmotionService, EmotionView

router = APIRouter(prefix="/v1/emotion", tags=["emotion"])


def serialize_view(view: EmotionView) -> dict[str, object]:
    return {
        "coordinates": view.coordinates,
        "snapshot_id": str(view.snapshot_id) if view.snapshot_id else None,
        "trigger_ref": view.trigger_ref,
        "occurred_at": view.occurred_at,
        "decayed_at": view.decayed_at,
        "baseline": view.baseline,
        "half_life_seconds": view.half_life_seconds,
    }


@router.get("")
async def get_emotion(
    at: datetime,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    return serialize_view(await EmotionService(session).get(at))


@router.post("/apply", status_code=201)
async def apply_emotion(
    data: EmotionApplyInput,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    service = EmotionService(session)
    await service.apply(
        data.deltas.model_dump(exclude_none=True),
        trigger_ref=data.trigger_ref,
        at=data.at,
    )
    return serialize_view(await service.get(data.at))


@router.post("/reset", status_code=201)
async def reset_emotion(
    data: EmotionResetInput,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    service = EmotionService(session)
    await service.reset(trigger_ref=data.trigger_ref, at=data.at)
    return serialize_view(await service.get(data.at))


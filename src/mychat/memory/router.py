"""HTTP boundary for memory and profile operations."""
from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import func, select
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.chat.models import ChatMessage
from mychat.db import get_session
from mychat.memory.heat import heat_expression, heat_tier
from mychat.memory.models import Memory, ProfileItem
from mychat.memory.schemas import HeatTier, MemoryCreate, MemoryKind, MemoryStatus, MemoryTier
from mychat.memory.service import MemoryService, ProfileService
from mychat.temporal.service import as_utc

router = APIRouter(prefix="/v1", tags=["memory"])


def _memory(item: Memory) -> dict:
    return {
        "id": str(item.id),
        "conversation_id": item.conversation_id,
        "kind": item.kind,
        "tier": item.tier,
        "heat_tier": heat_tier(item, datetime.now(UTC)),
        "recall_count": item.recall_count,
        "last_recalled_at": as_utc(item.last_recalled_at),
        "content": item.content,
        "normalized_content": item.normalized_content,
        "source_message_id": item.source_message_id,
        "evidence": item.evidence,
        "confidence": item.confidence,
        "status": item.status,
        "privacy": item.privacy,
        "valid_from": as_utc(item.valid_from),
        "valid_to": as_utc(item.valid_to),
        "supersedes_id": str(item.supersedes_id) if item.supersedes_id else None,
        "is_revision": item.is_revision,
        "profile_key": item.profile_key,
        "profile_value": item.profile_value,
        "created_at": as_utc(item.created_at),
        "updated_at": as_utc(item.updated_at),
    }


def _profile(item: ProfileItem) -> dict:
    return {"id": str(item.id), "key": item.key, "value": item.value, "version": item.version, "is_current": item.is_current, "locked": item.locked, "confidence": item.confidence, "source_memory_id": str(item.source_memory_id) if item.source_memory_id else None, "valid_from": item.valid_from, "valid_to": item.valid_to, "created_at": item.created_at, "updated_at": item.updated_at}


class ReviseInput(BaseModel): content: str = Field(min_length=1)
class ProfileInput(BaseModel): value: object; confidence: float = Field(ge=0, le=1); locked: bool = False
class LockInput(BaseModel): locked: bool


class MemorySource(BaseModel):
    message_id: UUID
    content: str
    client_at: datetime


@router.post("/memories", status_code=201)
async def create_memory(data: MemoryCreate, session: AsyncSession = Depends(get_session), request: Request = None) -> dict:
    return _memory(await MemoryService(session, embedding_provider=getattr(request.app.state, "embedding_provider", None) if request else None).create(data))

@router.get("/memories/export")
async def export_memories(session: AsyncSession = Depends(get_session)) -> list[dict]:
    return [_memory(item) for item in await MemoryService(session).export()]

@router.get("/memories")
async def list_memories(
    request: Request,
    query: str | None = None,
    kind: MemoryKind | None = None,
    status: MemoryStatus | None = None,
    tier: MemoryTier | None = None,
    heat_tier: HeatTier | None = None,
    cloud_safe: bool = True,
    session: AsyncSession = Depends(get_session),
) -> list[dict]:
    service = MemoryService(session, embedding_provider=getattr(request.app.state, "embedding_provider", None))
    filters = dict(kind=kind, status=status, tier=tier, heat_tier=heat_tier, cloud_safe=cloud_safe)
    items = await service.recall(query, **filters) if query is not None else await service.list(**filters)
    return [_memory(item) for item in items]


class LibraryFilter(BaseModel):
    search: str = Field("", max_length=256)
    kind: MemoryKind | None = None
    status: MemoryStatus | None = None
    tier: MemoryTier | None = None
    heat: HeatTier | None = None
    cloud_safe: bool = True
    offset: int = Field(0, ge=0)
    limit: int = Field(30, ge=1, le=100)


# Keep personal search strings out of request URLs and access logs.
@router.post("/memories/browse")
async def browse_memories(
    data: LibraryFilter,
    response: Response,
    session: AsyncSession = Depends(get_session),
) -> dict:
    """Browse literal matches without triggering semantic lookup or recording usage."""
    response.headers["Cache-Control"] = "no-store"
    now = datetime.now(UTC)
    filters = MemoryService._filters(
        kind=data.kind, status=data.status, tier=data.tier,
        heat_tier=None, cloud_safe=data.cloud_safe, now=now,
    )
    if data.search.strip():
        filters.append(Memory.content.icontains(data.search.strip(), autoescape=True))
    temperature = heat_expression(now)
    counts = {"hot": 0, "warm": 0, "cold": 0}
    total = 0
    for state, level, count in await session.execute(
        select(Memory.status, temperature, func.count()).where(*filters)
        .group_by(Memory.status, temperature)
    ):
        total += count
        if state == "confirmed":
            counts[level] = count
    if data.heat:
        filters.extend([Memory.status == "confirmed", temperature == data.heat])
    rows = await session.scalars(
        select(Memory).where(*filters)
        .order_by(Memory.created_at.desc(), Memory.id.desc()).offset(data.offset).limit(data.limit)
    )
    return {"items": [_memory(row) for row in rows], "total": total, "counts": counts}


@router.get("/memories/{memory_id}/source")
async def memory_source(
    memory_id: UUID,
    response: Response,
    session: AsyncSession = Depends(get_session),
) -> MemorySource:
    no_cache = {"Cache-Control": "no-store"}
    missing = HTTPException(404, "memory source not found", headers=no_cache)
    memory = await session.get(Memory, memory_id)
    if not memory or not memory.source_message_id or not memory.conversation_id:
        raise missing
    try:
        message_id = UUID(memory.source_message_id)
    except ValueError as exc:
        raise missing from exc
    message = await session.get(ChatMessage, message_id)
    if (
        not message
        or str(message.conversation_id) != memory.conversation_id
        or message.role != "user"
        or message.content is None
    ):
        raise missing
    response.headers.update(no_cache)
    return MemorySource(
        message_id=message.id,
        content=message.content,
        client_at=message.client_at.replace(tzinfo=UTC) if message.client_at.tzinfo is None else message.client_at,
    )

@router.post("/memories/{memory_id}/confirm")
async def confirm_memory(memory_id: UUID, session: AsyncSession = Depends(get_session), request: Request = None) -> dict:
    return _memory(await MemoryService(session, embedding_provider=getattr(request.app.state, "embedding_provider", None) if request else None).confirm(memory_id))

@router.post("/memories/{memory_id}/revise", status_code=201)
async def revise_memory(memory_id: UUID, data: ReviseInput, session: AsyncSession = Depends(get_session)) -> dict:
    return _memory(await MemoryService(session).revise(memory_id, content=data.content))

@router.post("/memories/{memory_id}/archive")
async def archive_memory(memory_id: UUID, session: AsyncSession = Depends(get_session)) -> dict:
    return _memory(await MemoryService(session).archive(memory_id))

@router.delete("/memories/{memory_id}", status_code=204)
async def delete_memory(memory_id: UUID, session: AsyncSession = Depends(get_session)) -> Response:
    await MemoryService(session).delete(memory_id); return Response(status_code=204)

@router.get("/profile")
async def current_profile(session: AsyncSession = Depends(get_session)) -> list[dict]:
    return [_profile(item) for item in await ProfileService(session).current()]

@router.get("/profile/{key}/history")
async def profile_history(key: str, session: AsyncSession = Depends(get_session)) -> list[dict]:
    return [_profile(item) for item in await ProfileService(session).history(key)]

@router.put("/profile/{key}")
async def set_profile(key: str, data: ProfileInput, session: AsyncSession = Depends(get_session)) -> dict:
    return _profile(await ProfileService(session).set_item(key, data.value, confidence=data.confidence, locked=data.locked, actor="user"))

@router.post("/profile/{key}/lock")
async def lock_profile(key: str, data: LockInput, session: AsyncSession = Depends(get_session)) -> dict:
    service = ProfileService(session)
    current = next((item for item in await service.current() if item.key == key), None)
    if not current:
        raise HTTPException(status_code=404, detail="profile item not found")
    return _profile(await service.set_item(key, current.value, confidence=current.confidence, locked=data.locked, actor="user", source_memory_id=current.source_memory_id))

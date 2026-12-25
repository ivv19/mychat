"""HTTP surface for growth settings, knowledge items, shares, and events."""

from __future__ import annotations

import base64
import binascii
from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import select

from mychat.documents import extract_text
from mychat.growth.engine import GrowthEngine
from mychat.growth.models import (
    GrowthEvent,
    KnowledgeDocument,
    KnowledgeItem,
    KnowledgeShare,
)
from mychat.growth.schemas import (
    GrowthSettingsUpdate,
    KnowledgeDocumentUpload,
)
from mychat.growth.service import GrowthService

router = APIRouter(prefix="/v1/growth", tags=["growth"])
knowledge_router = APIRouter(prefix="/v1/knowledge", tags=["knowledge"])


def _engine(request: Request) -> GrowthEngine:
    return request.app.state.growth_engine


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC).isoformat()
    return value.astimezone(UTC).isoformat()


def _settings_payload(item: object) -> dict[str, object]:
    return {
        "persona_evolution_enabled": item.persona_evolution_enabled,
        "persona_auto_activate": item.persona_auto_activate,
        "learning_enabled": item.learning_enabled,
        "learning_fetch_enabled": item.learning_fetch_enabled,
        "learning_daily_item_cap": item.learning_daily_item_cap,
        "knowledge_share_daily_max": item.knowledge_share_daily_max,
        "knowledge_retention_days": item.knowledge_retention_days,
        "knowledge_max_active_items": item.knowledge_max_active_items,
        "last_persona_growth_date": (
            item.last_persona_growth_date.isoformat()
            if item.last_persona_growth_date is not None
            else None
        ),
        "last_learning_date": (
            item.last_learning_date.isoformat()
            if item.last_learning_date is not None
            else None
        ),
    }


def _event_payload(item: GrowthEvent) -> dict[str, object]:
    return {
        "id": str(item.id),
        "kind": item.kind,
        "content": item.content,
        "detail": item.detail,
        "prompt_tokens": item.prompt_tokens,
        "completion_tokens": item.completion_tokens,
        "total_tokens": item.total_tokens,
        "local_date": (
            item.local_date.isoformat() if item.local_date is not None else None
        ),
        "created_at": _iso(item.created_at),
    }


def _item_payload(item: KnowledgeItem) -> dict[str, object]:
    return {
        "id": str(item.id),
        "title": item.title,
        "content": item.content,
        "source": item.source,
        "source_kind": item.source_kind,
        "source_url": item.source_url,
        "tags": item.tags or [],
        "interest_score": item.interest_score,
        "moral_pass": item.moral_pass,
        "status": item.status,
        "share_count": item.share_count,
        "last_shared_at": _iso(item.last_shared_at),
        "created_at": _iso(item.created_at),
    }


def _share_payload(item: KnowledgeShare) -> dict[str, object]:
    return {
        "id": str(item.id),
        "item_id": str(item.item_id),
        "content": item.content,
        "total_tokens": item.total_tokens,
        "local_date": (
            item.local_date.isoformat() if item.local_date is not None else None
        ),
        "created_at": _iso(item.created_at),
    }


def _document_payload(item: KnowledgeDocument) -> dict[str, object]:
    return {
        "id": str(item.id),
        "title": item.title,
        "file_name": item.file_name,
        "source_kind": item.source_kind,
        "tags": item.tags or [],
        "text_length": len(item.full_text or ""),
        "created_at": _iso(item.created_at),
    }


@router.get("/settings")
async def get_settings(request: Request) -> dict[str, object]:
    return _settings_payload(await _engine(request).load_settings())


@router.put("/settings")
async def put_settings(
    data: GrowthSettingsUpdate,
    request: Request,
) -> dict[str, object]:
    return _settings_payload(await _engine(request).update_settings(data))


@router.get("/events")
async def list_events(
    request: Request,
    limit: int = 50,
) -> dict[str, object]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
        raise HTTPException(status_code=422, detail="limit must be 1..500")
    async with request.app.state.database.session() as session:
        items = list(
            (
                await session.scalars(
                    select(GrowthEvent)
                    .order_by(GrowthEvent.created_at.desc(), GrowthEvent.id.desc())
                    .limit(limit)
                )
            ).all()
        )
    return {"object": "list", "data": [_event_payload(item) for item in items]}


@router.post("/persona/run", status_code=200)
async def run_persona(request: Request) -> dict[str, object]:
    event = await _engine(request).run_persona_now()
    if event is None:
        return {"ran": False, "event": None}
    return {"ran": True, "event": _event_payload(event)}


@router.post("/learning/run", status_code=200)
async def run_learning(request: Request) -> dict[str, object]:
    event = await _engine(request).run_learning_now()
    if event is None:
        return {"ran": False, "event": None}
    return {"ran": True, "event": _event_payload(event)}


@knowledge_router.get("/items")
async def list_items(
    request: Request,
    limit: int = 50,
    status: str = "active",
) -> dict[str, object]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
        raise HTTPException(status_code=422, detail="limit must be 1..500")
    async with request.app.state.database.session() as session:
        items = await GrowthService(session).list_items(limit=limit, status=status)
    return {"object": "list", "data": [_item_payload(item) for item in items]}


@knowledge_router.get("/stats")
async def item_stats(request: Request) -> dict[str, object]:
    async with request.app.state.database.session() as session:
        stats = await GrowthService(session).item_stats()
    return stats


@knowledge_router.post("/items/{item_id}/archive", status_code=200)
async def archive_item(item_id: UUID, request: Request) -> dict[str, object]:
    async with request.app.state.database.session() as session:
        item = await GrowthService(session).archive_item(item_id)
        await session.commit()
        if item is None:
            raise HTTPException(status_code=404, detail="knowledge item not found")
        return _item_payload(item)


@knowledge_router.post("/documents", status_code=201)
async def upload_document(
    data: KnowledgeDocumentUpload,
    request: Request,
) -> dict[str, object]:
    """Upload a document, store it, and distill it into knowledge entries."""
    settings = request.app.state.settings
    try:
        raw = base64.b64decode("".join(data.data_base64.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail="附件编码无效") from exc
    if not raw:
        raise HTTPException(status_code=422, detail="附件内容为空")
    if len(raw) > settings.attachment_max_bytes:
        raise HTTPException(status_code=422, detail="附件超过大小上限")
    try:
        text = extract_text(
            data=raw,
            name=data.file_name,
            mime_type=data.mime_type,
            max_chars=settings.attachment_max_text_chars,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not text:
        raise HTTPException(
            status_code=422,
            detail="无法从该文件提取文字（扫描件请截图后走图片通道）",
        )
    title = (data.title or "").strip()
    if not title:
        stem = data.file_name.rsplit(".", 1)[0].strip()
        title = stem[:200] or data.file_name[:200]
    async with request.app.state.database.session() as session:
        service = GrowthService(session)
        document = await service.create_document(
            title=title,
            file_name=data.file_name,
            full_text=text,
            tags=data.tags,
        )
        items = await _engine(request).knowledge_runner.distill_document(
            session, document
        )
        await session.commit()
    return {
        "document": _document_payload(document),
        "items": [_item_payload(item) for item in items],
        "distilled": len(items),
    }


@knowledge_router.get("/documents")
async def list_documents(
    request: Request,
    limit: int = 50,
) -> dict[str, object]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
        raise HTTPException(status_code=422, detail="limit must be 1..500")
    async with request.app.state.database.session() as session:
        documents = await GrowthService(session).list_documents(limit=limit)
    return {
        "object": "list",
        "data": [_document_payload(item) for item in documents],
    }


@knowledge_router.get("/documents/{document_id}")
async def get_document(document_id: UUID, request: Request) -> dict[str, object]:
    """Return one document including its full extracted text."""
    async with request.app.state.database.session() as session:
        document = await session.get(KnowledgeDocument, document_id)
        if document is None or document.deleted_at is not None:
            raise HTTPException(status_code=404, detail="document not found")
        payload = _document_payload(document)
        payload["full_text"] = document.full_text
        return payload


@knowledge_router.delete("/documents/{document_id}", status_code=200)
async def delete_document(document_id: UUID, request: Request) -> dict[str, object]:
    async with request.app.state.database.session() as session:
        document = await GrowthService(session).delete_document(document_id)
        await session.commit()
        if document is None:
            raise HTTPException(status_code=404, detail="document not found")
        return {"deleted": True, "id": str(document.id)}


@knowledge_router.get("/shares")
async def list_shares(
    request: Request,
    limit: int = 50,
) -> dict[str, object]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
        raise HTTPException(status_code=422, detail="limit must be 1..500")
    async with request.app.state.database.session() as session:
        shares = await GrowthService(session).list_shares(limit=limit)
    return {"object": "list", "data": [_share_payload(item) for item in shares]}

"""Database access for growth settings, knowledge items, shares, and events."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.growth.models import (
    GrowthEvent,
    GrowthSettings,
    KnowledgeDocument,
    KnowledgeItem,
    KnowledgeShare,
)
from mychat.growth.schemas import GrowthSettingsUpdate
from mychat.providers.types import ProviderUsage


def as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class GrowthService:
    """Read/write helpers shared by the growth engines and HTTP surface."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def load_settings(self) -> GrowthSettings:
        settings = await self.session.get(GrowthSettings, 1)
        if settings is None:
            settings = GrowthSettings(id=1)
            self.session.add(settings)
            await self.session.flush()
        return settings

    async def update_settings(self, data: GrowthSettingsUpdate) -> GrowthSettings:
        settings = await self.load_settings()
        settings.persona_evolution_enabled = data.persona_evolution_enabled
        settings.persona_auto_activate = data.persona_auto_activate
        settings.learning_enabled = data.learning_enabled
        settings.learning_fetch_enabled = data.learning_fetch_enabled
        settings.learning_daily_item_cap = data.learning_daily_item_cap
        if data.knowledge_share_daily_max is not None:
            settings.knowledge_share_daily_max = data.knowledge_share_daily_max
        settings.knowledge_retention_days = data.knowledge_retention_days
        settings.knowledge_max_active_items = data.knowledge_max_active_items
        await self.session.flush()
        return settings

    async def record_event(
        self,
        *,
        kind: str,
        content: str | None = None,
        detail: dict | None = None,
        usage: ProviderUsage | None = None,
        local_date: date | None = None,
    ) -> GrowthEvent:
        event = GrowthEvent(
            kind=kind,
            content=content,
            detail=detail,
            local_date=local_date,
        )
        if usage is not None:
            event.prompt_tokens = (
                usage.cache_hit_input_tokens + usage.cache_miss_input_tokens
            )
            event.completion_tokens = usage.completion_tokens
            event.total_tokens = usage.total_tokens
        self.session.add(event)
        await self.session.flush()
        return event

    async def list_items(
        self, *, limit: int = 50, status: str = "active"
    ) -> list[KnowledgeItem]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be 1..500")
        statement = select(KnowledgeItem)
        if status in {"active", "archived"}:
            statement = statement.where(KnowledgeItem.status == status)
        rows = (
            await self.session.scalars(
                statement.order_by(
                    KnowledgeItem.interest_score.desc(),
                    KnowledgeItem.created_at.desc(),
                ).limit(limit)
            )
        ).all()
        return list(rows)

    async def item_stats(self) -> dict[str, object]:
        active = int(
            await self.session.scalar(
                select(func.count())
                .select_from(KnowledgeItem)
                .where(KnowledgeItem.status == "active")
            )
            or 0
        )
        archived = int(
            await self.session.scalar(
                select(func.count())
                .select_from(KnowledgeItem)
                .where(KnowledgeItem.status == "archived")
            )
            or 0
        )
        total_tokens = int(
            await self.session.scalar(
                select(
                    func.coalesce(func.sum(KnowledgeShare.total_tokens), 0)
                ).select_from(KnowledgeShare)
            )
            or 0
        )
        shares = int(
            await self.session.scalar(
                select(func.count()).select_from(KnowledgeShare)
            )
            or 0
        )
        return {
            "active_items": active,
            "archived_items": archived,
            "shares": shares,
            "share_tokens": total_tokens,
        }

    async def archive_item(self, item_id: UUID) -> KnowledgeItem | None:
        item = await self.session.get(KnowledgeItem, item_id)
        if item is None:
            return None
        item.status = "archived"
        await self.session.flush()
        return item

    async def list_shares(self, *, limit: int = 50) -> list[KnowledgeShare]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be 1..500")
        return list(
            (
                await self.session.scalars(
                    select(KnowledgeShare)
                    .order_by(KnowledgeShare.created_at.desc())
                    .limit(limit)
                )
            ).all()
        )

    async def existing_titles(self, limit: int = 10) -> list[str]:
        rows = (
            await self.session.scalars(
                select(KnowledgeItem.title)
                .where(KnowledgeItem.status == "active")
                .order_by(KnowledgeItem.created_at.desc())
                .limit(limit)
            )
        ).all()
        return [str(row) for row in rows]

    async def recall(self, limit: int = 8) -> list[KnowledgeItem]:
        rows = (
            await self.session.scalars(
                select(KnowledgeItem)
                .where(KnowledgeItem.status == "active")
                .order_by(
                    KnowledgeItem.interest_score.desc(),
                    KnowledgeItem.created_at.desc(),
                )
                .limit(limit)
            )
        ).all()
        return list(rows)

    # ------------------------------------------------------- documents

    async def create_document(
        self,
        *,
        title: str,
        file_name: str,
        full_text: str,
        tags: list[str] | None = None,
    ) -> KnowledgeDocument:
        document = KnowledgeDocument(
            title=title.strip()[:200],
            file_name=file_name.strip()[:255],
            full_text=full_text,
            tags=tags or [],
        )
        self.session.add(document)
        await self.session.flush()
        return document

    async def list_documents(self, *, limit: int = 50) -> list[KnowledgeDocument]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be 1..500")
        return list(
            (
                await self.session.scalars(
                    select(KnowledgeDocument)
                    .where(KnowledgeDocument.deleted_at.is_(None))
                    .order_by(KnowledgeDocument.created_at.desc())
                    .limit(limit)
                )
            ).all()
        )

    async def delete_document(
        self, document_id: UUID
    ) -> KnowledgeDocument | None:
        document = await self.session.get(KnowledgeDocument, document_id)
        if document is None or document.deleted_at is not None:
            return None
        document.deleted_at = datetime.now(UTC)
        # Archive the distilled entries that trace back to this document.
        rows = list(
            (
                await self.session.scalars(
                    select(KnowledgeItem).where(
                        KnowledgeItem.source_document_id == document_id,
                        KnowledgeItem.status == "active",
                    )
                )
            ).all()
        )
        for item in rows:
            item.status = "archived"
        await self.session.flush()
        return document

    async def recall_documents(
        self, *, query: str, limit: int = 2, max_chars: int = 4000
    ) -> list[dict[str, str]]:
        """Keyword-match uploaded documents for deep, trace-back answers."""
        folded = (query or "").casefold()
        tokens: set[str] = set()
        for word in re.findall(r"[a-z0-9]+", folded):
            if len(word) > 1:
                tokens.add(word)
        for run in re.findall(r"[\u4e00-\u9fff]+", folded):
            tokens.update(run[i : i + 2] for i in range(len(run) - 1))
        if not tokens:
            return []
        documents = await self.list_documents(limit=500)
        scored: list[tuple[int, KnowledgeDocument]] = []
        for document in documents:
            haystack = f"{document.title}\n{document.full_text}".casefold()
            score = sum(1 for token in tokens if token in haystack)
            if score > 0:
                scored.append((score, document))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        results: list[dict[str, str]] = []
        for _, document in scored[:limit]:
            results.append(
                {
                    "id": str(document.id),
                    "title": document.title,
                    "text": document.full_text[:max_chars],
                }
            )
        return results

    async def cleanup(
        self,
        *,
        retention_days: int,
        max_active_items: int,
        now: datetime,
    ) -> tuple[int, int]:
        """Archive stale low-value items, then trim the active set to a cap."""
        stale_cutoff = now - timedelta(days=retention_days)
        rows = list(
            (
                await self.session.scalars(
                    select(KnowledgeItem).where(
                        KnowledgeItem.status == "active",
                        KnowledgeItem.created_at < stale_cutoff,
                        KnowledgeItem.interest_score < 0.4,
                        KnowledgeItem.share_count == 0,
                    )
                )
            ).all()
        )
        stale_archived = 0
        for item in rows:
            item.status = "archived"
            stale_archived += 1
        active = list(
            (
                await self.session.scalars(
                    select(KnowledgeItem)
                    .where(KnowledgeItem.status == "active")
                    .order_by(
                        KnowledgeItem.interest_score.asc(),
                        KnowledgeItem.created_at.asc(),
                    )
                )
            ).all()
        )
        overflow = len(active) - max_active_items
        trimmed = 0
        for item in active:
            if trimmed >= overflow:
                break
            if item.share_count > 0:
                continue
            item.status = "archived"
            trimmed += 1
        return stale_archived, trimmed

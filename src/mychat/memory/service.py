"""Business rules for durable memories and versioned profile projections."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from datetime import UTC, datetime
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import case, delete, or_, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.memory.embedding import EmbeddingProvider
from mychat.memory.heat import heat_expression
from mychat.memory.models import Memory, MemoryEmbedding, ProfileItem
from mychat.memory.retrieval import MAX_CANDIDATES, RecallQuery
from mychat.memory.vector_search import semantic_matches
from mychat.memory.schemas import (
    RESPONSE_STYLE_KEY,
    RESPONSE_STYLE_LABELS,
    HeatTier,
    MemoryCreate,
    MemoryKind,
    MemoryStatus,
    MemoryTier,
    Privacy,
    SupportStyle,
)
from mychat.temporal.schemas import EventCreate
from mychat.temporal.service import TemporalService

# Conversation-compression summaries are injected via the early-summary
# prompt path, not via recall; excluding them here keeps recall from wasting
# slots on verbatim transcript blobs.
COMPRESSED_SUMMARY_PREFIX = "早期对话摘要"


def _now() -> datetime: return datetime.now(UTC)
def _normalize(content: str) -> str: return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", content).casefold()).strip()
def _timestamp(value: datetime | None) -> float:
    if value is None:
        return float("-inf")
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC).timestamp()
    return value.astimezone(UTC).timestamp()

PROFILE_ADVISORY_LOCK = "SELECT pg_advisory_xact_lock(hashtext(:key))"

def _current_profile_statement(key: str, *, for_update: bool):
    statement = select(ProfileItem).where(ProfileItem.key == key, ProfileItem.is_current.is_(True))
    return statement.with_for_update() if for_update else statement


class ProfileService:
    def __init__(self, session: AsyncSession) -> None: self.session = session

    async def current(self) -> list[ProfileItem]:
        active_response_source = select(Memory.id).where(
            Memory.id == ProfileItem.source_memory_id,
            Memory.status == "confirmed",
            Memory.valid_to.is_(None),
        ).exists()
        statement = (
            select(ProfileItem)
            .where(
                ProfileItem.is_current.is_(True),
                or_(ProfileItem.key != RESPONSE_STYLE_KEY, active_response_source),
            )
            .order_by(ProfileItem.key)
        )
        return list((await self.session.scalars(statement)).all())

    async def history(self, key: str) -> list[ProfileItem]:
        return list((await self.session.scalars(select(ProfileItem).where(ProfileItem.key == key).order_by(ProfileItem.version))).all())
    async def set_item(self, key: str, value: object, *, confidence: float, locked: bool, actor: str, source_memory_id: UUID | None = None) -> ProfileItem:
        dialect = self.session.bind.dialect.name if self.session.bind else ""
        if dialect == "postgresql":
            await self.session.execute(text(PROFILE_ADVISORY_LOCK), {"key": key})
        statement = _current_profile_statement(key, for_update=dialect == "postgresql")
        current = await self.session.scalar(statement)
        if current and current.locked and actor != "user":
            raise HTTPException(status_code=409, detail="profile field is locked")
        now = _now()
        version = 1
        if current:
            current.is_current, current.valid_to = False, now
            version = current.version + 1
        item = ProfileItem(key=key, value=value, version=version, is_current=True, locked=locked, confidence=confidence, source_memory_id=source_memory_id, valid_from=now)
        self.session.add(item)
        await self.session.flush()
        return item


class MemoryService:
    def __init__(
        self,
        session: AsyncSession,
        *,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.session = session
        self.embedding_provider = embedding_provider

    async def propose_response_style(
        self,
        *,
        style: SupportStyle,
        privacy: Privacy,
        conversation_id: UUID,
        source_message_id: UUID,
    ) -> Memory:
        scope = "仅本机" if privacy == "private_local" else "允许云端"
        return await self.create(
            MemoryCreate(
                kind="preference",
                tier="long",
                content=f"我的默认回复偏好：{RESPONSE_STYLE_LABELS[style]}（{scope}）",
                confidence=1,
                privacy=privacy,
                conversation_id=str(conversation_id),
                source_message_id=str(source_message_id),
                evidence=[{"kind": "explicit_response_preference", "message_id": str(source_message_id)}],
                profile_key=RESPONSE_STYLE_KEY,
                profile_value=style,
            )
        )

    async def active_response_style(self, *, cloud_safe: bool) -> Memory | None:
        statement = (
            select(Memory)
            .join(ProfileItem, ProfileItem.source_memory_id == Memory.id)
            .where(
                ProfileItem.key == RESPONSE_STYLE_KEY,
                ProfileItem.is_current.is_(True),
                Memory.profile_key == RESPONSE_STYLE_KEY,
                Memory.kind == "preference",
                Memory.status == "confirmed",
                Memory.valid_to.is_(None),
            )
        )
        if cloud_safe:
            statement = statement.where(Memory.privacy == "cloud")
        return await self.session.scalar(statement)

    async def create(self, data: MemoryCreate, *, auto_confirm: bool = False) -> Memory:
        if data.profile_key == RESPONSE_STYLE_KEY:
            auto_confirm = False
            normalized = f"{RESPONSE_STYLE_KEY}:{data.profile_value}:{data.privacy}"
        else:
            normalized = _normalize(data.content)
        existing = await self._active(data.kind, normalized)
        if existing is not None:
            return await self._confirm_existing(existing, auto_confirm)
        memory = Memory(**data.model_dump(), normalized_content=normalized)
        if auto_confirm:
            memory.status = "confirmed"
            memory.valid_from = memory.valid_from or _now()
        # With sqlite3 legacy transaction control a first SAVEPOINT can be
        # outermost, committing the insert on RELEASE even if the batch fails.
        if self.session.bind and self.session.bind.dialect.name == "sqlite":
            connection = await self.session.connection()
            raw = await connection.get_raw_connection()
            if not raw.driver_connection.in_transaction:
                await connection.exec_driver_sql("BEGIN")
        try:
            async with self.session.begin_nested():
                self.session.add(memory)
                await self.session.flush()
        except IntegrityError:
            existing = await self._active(data.kind, normalized)
            if existing is not None:
                return await self._confirm_existing(existing, auto_confirm)
            raise
        if auto_confirm:
            await self._activate_profile_and_outbox(memory)
            await self._store_embedding(memory)
        return memory

    async def _confirm_existing(
        self, memory: Memory, auto_confirm: bool
    ) -> Memory:
        """Promote a duplicate to confirmed when the caller asked for it."""
        if (
            auto_confirm and memory.status == "proposed" and not memory.is_revision
            and memory.profile_key != RESPONSE_STYLE_KEY
        ):
            memory.status = "confirmed"
            memory.valid_from = memory.valid_from or _now()
            await self._activate_profile_and_outbox(memory)
            await self._store_embedding(memory)
            await self.session.flush()
        return memory
    async def store_auto(self, data: MemoryCreate, *, timezone: str) -> Memory:
        """Auto-store a local proposal as confirmed truth plus a time fact."""
        memory = await self.create(data, auto_confirm=True)
        if memory.status != "confirmed":
            return memory
        await TemporalService(self.session).record(
            EventCreate(
                # One timeline fact per memory: keying on the kind alone would
                # make unrelated facts of the same kind supersede each other.
                canonical_key=f"memory:{memory.id}",
                value=memory.content,
                occurred_at=_now(),
                timezone=timezone,
                confidence=memory.confidence,
            )
        )
        return memory
    async def _activate_profile_and_outbox(self, memory: Memory) -> None:
        if memory.profile_key:
            await ProfileService(self.session).set_item(memory.profile_key, memory.profile_value if memory.profile_value is not None else memory.content, confidence=memory.confidence, locked=False, actor="projection", source_memory_id=memory.id)
        if memory.profile_key == RESPONSE_STYLE_KEY:
            await self.session.execute(
                update(Memory)
                .where(
                    Memory.profile_key == RESPONSE_STYLE_KEY,
                    Memory.id != memory.id,
                    Memory.status == "confirmed",
                )
                .values(status="superseded", valid_to=_now())
            )
            return
        from mychat.memory.graph import GraphOutboxService
        await GraphOutboxService(self.session).enqueue(memory.id)
    async def _active(self, kind: str, normalized_content: str) -> Memory | None:
        return await self.session.scalar(select(Memory).where(Memory.kind == kind, Memory.normalized_content == normalized_content, Memory.status.in_(("proposed", "confirmed"))))
    async def get(self, memory_id: UUID) -> Memory:
        memory = await self.session.get(Memory, memory_id)
        if not memory: raise HTTPException(status_code=404, detail="memory not found")
        return memory
    async def confirm(self, memory_id: UUID) -> Memory:
        memory = await self.get(memory_id)
        if memory.status == "confirmed":
            return memory
        if memory.status != "proposed":
            raise HTTPException(status_code=409, detail="这条记忆已停用，无法再次确认。")
        memory.status, memory.valid_from = "confirmed", memory.valid_from or _now()
        await self._activate_profile_and_outbox(memory)
        await self._store_embedding(memory)
        await self.session.flush()
        return memory

    async def _store_embedding(self, memory: Memory) -> None:
        """Persist one semantic embedding for a confirmed memory.

        Failures here must never break memory creation/confirmation: if the
        embedding model is unavailable or the schema is not yet migrated,
        recall simply falls back to the lexical scorer.
        """
        if (
            self.embedding_provider is None
            or memory.profile_key == RESPONSE_STYLE_KEY
            or memory.privacy == "private_local"
            or memory.kind == "boundary"
        ):
            return
        try:
            model, vectors = await self.embedding_provider.embed_with_model([memory.content])
            if not vectors or not vectors[0]:
                return
            vector = [float(value) for value in vectors[0]]
            existing = await self.session.scalar(
                select(MemoryEmbedding).where(
                    MemoryEmbedding.memory_id == memory.id
                )
            )
            if existing is not None:
                existing.embedding = vector
                existing.model = model
                existing.dim = len(vector)
            else:
                self.session.add(
                    MemoryEmbedding(
                        memory_id=memory.id,
                        embedding=vector,
                        model=model,
                        dim=len(vector),
                    )
                )
            await self.session.flush()
        except Exception:
            # Embedding is an enhancement only; a failure (missing table,
            # unreachable model) must never fail the memory write.
            return

    async def record_usage(
        self, memory_ids: Iterable[UUID | str], *, now: datetime | None = None
    ) -> None:
        """Once per successful response, in the same transaction as its snapshot."""
        ids = {value if isinstance(value, UUID) else UUID(value) for value in memory_ids}
        if not ids:
            return
        at = now or _now()
        statement = (
            update(Memory)
            .where(
                Memory.id.in_(ids),
                Memory.status == "confirmed",
                Memory.valid_to.is_(None),
                or_(Memory.valid_from.is_(None), Memory.valid_from <= at),
            )
            .values(
                recall_count=Memory.recall_count + 1,
                last_recalled_at=case(
                    (Memory.last_recalled_at > at, Memory.last_recalled_at), else_=at
                ),
                updated_at=Memory.updated_at,
            )
            .returning(Memory)
            .execution_options(populate_existing=True, synchronize_session=False)
        )
        (await self.session.scalars(statement)).all()

    @staticmethod
    def _filters(
        *, kind: MemoryKind | None, status: MemoryStatus | None, tier: MemoryTier | None,
        heat_tier: HeatTier | None, cloud_safe: bool, now: datetime,
    ):
        filters = []
        if cloud_safe:
            filters.extend([Memory.privacy == "cloud", Memory.kind != "boundary"])
        if kind:
            filters.append(Memory.kind == kind)
        if status:
            filters.append(Memory.status == status)
        if tier:
            filters.append(Memory.tier == tier)
        if heat_tier:
            filters.append(heat_expression(now) == heat_tier)
        return filters

    async def recall(
        self, query: str, limit: int = 8, cloud_safe: bool = True, *,
        kind: MemoryKind | None = None, status: MemoryStatus | None = None,
        tier: MemoryTier | None = None, heat_tier: HeatTier | None = None,
        trace: dict[UUID, str] | None = None,
    ) -> list[Memory]:
        if trace is not None:
            trace.clear()
        parsed = RecallQuery.parse(_normalize(query))
        if not parsed.terms or status not in (None, "confirmed"):
            return []
        now = _now()
        filters = self._filters(
            kind=kind, status="confirmed", tier=tier, heat_tier=heat_tier, cloud_safe=cloud_safe, now=now
        )
        filters.extend([
            Memory.valid_to.is_(None),
            or_(Memory.valid_from.is_(None), Memory.valid_from <= now),
            Memory.content.not_like(f"{COMPRESSED_SUMMARY_PREFIX}%"),
            or_(Memory.profile_key.is_(None), Memory.profile_key != RESPONSE_STYLE_KEY),
        ])
        provider = self.embedding_provider
        # Hash collisions are not evidence of semantic similarity. When the configured
        # model is missing or fails, require a lexical match.
        items = (await self.session.scalars(parsed.candidates(filters))).all()
        matches = []
        if provider and provider.enabled and cloud_safe and await self.session.scalar(
            select(Memory.id).join(MemoryEmbedding, MemoryEmbedding.memory_id == Memory.id)
            .where(*filters, MemoryEmbedding.model == provider.model).limit(1)
        ):
            model, vectors = await provider.embed_with_model([query])
            if vectors and vectors[0] and model == provider.model and model != "hashing":
                matches = await semantic_matches(self.session, filters, model, vectors[0])
        similarities = {key: score for score, key in matches if score >= 0.60}
        lead = None
        if len(matches) > 1 and matches[0][0] - matches[1][0] >= 0.10:
            lead = matches[0][1]
        if similarities:
            lexical = [item for item in items if item.id not in similarities]
            extra = (await self.session.scalars(
                select(Memory).where(*filters, Memory.id.in_(similarities))
            )).all()
            items = [*lexical[:MAX_CANDIDATES - len(extra)], *extra]
        scores = []
        for item in items:
            score, reason = parsed.score_and_reason(
                item, now, similarities.get(item.id, 0.0), clear_lead=item.id == lead
            )
            if reason:
                scores.append((score, item, reason))
        scores.sort(key=lambda pair: (
            -pair[0], -pair[1].confidence, -_timestamp(pair[1].created_at), str(pair[1].id)
        ))
        # Do not fill the remaining prompt slots with weak overlaps when a
        # clear match stands out. Tied relevant results remain eligible.
        threshold = 0.65 * scores[0][0] if scores else 0.0
        selected = [row for row in scores if row[0] >= threshold][:max(1, min(limit, 8))]
        if trace is not None:
            trace.update((item.id, reason) for _, item, reason in selected)
        return [item for _, item, _ in selected]

    async def list(
        self, *, kind: MemoryKind | None = None, status: MemoryStatus | None = None,
        tier: MemoryTier | None = None, heat_tier: HeatTier | None = None,
        cloud_safe: bool = True,
    ) -> list[Memory]:
        filters = self._filters(
            kind=kind, status=status, tier=tier, heat_tier=heat_tier, cloud_safe=cloud_safe, now=_now()
        )
        statement = select(Memory).where(*filters).order_by(Memory.created_at, Memory.id)
        return list((await self.session.scalars(statement)).all())

    async def revise(self, memory_id: UUID, *, content: str) -> Memory:
        previous = await self.get(memory_id)
        if previous.profile_key == RESPONSE_STYLE_KEY:
            raise HTTPException(status_code=422, detail="choose a new response preference in chat")
        normalized = _normalize(content)
        if not normalized or normalized == previous.normalized_content:
            raise HTTPException(status_code=422, detail="请填写有变化的记忆内容。")
        if await self._active(previous.kind, normalized):
            raise HTTPException(status_code=409, detail="已有相同记忆，请在记忆库中查看。")
        changed = await self.session.scalar(
            update(Memory)
            .where(Memory.id == memory_id, Memory.status.in_(("confirmed", "proposed")))
            .values(status="superseded", valid_to=_now())
            .returning(Memory.id)
        )
        if changed is None:
            raise HTTPException(status_code=409, detail="这条记忆已停用，请刷新后重试。")
        evidence = list(previous.evidence)
        if {"kind": "user_revision"} not in evidence:
            evidence.append({"kind": "user_revision"})
        replacement = Memory(
            conversation_id=previous.conversation_id, kind=previous.kind, tier=previous.tier,
            content=content, normalized_content=normalized, source_message_id=previous.source_message_id,
            evidence=evidence, confidence=previous.confidence, status="proposed",
            privacy=previous.privacy, supersedes_id=previous.id, profile_key=previous.profile_key,
            profile_value=previous.profile_value,
        )
        self.session.add(replacement)
        await self.session.flush()
        return replacement
    async def archive(self, memory_id: UUID) -> Memory:
        memory = await self.get(memory_id); memory.status = "archived"; await self.session.flush(); return memory
    async def delete(self, memory_id: UUID) -> None:
        memory = await self.get(memory_id)
        # Also preserve provenance for revisions created before the marker existed.
        versions = await self.session.scalars(select(Memory).where(Memory.supersedes_id == memory_id))
        for version in versions:
            if {"kind": "user_revision"} not in version.evidence:
                version.evidence = [*version.evidence, {"kind": "user_revision"}]
            version.supersedes_id = None
        # Desktop SQLite connections may have ON DELETE CASCADE disabled.
        await self.session.execute(delete(MemoryEmbedding).where(MemoryEmbedding.memory_id == memory_id))
        await self.session.delete(memory)
        await self.session.flush()
    async def export(self) -> list[Memory]: return list((await self.session.scalars(select(Memory).order_by(Memory.created_at, Memory.id))).all())

"""Durable source-referential outbox for optional graph projection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Uuid,
    and_,
    func,
    or_,
    select,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from mychat.db import Base

GraphOperation = Literal["upsert_episode", "delete_episode"]
GraphState = Literal["pending", "processing", "completed", "failed"]
VALID_OPERATIONS = frozenset({"upsert_episode", "delete_episode"})
VALID_STATES = frozenset({"pending", "processing", "completed", "failed"})

# A worker that crashed after claiming (state='processing') but before a
# terminal mark would otherwise leave its rows orphaned forever; reclaim rows
# stuck in processing for longer than this window on the next claim pass.
PROCESSING_STALE_SECONDS = 3600


class GraphIndexPort(Protocol):
    """Future adapter boundary; never receives memory body or provider secrets."""

    async def project(self, *, memory_id: UUID, operation: GraphOperation) -> None: ...


class GraphOutbox(Base):
    """A unique projection request for a source memory and operation."""

    __tablename__ = "graph_outbox"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "operation IN ('upsert_episode', 'delete_episode')",
            name="ck_graph_outbox_operation",
        ),
        CheckConstraint(
            "state IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_graph_outbox_state",
        ),
        CheckConstraint("attempts >= 0", name="ck_graph_outbox_attempts"),
        Index("uq_graph_outbox_memory_operation", "memory_id", "operation", unique=True),
        Index("ix_graph_outbox_claim", "state", "available_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    memory_id: Mapped[UUID] = mapped_column(
        ForeignKey("memories.id", ondelete="CASCADE"), nullable=False
    )
    operation: Mapped[str] = mapped_column(String, nullable=False)
    state: Mapped[str] = mapped_column(String, nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(String, nullable=True)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class GraphOutboxService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    @staticmethod
    def validate_operation(operation: str) -> GraphOperation:
        if operation not in VALID_OPERATIONS:
            raise ValueError("unsupported graph operation")
        return operation  # type: ignore[return-value]

    @staticmethod
    def validate_state(state: str) -> GraphState:
        if state not in VALID_STATES:
            raise ValueError("unsupported graph outbox state")
        return state  # type: ignore[return-value]

    @staticmethod
    def pending_statement(limit: int, at: datetime | None = None):
        if not 1 <= limit <= 100:
            raise ValueError("outbox limit must be between 1 and 100")
        available_at = at or datetime.now(UTC)
        if available_at.tzinfo is None or available_at.utcoffset() is None:
            raise ValueError("outbox time must be timezone-aware")
        available_utc = available_at.astimezone(UTC)
        stale_processing_before = available_utc - timedelta(
            seconds=PROCESSING_STALE_SECONDS
        )
        return (
            select(GraphOutbox)
            .where(
                or_(
                    and_(
                        GraphOutbox.state == "pending",
                        GraphOutbox.available_at <= available_utc,
                    ),
                    and_(
                        GraphOutbox.state == "processing",
                        GraphOutbox.updated_at < stale_processing_before,
                    ),
                )
            )
            .order_by(GraphOutbox.available_at, GraphOutbox.id)
            .limit(limit)
        )

    @classmethod
    def claim_statement(cls, limit: int, at: datetime | None = None):
        return cls.pending_statement(limit, at).with_for_update(skip_locked=True)

    async def enqueue(self, memory_id: UUID, operation: str = "upsert_episode") -> GraphOutbox:
        checked_operation = self.validate_operation(operation)
        existing = await self.session.scalar(
            select(GraphOutbox).where(
                GraphOutbox.memory_id == memory_id,
                GraphOutbox.operation == checked_operation,
            )
        )
        if existing is not None:
            return existing
        row = GraphOutbox(memory_id=memory_id, operation=checked_operation, state="pending")
        try:
            async with self.session.begin_nested():
                self.session.add(row)
                await self.session.flush()
        except IntegrityError:
            existing = await self.session.scalar(
                select(GraphOutbox).where(
                    GraphOutbox.memory_id == memory_id,
                    GraphOutbox.operation == checked_operation,
                )
            )
            if existing is not None:
                return existing
            raise
        return row

    async def list_pending(
        self, *, at: datetime | None = None, limit: int = 100
    ) -> list[GraphOutbox]:
        statement = self.pending_statement(limit, at)
        return list((await self.session.scalars(statement)).all())

    async def claim_pending(
        self, limit: int = 10, *, at: datetime | None = None
    ) -> list[GraphOutbox]:
        rows = list((await self.session.scalars(self.claim_statement(limit, at))).all())
        for row in rows:
            row.state = "processing"
            row.attempts += 1
        await self.session.flush()
        return rows

    async def mark_success(self, row: GraphOutbox) -> GraphOutbox:
        self._require_processing(row)
        row.state = "completed"
        row.last_error = None
        await self.session.flush()
        return row

    async def fail(self, row: GraphOutbox, error: Exception) -> GraphOutbox:
        self._require_processing(row)
        _ = error  # Exception details deliberately never cross the privacy boundary.
        row.state = "failed"
        row.last_error = "graph projection failed"
        await self.session.flush()
        return row

    async def requeue(self, row: GraphOutbox, *, available_at: datetime) -> GraphOutbox:
        if row.state != "failed":
            raise ValueError("only failed graph work can be requeued")
        if available_at.tzinfo is None or available_at.utcoffset() is None:
            raise ValueError("available_at must be timezone-aware")
        row.state = "pending"
        row.available_at = available_at.astimezone(UTC)
        row.last_error = None
        await self.session.flush()
        return row

    @staticmethod
    def _require_processing(row: GraphOutbox) -> None:
        if row.state != "processing":
            raise ValueError("graph work must be processing")

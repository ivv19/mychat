"""Persistent records for memories and projected profile fields."""
from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Uuid, UniqueConstraint, func, text
from sqlalchemy.orm import Mapped, mapped_column

from mychat.db import Base


class Memory(Base):
    __tablename__ = "memories"

    @property
    def is_revision(self) -> bool:
        # The predecessor FK may be cleared when its owner deletes that version.
        return self.supersedes_id is not None or {"kind": "user_revision"} in (self.evidence or [])

    __table_args__ = (
        Index("uq_active_memory_kind_content", "kind", "normalized_content", unique=True, sqlite_where=text("status IN ('proposed', 'confirmed')"), postgresql_where=text("status IN ('proposed', 'confirmed')")),
        Index("ix_memory_recall", "status", "last_recalled_at"),
        CheckConstraint("tier IN ('long', 'medium', 'short')", name="ck_memory_tier"),
    )
    __mapper_args__ = {"eager_defaults": True}
    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    conversation_id: Mapped[str | None] = mapped_column(String, nullable=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    tier: Mapped[str] = mapped_column(String(8), nullable=False, default="medium", server_default="medium")
    recall_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    last_recalled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    content: Mapped[str] = mapped_column(String, nullable=False)
    normalized_content: Mapped[str] = mapped_column(String, nullable=False)
    source_message_id: Mapped[str | None] = mapped_column(String, nullable=True)
    evidence: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    status: Mapped[str] = mapped_column(String, nullable=False, default="proposed")
    privacy: Mapped[str] = mapped_column(String, nullable=False, default="cloud")
    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    supersedes_id: Mapped[UUID | None] = mapped_column(ForeignKey("memories.id", ondelete="SET NULL"), nullable=True)
    profile_key: Mapped[str | None] = mapped_column(String, nullable=True)
    profile_value: Mapped[object | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class MemoryEmbedding(Base):
    __tablename__ = "memory_embeddings"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        Index("uq_memory_embedding_memory", "memory_id", unique=True),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    memory_id: Mapped[UUID] = mapped_column(
        ForeignKey("memories.id", ondelete="CASCADE"), nullable=False
    )
    embedding: Mapped[list] = mapped_column(JSON, nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    dim: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )


class ProfileItem(Base):
    __tablename__ = "profile_items"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (UniqueConstraint("key", "version", name="uq_profile_key_version"),)
    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    key: Mapped[str] = mapped_column(String, nullable=False)
    value: Mapped[object] = mapped_column(JSON, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    locked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    source_memory_id: Mapped[UUID | None] = mapped_column(ForeignKey("memories.id", ondelete="SET NULL"), nullable=True)
    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

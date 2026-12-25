"""Growth tables: settings, events, AI knowledge items, and share records."""

from __future__ import annotations

from datetime import date, datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    Uuid,
    false,
    func,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column

from mychat.db import Base


class GrowthSettings(Base):
    """Singleton knobs for persona micro-evolution and daily self-learning."""

    __tablename__ = "growth_settings"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_growth_settings_singleton"),
        CheckConstraint(
            "learning_daily_item_cap >= 1 AND learning_daily_item_cap <= 20",
            name="ck_growth_settings_item_cap",
        ),
        CheckConstraint(
            "knowledge_share_daily_max >= 0 AND knowledge_share_daily_max <= 5",
            name="ck_growth_settings_share_max",
        ),
        CheckConstraint(
            "knowledge_retention_days >= 30 AND knowledge_retention_days <= 3650",
            name="ck_growth_settings_retention",
        ),
        CheckConstraint(
            "knowledge_max_active_items >= 50 AND knowledge_max_active_items <= 5000",
            name="ck_growth_settings_max_items",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    persona_evolution_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    persona_auto_activate: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    learning_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    learning_fetch_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    learning_daily_item_cap: Mapped[int] = mapped_column(
        Integer, nullable=False, default=5, server_default="5"
    )
    knowledge_share_daily_max: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default="1"
    )
    knowledge_retention_days: Mapped[int] = mapped_column(
        Integer, nullable=False, default=120, server_default="120"
    )
    knowledge_max_active_items: Mapped[int] = mapped_column(
        Integer, nullable=False, default=500, server_default="500"
    )
    last_persona_growth_date: Mapped[date | None] = mapped_column(
        Date, nullable=True
    )
    last_learning_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class GrowthEvent(Base):
    """One persona-growth, learning-run, or cleanup record with token usage."""

    __tablename__ = "growth_events"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "kind IN ('persona_growth', 'persona_error', 'learning_run', "
            "'learning_error', 'knowledge_cleanup')",
            name="ck_growth_event_kind",
        ),
        CheckConstraint(
            "prompt_tokens >= 0 AND completion_tokens >= 0 AND total_tokens >= 0",
            name="ck_growth_event_tokens_nonnegative",
        ),
        Index("ix_growth_events_created_kind", "created_at", "kind"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str | None] = mapped_column(String, nullable=True)
    detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    prompt_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    completion_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    total_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    local_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class KnowledgeItem(Base):
    """One piece of knowledge the AI chose to keep for itself."""

    __tablename__ = "knowledge_items"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "length(trim(title)) > 0", name="ck_knowledge_title_nonblank"
        ),
        CheckConstraint(
            "interest_score >= 0 AND interest_score <= 1",
            name="ck_knowledge_interest_score",
        ),
        CheckConstraint(
            "status IN ('active', 'archived')", name="ck_knowledge_status"
        ),
        CheckConstraint(
            "source IN ('model', 'web', 'conversation')",
            name="ck_knowledge_source",
        ),
        CheckConstraint(
            "source_kind IN ('model', 'web', 'wechat', 'podcast', 'file')",
            name="ck_knowledge_source_kind",
        ),
        CheckConstraint(
            "share_count >= 0", name="ck_knowledge_share_count"
        ),
        Index("ix_knowledge_status_interest", "status", "interest_score"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(String(24), nullable=False)
    source_kind: Mapped[str] = mapped_column(
        String(16), nullable=False, default="model", server_default="model"
    )
    source_document_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), nullable=True
    )
    source_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    tags: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    interest_score: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.5, server_default="0.5"
    )
    moral_pass: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="active", server_default="active"
    )
    share_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    last_shared_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class KnowledgeDocument(Base):
    """A user-uploaded document distilled into the AI's knowledge base."""

    __tablename__ = "knowledge_documents"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "length(trim(title)) > 0", name="ck_knowledge_doc_title"
        ),
        Index("ix_knowledge_documents_created", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_kind: Mapped[str] = mapped_column(
        String(16), nullable=False, default="file", server_default="file"
    )
    full_text: Mapped[str] = mapped_column(Text, nullable=False)
    tags: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class KnowledgeShare(Base):
    """One time the AI shared something it learned (audit + daily cap)."""

    __tablename__ = "knowledge_shares"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "prompt_tokens >= 0 AND completion_tokens >= 0 AND total_tokens >= 0",
            name="ck_knowledge_share_tokens_nonnegative",
        ),
        Index("ix_knowledge_shares_local_date", "local_date"),
        Index("ix_knowledge_shares_item", "item_id"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    item_id: Mapped[UUID] = mapped_column(
        ForeignKey("knowledge_items.id", ondelete="CASCADE"),
        nullable=False,
    )
    content: Mapped[str | None] = mapped_column(String, nullable=True)
    prompt_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    completion_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    total_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    local_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

"""Authoritative, version-preserving temporal events."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Index, JSON, String, Uuid, func, text
from sqlalchemy.orm import Mapped, mapped_column

from mychat.db import Base


class TemporalEvent(Base):
    """One observed value for a canonical temporal fact."""

    __tablename__ = "temporal_events"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "length(trim(canonical_key)) > 0",
            name="ck_temporal_event_canonical_key_nonblank",
        ),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_temporal_event_confidence",
        ),
        CheckConstraint(
            "status IN ('accepted', 'revised', 'needs_clarification')",
            name="ck_temporal_event_status",
        ),
        Index(
            "ix_current_temporal_event",
            "canonical_key",
            unique=True,
            sqlite_where=text("valid_to IS NULL AND status IN ('accepted', 'revised')"),
            postgresql_where=text("valid_to IS NULL AND status IN ('accepted', 'revised')"),
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    canonical_key: Mapped[str] = mapped_column(String, nullable=False)
    value: Mapped[object] = mapped_column(JSON, nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    timezone: Mapped[str] = mapped_column(String, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False)
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    supersedes_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("temporal_events.id", ondelete="SET NULL"), nullable=True
    )
    conflicts_with_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("temporal_events.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

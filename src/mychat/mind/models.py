"""Database mappings for legacy heartbeat records and retention preferences."""

from __future__ import annotations

from datetime import date, datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    String,
    Uuid,
    false,
    func,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column

from mychat.db import Base


class MindSettings(Base):
    """Legacy tuning values, including short and medium memory retention."""

    __tablename__ = "mind_settings"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_mind_settings_singleton"),
        CheckConstraint(
            "longing_threshold >= 0 AND longing_threshold <= 1",
            name="ck_mind_settings_threshold",
        ),
        CheckConstraint(
            "heartbeat_seconds >= 15 AND heartbeat_seconds <= 3600",
            name="ck_mind_settings_heartbeat",
        ),
        CheckConstraint(
            "quiet_start_minutes >= 0 AND quiet_start_minutes <= 1439",
            name="ck_mind_settings_quiet_start",
        ),
        CheckConstraint(
            "quiet_end_minutes >= 0 AND quiet_end_minutes <= 1439",
            name="ck_mind_settings_quiet_end",
        ),
        CheckConstraint(
            "daily_max >= 1 AND daily_max <= 5",
            name="ck_mind_settings_daily_max",
        ),
        CheckConstraint(
            "short_tier_ttl_days >= 1 AND medium_tier_ttl_days >= 7",
            name="ck_mind_settings_ttl_order",
        ),
        CheckConstraint(
            "last_release_strength >= 0 AND last_release_strength <= 1",
            name="ck_mind_settings_release_strength",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    active_push_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    longing_threshold: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.65, server_default="0.65"
    )
    heartbeat_seconds: Mapped[int] = mapped_column(
        Integer, nullable=False, default=60, server_default="60"
    )
    quiet_start_minutes: Mapped[int] = mapped_column(
        Integer, nullable=False, default=23 * 60, server_default="1380"
    )
    quiet_end_minutes: Mapped[int] = mapped_column(
        Integer, nullable=False, default=8 * 60, server_default="480"
    )
    daily_max: Mapped[int] = mapped_column(
        Integer, nullable=False, default=2, server_default="2"
    )
    short_tier_ttl_days: Mapped[int] = mapped_column(
        Integer, nullable=False, default=7, server_default="7"
    )
    medium_tier_ttl_days: Mapped[int] = mapped_column(
        Integer, nullable=False, default=90, server_default="90"
    )
    last_release_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_release_strength: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0, server_default="0"
    )
    # When we last applied the sudden-leave curiosity/fear emotion nudge; used
    # to apply it at most once per unpredicted-absence episode.
    last_curiosity_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    dream_pending: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    last_cleanup_date: Mapped[date | None] = mapped_column(
        Date, nullable=True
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


class MindEvent(Base):
    """One heartbeat, proactive push, cleanup, or resonance record."""

    __tablename__ = "mind_events"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "kind IN ('heartbeat', 'proactive_message', 'memory_cleanup', "
            "'release')",
            name="ck_mind_event_kind",
        ),
        CheckConstraint(
            "prompt_tokens >= 0 AND completion_tokens >= 0 AND total_tokens >= 0",
            name="ck_mind_event_tokens_nonnegative",
        ),
        Index("ix_mind_events_created_kind", "created_at", "kind"),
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
    displayed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

"""Durable proactive settings, jobs, and idempotent deliveries."""

from __future__ import annotations

from datetime import date, datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from mychat.db import Base


class ProactiveSettings(Base):
    __tablename__ = "proactive_settings"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_proactive_settings_singleton"),
        CheckConstraint(
            "quiet_start_minutes >= 0 AND quiet_start_minutes <= 1439",
            name="ck_proactive_settings_quiet_start",
        ),
        CheckConstraint(
            "quiet_end_minutes >= 0 AND quiet_end_minutes <= 1439",
            name="ck_proactive_settings_quiet_end",
        ),
        CheckConstraint(
            "daily_max >= 1 AND daily_max <= 3",
            name="ck_proactive_settings_daily_max",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    timezone: Mapped[str] = mapped_column(String(100), nullable=False)
    quiet_start_minutes: Mapped[int] = mapped_column(
        Integer, nullable=False, default=23 * 60
    )
    quiet_end_minutes: Mapped[int] = mapped_column(
        Integer, nullable=False, default=8 * 60
    )
    daily_max: Mapped[int] = mapped_column(
        Integer, nullable=False, default=3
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


class ProactiveJob(Base):
    __tablename__ = "proactive_jobs"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "type IN ('reminder', 'project_followup')",
            name="ck_proactive_job_type",
        ),
        CheckConstraint(
            "length(trim(content)) > 0",
            name="ck_proactive_job_content_nonblank",
        ),
        CheckConstraint(
            "recurrence_seconds IS NULL OR recurrence_seconds > 0",
            name="ck_proactive_job_recurrence",
        ),
        CheckConstraint(
            "user_confirmed OR confirmed_at IS NULL",
            name="ck_proactive_job_confirmation",
        ),
        Index(
            "ix_proactive_jobs_next_run_enabled",
            "next_run_at",
            "enabled",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    type: Mapped[str] = mapped_column(String(24), nullable=False)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    user_confirmed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    confirmed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    timezone: Mapped[str] = mapped_column(String(100), nullable=False)
    next_run_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    recurrence_seconds: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    tool_request_name: Mapped[str | None] = mapped_column(
        String(64), nullable=True
    )
    tool_request_arguments_json: Mapped[str | None] = mapped_column(
        Text, nullable=True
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


class ProactiveDelivery(Base):
    __tablename__ = "proactive_deliveries"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "state IN ('claimed', 'delivered', 'failed', 'skipped')",
            name="ck_proactive_delivery_state",
        ),
        CheckConstraint(
            "daily_slot >= 1 AND daily_slot <= 3",
            name="ck_proactive_delivery_daily_slot",
        ),
        CheckConstraint(
            "length(trim(run_key)) > 0",
            name="ck_proactive_delivery_run_key_nonblank",
        ),
        CheckConstraint(
            "state != 'delivered' OR delivered_at IS NOT NULL",
            name="ck_proactive_delivery_delivered_timestamp",
        ),
        UniqueConstraint("run_key", name="uq_proactive_delivery_run_key"),
        UniqueConstraint(
            "local_date",
            "daily_slot",
            name="uq_proactive_delivery_date_slot",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    job_id: Mapped[UUID] = mapped_column(
        ForeignKey("proactive_jobs.id", ondelete="CASCADE"), nullable=False
    )
    run_key: Mapped[str] = mapped_column(String(128), nullable=False)
    local_date: Mapped[date] = mapped_column(Date, nullable=False)
    daily_slot: Mapped[int] = mapped_column(Integer, nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    claimed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    delivered_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    error_category: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

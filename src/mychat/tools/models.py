"""Durable one-shot tool approval rows with at-most-once execution state."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from mychat.db import Base

TOOL_APPROVAL_TTL_MINUTES = 15


class ToolApproval(Base):
    __tablename__ = "tool_approvals"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "declared_risk IN ('write', 'external', 'destructive')",
            name="ck_tool_approval_risk",
        ),
        CheckConstraint(
            "state IN "
            "('pending', 'executing', 'consumed', 'rejected', 'expired', 'failed')",
            name="ck_tool_approval_state",
        ),
        CheckConstraint(
            "request_origin IN ('user', 'proactive', 'internal')",
            name="ck_tool_approval_origin",
        ),
        CheckConstraint(
            "expires_at > created_at",
            name="ck_tool_approval_expiry",
        ),
        CheckConstraint(
            "length(argument_digest) = 64",
            name="ck_tool_approval_argument_digest",
        ),
        CheckConstraint(
            "length(definition_digest) = 64",
            name="ck_tool_approval_definition_digest",
        ),
        CheckConstraint(
            "state != 'pending' OR (claimed_at IS NULL AND completed_at IS NULL)",
            name="ck_tool_approval_pending_unclaimed",
        ),
        CheckConstraint(
            "state != 'executing' "
            "OR (claimed_at IS NOT NULL AND completed_at IS NULL)",
            name="ck_tool_approval_executing_claimed",
        ),
        CheckConstraint(
            "state NOT IN ('consumed', 'rejected', 'expired', 'failed') "
            "OR completed_at IS NOT NULL",
            name="ck_tool_approval_terminal_completed",
        ),
        Index(
            "ix_tool_approvals_state_expiry",
            "state",
            "expires_at",
            "created_at",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    declared_risk: Mapped[str] = mapped_column(String(16), nullable=False)
    canonical_arguments_json: Mapped[str] = mapped_column(Text, nullable=False)
    argument_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    definition_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    request_origin: Mapped[str] = mapped_column(String(24), nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    claimed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    result_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_category: Mapped[str | None] = mapped_column(String(32), nullable=True)

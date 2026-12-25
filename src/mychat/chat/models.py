"""Durable local conversations, messages, usage, and budget settings."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Literal, NotRequired, TypedDict
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    Index,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    func,
    select,
)
from sqlalchemy.orm import Mapped, mapped_column

from mychat.db import Base

# Current DeepSeek requests use this conservative default. The database stores
# the concrete lease deadline without imposing a maximum, so a future provider
# with longer request windows can persist a longer lease.
RESERVATION_TTL = timedelta(minutes=30)


def _default_reservation_expiry() -> datetime:
    return datetime.now(UTC) + RESERVATION_TTL


class Conversation(Base):
    __tablename__ = "conversations"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "mode IN ('work', 'companion', 'mixed')",
            name="ck_conversation_mode",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    title: Mapped[str | None] = mapped_column(String(200), nullable=True)
    mode: Mapped[str] = mapped_column(String(24), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    compressed_until_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "role IN ('system', 'user', 'assistant', 'tool')",
            name="ck_chat_message_role",
        ),
        CheckConstraint(
            "role IN ('system', 'user') "
            "AND content IS NOT NULL "
            "AND tool_call_id IS NULL "
            "AND tool_calls IS NULL "
            "OR role = 'assistant' "
            "AND tool_call_id IS NULL "
            "AND (content IS NOT NULL OR tool_calls IS NOT NULL) "
            "OR role = 'tool' "
            "AND content IS NOT NULL "
            "AND tool_call_id IS NOT NULL "
            "AND tool_calls IS NULL",
            name="ck_chat_message_role_content",
        ),
        CheckConstraint(
            "length(trim(timezone)) > 0",
            name="ck_chat_message_timezone_nonblank",
        ),
        UniqueConstraint(
            "provider_request_id", name="uq_chat_message_provider_request_id"
        ),
        Index(
            "ix_chat_messages_conversation_client_at",
            "conversation_id",
            "client_at",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    conversation_id: Mapped[UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(24), nullable=False)
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tool_call_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    tool_calls: Mapped[list[dict[str, object]] | None] = mapped_column(
        JSON(none_as_null=True), nullable=True
    )
    client_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    timezone: Mapped[str] = mapped_column(String(100), nullable=False)
    provider_visible: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True
    )
    provider_request_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


MemoryMode = Literal["normal", "silent"]


class SilentTurnMarker(TypedDict):
    memory_mode: Literal["silent"]


class ResponseContextSnapshot(TypedDict):
    response_style: str
    response_style_source: str
    model_id: str
    trust: str
    memory_ids: list[str]
    memory_trace: NotRequired[dict[str, dict[str, str]]]
    continuity: NotRequired[str]
    memory_mode: NotRequired[Literal["silent"]]


class ChatResponseContext(Base):
    __tablename__ = "chat_response_contexts"

    message_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="CASCADE"), primary_key=True
    )
    snapshot: Mapped[ResponseContextSnapshot | SilentTurnMarker] = mapped_column(JSON, nullable=False)


def message_allows_growth():
    """Exclude silent turns before either background job takes its sample."""
    silent = select(ChatResponseContext.message_id).where(
        ChatResponseContext.message_id == ChatMessage.id,
        ChatResponseContext.snapshot["memory_mode"].as_string() == "silent",
    ).exists()
    return ChatMessage.provider_visible.is_(True) & ~silent


class UsageRecord(Base):
    __tablename__ = "usage_records"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "cache_hit_input_tokens >= 0 "
            "AND cache_miss_input_tokens >= 0 "
            "AND completion_tokens >= 0 "
            "AND reasoning_tokens >= 0 "
            "AND total_tokens >= 0",
            name="ck_usage_record_tokens_nonnegative",
        ),
        CheckConstraint(
            "reasoning_tokens <= completion_tokens",
            name="ck_usage_record_reasoning_tokens",
        ),
        CheckConstraint(
            "estimated_input_tokens >= 0 AND requested_output_tokens >= 0",
            name="ck_usage_record_estimate_nonnegative",
        ),
        CheckConstraint(
            "total_tokens = cache_hit_input_tokens "
            "+ cache_miss_input_tokens + completion_tokens",
            name="ck_usage_record_total_tokens",
        ),
        CheckConstraint(
            "cost_cny >= 0 AND reserved_cost_cny >= 0",
            name="ck_usage_record_cost_nonnegative",
        ),
        CheckConstraint(
            "usage_known OR ("
            "cache_hit_input_tokens = 0 "
            "AND cache_miss_input_tokens = 0 "
            "AND completion_tokens = 0 "
            "AND reasoning_tokens = 0 "
            "AND total_tokens = 0 "
            "AND cost_cny = 0)",
            name="ck_usage_record_unknown_has_no_actual",
        ),
        CheckConstraint(
            "status != 'succeeded' OR usage_known",
            name="ck_usage_record_succeeded_known",
        ),
        CheckConstraint(
            "status IN "
            "('reserved', 'succeeded', 'failed', 'cancelled', "
            "'rejected', 'expired')",
            name="ck_usage_record_status",
        ),
        CheckConstraint(
            "length(trim(provider_request_id)) > 0",
            name="ck_usage_record_provider_request_id_nonblank",
        ),
        CheckConstraint(
            "length(trim(provider)) > 0",
            name="ck_usage_record_provider_nonblank",
        ),
        CheckConstraint(
            "length(trim(model)) > 0",
            name="ck_usage_record_model_nonblank",
        ),
        CheckConstraint(
            "length(trim(price_table_version)) > 0",
            name="ck_usage_record_price_table_version_nonblank",
        ),
        CheckConstraint(
            "resolved_mode IN ('work', 'companion', 'mixed')",
            name="ck_usage_record_mode",
        ),
        UniqueConstraint(
            "provider_request_id", name="uq_usage_provider_request_id"
        ),
        Index(
            "ix_usage_records_created_at_status",
            "created_at",
            "status",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    conversation_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True
    )
    provider_request_id: Mapped[str] = mapped_column(
        String(128), nullable=False
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    resolved_mode: Mapped[str] = mapped_column(String(24), nullable=False)
    estimated_input_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    requested_output_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    cache_hit_input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    cache_miss_input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    reasoning_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    cost_cny: Mapped[Decimal] = mapped_column(
        Numeric(18, 9), nullable=False
    )
    reserved_cost_cny: Mapped[Decimal] = mapped_column(
        Numeric(18, 9), nullable=False, default=Decimal("0")
    )
    usage_known: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    reservation_expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_default_reservation_expiry,
    )
    price_table_version: Mapped[str] = mapped_column(
        String(64), nullable=False
    )
    price_effective_date: Mapped[date] = mapped_column(Date, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class BudgetPolicy(Base):
    __tablename__ = "budget_policies"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_budget_policy_singleton"),
        CheckConstraint(
            "soft_limit_cny >= 0 AND hard_limit_cny >= 0",
            name="ck_budget_policy_limits_nonnegative",
        ),
        CheckConstraint(
            "soft_limit_cny <= hard_limit_cny",
            name="ck_budget_policy_limit_order",
        ),
        CheckConstraint(
            "length(trim(updated_by)) > 0",
            name="ck_budget_policy_updated_by_nonblank",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    soft_limit_cny: Mapped[Decimal] = mapped_column(
        Numeric(18, 9), nullable=False, default=Decimal("50")
    )
    hard_limit_cny: Mapped[Decimal] = mapped_column(
        Numeric(18, 9), nullable=False, default=Decimal("100")
    )
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    hard_override: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    updated_by: Mapped[str] = mapped_column(String(64), nullable=False)
    override_updated_at: Mapped[datetime | None] = mapped_column(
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

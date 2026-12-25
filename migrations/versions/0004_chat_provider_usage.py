"""Create durable chat, provider usage, and budget tables.

Revision ID: 0004_chat_provider_usage
Revises: 0003_persona_emotion
Create Date: 2026-07-23
"""

from decimal import Decimal

from alembic import op
import sqlalchemy as sa


revision = "0004_chat_provider_usage"
down_revision = "0003_persona_emotion"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("title", sa.String(length=200), nullable=True),
        sa.Column("mode", sa.String(length=24), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "mode IN ('work', 'companion', 'mixed')",
            name="ck_conversation_mode",
        ),
    )

    op.create_table(
        "chat_messages",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "conversation_id",
            sa.Uuid(),
            sa.ForeignKey("conversations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "provider_request_id",
            sa.String(length=128),
            nullable=True,
        ),
        sa.Column("role", sa.String(length=24), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column(
            "client_at", sa.DateTime(timezone=True), nullable=False
        ),
        sa.Column("timezone", sa.String(length=100), nullable=False),
        sa.Column("provider_visible", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "role IN ('system', 'user', 'assistant', 'tool')",
            name="ck_chat_message_role",
        ),
        sa.CheckConstraint(
            "length(content) > 0",
            name="ck_chat_message_content_nonempty",
        ),
        sa.CheckConstraint(
            "length(trim(timezone)) > 0",
            name="ck_chat_message_timezone_nonblank",
        ),
        sa.UniqueConstraint(
            "provider_request_id",
            name="uq_chat_message_provider_request_id",
        ),
    )
    op.create_index(
        "ix_chat_messages_conversation_client_at",
        "chat_messages",
        ["conversation_id", "client_at"],
    )

    op.create_table(
        "usage_records",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "conversation_id",
            sa.Uuid(),
            sa.ForeignKey("conversations.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "provider_request_id", sa.String(length=128), nullable=False
        ),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("resolved_mode", sa.String(length=24), nullable=False),
        sa.Column(
            "estimated_input_tokens", sa.Integer(), nullable=False
        ),
        sa.Column(
            "requested_output_tokens", sa.Integer(), nullable=False
        ),
        sa.Column(
            "cache_hit_input_tokens", sa.Integer(), nullable=False
        ),
        sa.Column(
            "cache_miss_input_tokens", sa.Integer(), nullable=False
        ),
        sa.Column("completion_tokens", sa.Integer(), nullable=False),
        sa.Column("reasoning_tokens", sa.Integer(), nullable=False),
        sa.Column("total_tokens", sa.Integer(), nullable=False),
        sa.Column(
            "cost_cny", sa.Numeric(precision=18, scale=9), nullable=False
        ),
        sa.Column(
            "reserved_cost_cny",
            sa.Numeric(precision=18, scale=9),
            nullable=False,
        ),
        sa.Column(
            "usage_known",
            sa.Boolean(),
            server_default=sa.false(),
            nullable=False,
        ),
        sa.Column(
            "reservation_expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "price_table_version", sa.String(length=64), nullable=False
        ),
        sa.Column("price_effective_date", sa.Date(), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "cache_hit_input_tokens >= 0 "
            "AND cache_miss_input_tokens >= 0 "
            "AND completion_tokens >= 0 "
            "AND reasoning_tokens >= 0 "
            "AND total_tokens >= 0",
            name="ck_usage_record_tokens_nonnegative",
        ),
        sa.CheckConstraint(
            "length(trim(provider_request_id)) > 0",
            name="ck_usage_record_provider_request_id_nonblank",
        ),
        sa.CheckConstraint(
            "length(trim(provider)) > 0",
            name="ck_usage_record_provider_nonblank",
        ),
        sa.CheckConstraint(
            "length(trim(model)) > 0",
            name="ck_usage_record_model_nonblank",
        ),
        sa.CheckConstraint(
            "length(trim(price_table_version)) > 0",
            name="ck_usage_record_price_table_version_nonblank",
        ),
        sa.CheckConstraint(
            "reasoning_tokens <= completion_tokens",
            name="ck_usage_record_reasoning_tokens",
        ),
        sa.CheckConstraint(
            "estimated_input_tokens >= 0 "
            "AND requested_output_tokens >= 0",
            name="ck_usage_record_estimate_nonnegative",
        ),
        sa.CheckConstraint(
            "total_tokens = cache_hit_input_tokens "
            "+ cache_miss_input_tokens + completion_tokens",
            name="ck_usage_record_total_tokens",
        ),
        sa.CheckConstraint(
            "cost_cny >= 0 AND reserved_cost_cny >= 0",
            name="ck_usage_record_cost_nonnegative",
        ),
        sa.CheckConstraint(
            "usage_known OR ("
            "cache_hit_input_tokens = 0 "
            "AND cache_miss_input_tokens = 0 "
            "AND completion_tokens = 0 "
            "AND reasoning_tokens = 0 "
            "AND total_tokens = 0 "
            "AND cost_cny = 0)",
            name="ck_usage_record_unknown_has_no_actual",
        ),
        sa.CheckConstraint(
            "status != 'succeeded' OR usage_known",
            name="ck_usage_record_succeeded_known",
        ),
        sa.CheckConstraint(
            "status IN "
            "('reserved', 'succeeded', 'failed', 'cancelled', "
            "'rejected', 'expired')",
            name="ck_usage_record_status",
        ),
        sa.CheckConstraint(
            "resolved_mode IN ('work', 'companion', 'mixed')",
            name="ck_usage_record_mode",
        ),
        sa.UniqueConstraint(
            "provider_request_id",
            name="uq_usage_provider_request_id",
        ),
    )
    op.create_index(
        "ix_usage_records_created_at_status",
        "usage_records",
        ["created_at", "status"],
    )

    op.create_table(
        "budget_policies",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "soft_limit_cny",
            sa.Numeric(precision=18, scale=9),
            nullable=False,
        ),
        sa.Column(
            "hard_limit_cny",
            sa.Numeric(precision=18, scale=9),
            nullable=False,
        ),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("hard_override", sa.Boolean(), nullable=False),
        sa.Column("updated_by", sa.String(length=64), nullable=False),
        sa.Column(
            "override_updated_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "id = 1", name="ck_budget_policy_singleton"
        ),
        sa.CheckConstraint(
            "soft_limit_cny >= 0 AND hard_limit_cny >= 0",
            name="ck_budget_policy_limits_nonnegative",
        ),
        sa.CheckConstraint(
            "soft_limit_cny <= hard_limit_cny",
            name="ck_budget_policy_limit_order",
        ),
        sa.CheckConstraint(
            "length(trim(updated_by)) > 0",
            name="ck_budget_policy_updated_by_nonblank",
        ),
    )
    budget_policy_table = sa.table(
        "budget_policies",
        sa.column("id", sa.Integer()),
        sa.column(
            "soft_limit_cny", sa.Numeric(precision=18, scale=9)
        ),
        sa.column(
            "hard_limit_cny", sa.Numeric(precision=18, scale=9)
        ),
        sa.column("enabled", sa.Boolean()),
        sa.column("hard_override", sa.Boolean()),
        sa.column("updated_by", sa.String(length=64)),
        sa.column("override_updated_at", sa.DateTime(timezone=True)),
    )
    op.bulk_insert(
        budget_policy_table,
        [
            {
                "id": 1,
                "soft_limit_cny": Decimal("50"),
                "hard_limit_cny": Decimal("100"),
                "enabled": True,
                "hard_override": False,
                "updated_by": "migration",
                "override_updated_at": None,
            }
        ],
    )


def downgrade() -> None:
    op.drop_table("budget_policies")
    op.drop_index(
        "ix_usage_records_created_at_status",
        table_name="usage_records",
    )
    op.drop_table("usage_records")
    op.drop_index(
        "ix_chat_messages_conversation_client_at",
        table_name="chat_messages",
    )
    op.drop_table("chat_messages")
    op.drop_table("conversations")

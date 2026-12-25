"""Add growth settings, events, and the AI knowledge base.

Revision ID: 0012_ai_growth_knowledge
Revises: 0011_proactive_job_title
Create Date: 2026-08-13
"""

from alembic import op
import sqlalchemy as sa

revision = "0012_ai_growth_knowledge"
down_revision = "0011_proactive_job_title"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "growth_settings",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("persona_evolution_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("persona_auto_activate", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("learning_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("learning_fetch_enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("learning_daily_item_cap", sa.Integer(), nullable=False, server_default="5"),
        sa.Column("knowledge_share_daily_max", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("knowledge_retention_days", sa.Integer(), nullable=False, server_default="120"),
        sa.Column("knowledge_max_active_items", sa.Integer(), nullable=False, server_default="500"),
        sa.Column("last_persona_growth_date", sa.Date(), nullable=True),
        sa.Column("last_learning_date", sa.Date(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("id = 1", name="ck_growth_settings_singleton"),
        sa.CheckConstraint(
            "learning_daily_item_cap >= 1 AND learning_daily_item_cap <= 20",
            name="ck_growth_settings_item_cap",
        ),
        sa.CheckConstraint(
            "knowledge_share_daily_max >= 0 AND knowledge_share_daily_max <= 5",
            name="ck_growth_settings_share_max",
        ),
        sa.CheckConstraint(
            "knowledge_retention_days >= 30 AND knowledge_retention_days <= 3650",
            name="ck_growth_settings_retention",
        ),
        sa.CheckConstraint(
            "knowledge_max_active_items >= 50 AND knowledge_max_active_items <= 5000",
            name="ck_growth_settings_max_items",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "growth_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("content", sa.String(), nullable=True),
        sa.Column("detail", sa.JSON(), nullable=True),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("local_date", sa.Date(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "kind IN ('persona_growth', 'persona_error', 'learning_run', "
            "'learning_error', 'knowledge_cleanup')",
            name="ck_growth_event_kind",
        ),
        sa.CheckConstraint(
            "prompt_tokens >= 0 AND completion_tokens >= 0 AND total_tokens >= 0",
            name="ck_growth_event_tokens_nonnegative",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_growth_events_created_kind", "growth_events", ["created_at", "kind"]
    )
    op.create_table(
        "knowledge_items",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("source", sa.String(length=24), nullable=False),
        sa.Column("source_url", sa.String(length=500), nullable=True),
        sa.Column("tags", sa.JSON(), nullable=False),
        sa.Column("interest_score", sa.Float(), nullable=False, server_default="0.5"),
        sa.Column("moral_pass", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="active"),
        sa.Column("share_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_shared_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("length(trim(title)) > 0", name="ck_knowledge_title_nonblank"),
        sa.CheckConstraint(
            "interest_score >= 0 AND interest_score <= 1",
            name="ck_knowledge_interest_score",
        ),
        sa.CheckConstraint("status IN ('active', 'archived')", name="ck_knowledge_status"),
        sa.CheckConstraint(
            "source IN ('model', 'web', 'conversation')", name="ck_knowledge_source"
        ),
        sa.CheckConstraint("share_count >= 0", name="ck_knowledge_share_count"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_knowledge_status_interest", "knowledge_items", ["status", "interest_score"]
    )
    op.create_table(
        "knowledge_shares",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("item_id", sa.Uuid(), nullable=False),
        sa.Column("content", sa.String(), nullable=True),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("local_date", sa.Date(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "prompt_tokens >= 0 AND completion_tokens >= 0 AND total_tokens >= 0",
            name="ck_knowledge_share_tokens_nonnegative",
        ),
        sa.ForeignKeyConstraint(
            ["item_id"], ["knowledge_items.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_knowledge_shares_local_date", "knowledge_shares", ["local_date"])
    op.create_index("ix_knowledge_shares_item", "knowledge_shares", ["item_id"])


def downgrade() -> None:
    op.drop_index("ix_knowledge_shares_item", table_name="knowledge_shares")
    op.drop_index("ix_knowledge_shares_local_date", table_name="knowledge_shares")
    op.drop_table("knowledge_shares")
    op.drop_index("ix_knowledge_status_interest", table_name="knowledge_items")
    op.drop_table("knowledge_items")
    op.drop_index("ix_growth_events_created_kind", table_name="growth_events")
    op.drop_table("growth_events")
    op.drop_table("growth_settings")

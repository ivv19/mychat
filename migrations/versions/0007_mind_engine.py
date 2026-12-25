"""add mind engine settings and events

Revision ID: 0007_mind_engine
Revises: 0006_memory_tier
Create Date: 2026-08-12
"""
from alembic import op
import sqlalchemy as sa

revision = "0007_mind_engine"
down_revision = "0006_memory_tier"
branch_labels = None
depends_on = None

def upgrade() -> None:
    op.create_table(
        "mind_settings",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("active_push_enabled", sa.Boolean(), nullable=False, server_default=sa.text("1")),
        sa.Column("longing_threshold", sa.Float(), nullable=False, server_default="0.65"),
        sa.Column("heartbeat_seconds", sa.Integer(), nullable=False, server_default="60"),
        sa.Column("quiet_start_minutes", sa.Integer(), nullable=False, server_default="1380"),
        sa.Column("quiet_end_minutes", sa.Integer(), nullable=False, server_default="480"),
        sa.Column("daily_max", sa.Integer(), nullable=False, server_default="2"),
        sa.Column("short_tier_ttl_days", sa.Integer(), nullable=False, server_default="7"),
        sa.Column("medium_tier_ttl_days", sa.Integer(), nullable=False, server_default="90"),
        sa.Column("last_release_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_release_strength", sa.Float(), nullable=False, server_default="0"),
        sa.Column("last_cleanup_date", sa.Date(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("id = 1", name="ck_mind_settings_singleton"),
        sa.CheckConstraint("longing_threshold >= 0 AND longing_threshold <= 1", name="ck_mind_settings_threshold"),
        sa.CheckConstraint("heartbeat_seconds >= 15 AND heartbeat_seconds <= 3600", name="ck_mind_settings_heartbeat"),
        sa.CheckConstraint("quiet_start_minutes >= 0 AND quiet_start_minutes <= 1439", name="ck_mind_settings_quiet_start"),
        sa.CheckConstraint("quiet_end_minutes >= 0 AND quiet_end_minutes <= 1439", name="ck_mind_settings_quiet_end"),
        sa.CheckConstraint("daily_max >= 1 AND daily_max <= 5", name="ck_mind_settings_daily_max"),
        sa.CheckConstraint("short_tier_ttl_days >= 1 AND medium_tier_ttl_days >= 7", name="ck_mind_settings_ttl_order"),
        sa.CheckConstraint("last_release_strength >= 0 AND last_release_strength <= 1", name="ck_mind_settings_release_strength"),
    )
    op.create_table(
        "mind_events",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("content", sa.String(), nullable=True),
        sa.Column("detail", sa.JSON(), nullable=True),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("local_date", sa.Date(), nullable=True),
        sa.Column("displayed", sa.Boolean(), nullable=False, server_default=sa.text("0")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("kind IN ('heartbeat', 'proactive_message', 'memory_cleanup', 'release')", name="ck_mind_event_kind"),
        sa.CheckConstraint("prompt_tokens >= 0 AND completion_tokens >= 0 AND total_tokens >= 0", name="ck_mind_event_tokens_nonnegative"),
    )
    op.create_index("ix_mind_events_created_kind", "mind_events", ["created_at", "kind"])

def downgrade() -> None:
    op.drop_index("ix_mind_events_created_kind", table_name="mind_events")
    op.drop_table("mind_events")
    op.drop_table("mind_settings")

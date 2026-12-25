"""Create temporal source events and graph projection outbox.

Revision ID: 0002_temporal_graph_outbox
Revises: 0001_memory_profile
Create Date: 2026-07-22
"""

from alembic import op
import sqlalchemy as sa


revision = "0002_temporal_graph_outbox"
down_revision = "0001_memory_profile"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "temporal_events",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("canonical_key", sa.String(), nullable=False),
        sa.Column("value", sa.JSON(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("timezone", sa.String(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("valid_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("valid_to", sa.DateTime(timezone=True), nullable=True),
        sa.Column("supersedes_id", sa.Uuid(), sa.ForeignKey("temporal_events.id", ondelete="SET NULL")),
        sa.Column("conflicts_with_id", sa.Uuid(), sa.ForeignKey("temporal_events.id", ondelete="SET NULL")),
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
            "length(trim(canonical_key)) > 0",
            name="ck_temporal_event_canonical_key_nonblank",
        ),
        sa.CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_temporal_event_confidence",
        ),
        sa.CheckConstraint(
            "status IN ('accepted', 'revised', 'needs_clarification')",
            name="ck_temporal_event_status",
        ),
    )
    op.create_index(
        "ix_current_temporal_event",
        "temporal_events",
        ["canonical_key"],
        unique=True,
        sqlite_where=sa.text("valid_to IS NULL AND status IN ('accepted', 'revised')"),
        postgresql_where=sa.text("valid_to IS NULL AND status IN ('accepted', 'revised')"),
    )
    op.create_table(
        "graph_outbox",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("memory_id", sa.Uuid(), sa.ForeignKey("memories.id", ondelete="CASCADE"), nullable=False),
        sa.Column("operation", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("last_error", sa.String(), nullable=True),
        sa.Column("available_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "operation IN ('upsert_episode', 'delete_episode')",
            name="ck_graph_outbox_operation",
        ),
        sa.CheckConstraint(
            "state IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_graph_outbox_state",
        ),
        sa.CheckConstraint("attempts >= 0", name="ck_graph_outbox_attempts"),
    )
    op.create_index("uq_graph_outbox_memory_operation", "graph_outbox", ["memory_id", "operation"], unique=True)
    op.create_index("ix_graph_outbox_claim", "graph_outbox", ["state", "available_at"])


def downgrade() -> None:
    op.drop_index("ix_graph_outbox_claim", table_name="graph_outbox")
    op.drop_index("uq_graph_outbox_memory_operation", table_name="graph_outbox")
    op.drop_table("graph_outbox")
    op.drop_index("ix_current_temporal_event", table_name="temporal_events")
    op.drop_table("temporal_events")

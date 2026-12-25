"""Persist actual memory use independently of retention."""

import sqlalchemy as sa
from alembic import op

revision = "0019_memory_heat"
down_revision = "0018_chat_response_contexts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # A desktop SQLite database may already have received these columns on startup.
    existing = set()
    if not op.get_context().as_sql:
        existing = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("memories")}
    if "recall_count" not in existing:
        op.add_column("memories", sa.Column("recall_count", sa.Integer(), server_default="0", nullable=False))
    if "last_recalled_at" not in existing:
        op.add_column("memories", sa.Column("last_recalled_at", sa.DateTime(timezone=True)))
    op.create_index("ix_memory_recall", "memories", ["status", "last_recalled_at"], if_not_exists=True)


def downgrade() -> None:
    op.drop_index("ix_memory_recall", table_name="memories")
    op.drop_column("memories", "last_recalled_at")
    op.drop_column("memories", "recall_count")

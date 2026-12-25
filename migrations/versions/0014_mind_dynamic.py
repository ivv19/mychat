"""Add dream_pending flag for mind dream safety.

Revision ID: 0014_mind_dynamic
Revises: 0013_memory_embedding
Create Date: 2026-08-14
"""

from alembic import op
import sqlalchemy as sa

revision = "0014_mind_dynamic"
down_revision = "0013_memory_embedding"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "mind_settings",
        sa.Column(
            "dream_pending",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )


def downgrade() -> None:
    op.drop_column("mind_settings", "dream_pending")

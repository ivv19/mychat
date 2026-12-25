"""Add memory embeddings for semantic recall.

Revision ID: 0013_memory_embedding
Revises: 0012_ai_growth_knowledge
Create Date: 2026-08-14
"""

from alembic import op
import sqlalchemy as sa

revision = "0013_memory_embedding"
down_revision = "0012_ai_growth_knowledge"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "memory_embeddings",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("memory_id", sa.Uuid(), nullable=False),
        sa.Column("embedding", sa.JSON(), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("dim", sa.Integer(), nullable=False),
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
        sa.ForeignKeyConstraint(
            ["memory_id"], ["memories.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "uq_memory_embedding_memory",
        "memory_embeddings",
        ["memory_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("uq_memory_embedding_memory", table_name="memory_embeddings")
    op.drop_table("memory_embeddings")

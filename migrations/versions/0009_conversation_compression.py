"""add conversation compression marker

Revision ID: 0009_conversation_compression
Revises: 0008_emotion_anchor
Create Date: 2026-08-12
"""
from alembic import op
import sqlalchemy as sa

revision = "0009_conversation_compression"
down_revision = "0008_emotion_anchor"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column(
            "compressed_until_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("conversations", "compressed_until_at")

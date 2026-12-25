"""Persist response context without copying memory text.

Revision ID: 0018_chat_response_contexts
Revises: 0017_knowledge_documents
"""

import sqlalchemy as sa
from alembic import op

revision = "0018_chat_response_contexts"
down_revision = "0017_knowledge_documents"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_response_contexts",
        sa.Column("message_id", sa.Uuid(), primary_key=True),
        sa.Column("snapshot", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["message_id"], ["chat_messages.id"], ondelete="CASCADE"
        ),
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_table("chat_response_contexts")

"""Add knowledge documents and per-item source classification.

Revision ID: 0017_knowledge_documents
Revises: 0016_emotion_curiosity_fear
Create Date: 2026-08-15
"""

from alembic import op
import sqlalchemy as sa

revision = "0017_knowledge_documents"
down_revision = "0016_emotion_curiosity_fear"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "knowledge_documents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("file_name", sa.String(length=255), nullable=False),
        sa.Column(
            "source_kind",
            sa.String(length=16),
            nullable=False,
            server_default="file",
        ),
        sa.Column("full_text", sa.Text(), nullable=False),
        sa.Column("tags", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column(
            "deleted_at", sa.DateTime(timezone=True), nullable=True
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
        sa.CheckConstraint("length(trim(title)) > 0", name="ck_knowledge_doc_title"),
    )
    op.create_index(
        "ix_knowledge_documents_created",
        "knowledge_documents",
        ["created_at"],
    )
    op.add_column(
        "knowledge_items",
        sa.Column(
            "source_kind",
            sa.String(length=16),
            nullable=False,
            server_default="model",
        ),
    )
    op.add_column(
        "knowledge_items",
        sa.Column("source_document_id", sa.Uuid(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("knowledge_items", "source_document_id")
    op.drop_column("knowledge_items", "source_kind")
    op.drop_index("ix_knowledge_documents_created", table_name="knowledge_documents")
    op.drop_table("knowledge_documents")

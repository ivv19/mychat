"""create durable memory and profile projection tables

Revision ID: 0001_memory_profile
Revises:
Create Date: 2026-07-22
"""
from alembic import op
import sqlalchemy as sa

revision = "0001_memory_profile"
down_revision = None
branch_labels = None
depends_on = None

def upgrade() -> None:
    op.create_table("memories",
        sa.Column("id", sa.Uuid(), primary_key=True), sa.Column("conversation_id", sa.String(), nullable=True),
        sa.Column("kind", sa.String(), nullable=False), sa.Column("content", sa.String(), nullable=False), sa.Column("normalized_content", sa.String(), nullable=False),
        sa.Column("source_message_id", sa.String(), nullable=True), sa.Column("evidence", sa.JSON(), nullable=False), sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("status", sa.String(), nullable=False), sa.Column("privacy", sa.String(), nullable=False), sa.Column("valid_from", sa.DateTime(timezone=True)), sa.Column("valid_to", sa.DateTime(timezone=True)),
        sa.Column("supersedes_id", sa.Uuid(), sa.ForeignKey("memories.id", ondelete="SET NULL")), sa.Column("profile_key", sa.String()), sa.Column("profile_value", sa.JSON()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()), sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("uq_active_memory_kind_content", "memories", ["kind", "normalized_content"], unique=True, sqlite_where=sa.text("status IN ('proposed', 'confirmed')"), postgresql_where=sa.text("status IN ('proposed', 'confirmed')"))
    op.create_table("profile_items",
        sa.Column("id", sa.Uuid(), primary_key=True), sa.Column("key", sa.String(), nullable=False), sa.Column("value", sa.JSON(), nullable=False), sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("is_current", sa.Boolean(), nullable=False), sa.Column("locked", sa.Boolean(), nullable=False), sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("source_memory_id", sa.Uuid(), sa.ForeignKey("memories.id", ondelete="SET NULL")), sa.Column("valid_from", sa.DateTime(timezone=True)), sa.Column("valid_to", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()), sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()), sa.UniqueConstraint("key", "version", name="uq_profile_key_version"),
    )
def downgrade() -> None:
    op.drop_table("profile_items"); op.drop_index("uq_active_memory_kind_content", table_name="memories"); op.drop_table("memories")

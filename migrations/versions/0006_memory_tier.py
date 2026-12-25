"""add tier column to memories

Revision ID: 0006_memory_tier
Revises: 0005_tools_proactive
Create Date: 2026-08-12
"""
from alembic import op
import sqlalchemy as sa

revision = "0006_memory_tier"
down_revision = "0005_tools_proactive"
branch_labels = None
depends_on = None

def upgrade() -> None:
    op.add_column(
        "memories",
        sa.Column("tier", sa.String(length=8), nullable=False, server_default="medium"),
    )
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("memories") as batch_op:
            batch_op.create_check_constraint(
                "ck_memory_tier", "tier IN ('long', 'medium', 'short')"
            )
    else:
        op.create_check_constraint(
            "ck_memory_tier", "memories", "tier IN ('long', 'medium', 'short')"
        )

def downgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("memories") as batch_op:
            batch_op.drop_constraint("ck_memory_tier", type_="check")
    else:
        op.drop_constraint("ck_memory_tier", "memories", type_="check")
    op.drop_column("memories", "tier")

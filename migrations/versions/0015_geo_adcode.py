"""Add adcode column for AMap weather lookups.

Revision ID: 0015_geo_adcode
Revises: 0014_mind_dynamic
Create Date: 2026-08-14
"""

from alembic import op
import sqlalchemy as sa

revision = "0015_geo_adcode"
down_revision = "0014_mind_dynamic"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "geo_state",
        sa.Column("adcode", sa.String(length=12), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("geo_state", "adcode")

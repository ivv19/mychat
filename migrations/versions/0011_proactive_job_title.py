"""Add AI-generated title to proactive jobs.

Revision ID: 0011_proactive_job_title
Revises: 0010_geo_state
Create Date: 2026-08-13
"""

from alembic import op
import sqlalchemy as sa

revision = "0011_proactive_job_title"
down_revision = "0010_geo_state"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("proactive_jobs") as batch:
        batch.add_column(
            sa.Column("title", sa.Text(), nullable=True)
        )


def downgrade() -> None:
    with op.batch_alter_table("proactive_jobs") as batch:
        batch.drop_column("title")

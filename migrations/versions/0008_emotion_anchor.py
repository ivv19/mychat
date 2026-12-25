"""anchor emotion baseline to companion persona

Revision ID: 0008_emotion_anchor
Revises: 0007_mind_engine
Create Date: 2026-08-12
"""
from alembic import op
import sqlalchemy as sa

revision = "0008_emotion_anchor"
down_revision = "0007_mind_engine"
branch_labels = None
depends_on = None


def upgrade() -> None:
    baseline_table = sa.table(
        "emotion_baselines",
        sa.column("id", sa.Integer()),
        sa.column("valence", sa.Float()),
        sa.column("arousal", sa.Float()),
        sa.column("trust", sa.Float()),
        sa.column("intimacy", sa.Float()),
        sa.column("concern", sa.Float()),
    )
    op.execute(
        baseline_table.update()
        .where(baseline_table.c.id == 1)
        .values(
            valence=0.15,
            arousal=0.25,
            trust=0.75,
            intimacy=0.6,
            concern=0.5,
        )
    )


def downgrade() -> None:
    baseline_table = sa.table(
        "emotion_baselines",
        sa.column("id", sa.Integer()),
        sa.column("valence", sa.Float()),
        sa.column("arousal", sa.Float()),
        sa.column("trust", sa.Float()),
        sa.column("intimacy", sa.Float()),
        sa.column("concern", sa.Float()),
    )
    op.execute(
        baseline_table.update()
        .where(baseline_table.c.id == 1)
        .values(
            valence=0.0,
            arousal=0.2,
            trust=0.5,
            intimacy=0.1,
            concern=0.1,
        )
    )

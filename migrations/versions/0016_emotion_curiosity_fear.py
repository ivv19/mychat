"""Add curiosity and fear emotion coordinates.

Revision ID: 0016_emotion_curiosity_fear
Revises: 0015_geo_adcode
Create Date: 2026-08-15
"""

from alembic import op
import sqlalchemy as sa

revision = "0016_emotion_curiosity_fear"
down_revision = "0015_geo_adcode"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Baseline: two new coordinates plus their half-life decay rates. Server
    # defaults backfill the existing singleton row so it is never left NULL.
    op.add_column(
        "emotion_baselines",
        sa.Column("curiosity", sa.Float(), nullable=False, server_default="0.3"),
    )
    op.add_column(
        "emotion_baselines",
        sa.Column("fear", sa.Float(), nullable=False, server_default="0.12"),
    )
    op.add_column(
        "emotion_baselines",
        sa.Column(
            "curiosity_half_life_seconds",
            sa.Float(),
            nullable=False,
            server_default="7200",
        ),
    )
    op.add_column(
        "emotion_baselines",
        sa.Column(
            "fear_half_life_seconds",
            sa.Float(),
            nullable=False,
            server_default="21600",
        ),
    )
    # Snapshots: the append-only coordinates.
    op.add_column(
        "emotion_snapshots",
        sa.Column("curiosity", sa.Float(), nullable=False, server_default="0.3"),
    )
    op.add_column(
        "emotion_snapshots",
        sa.Column("fear", sa.Float(), nullable=False, server_default="0.12"),
    )
    # Mind engine: cooldown stamp for the once-per-episode curiosity/fear nudge.
    op.add_column(
        "mind_settings",
        sa.Column(
            "last_curiosity_at", sa.DateTime(timezone=True), nullable=True
        ),
    )


def downgrade() -> None:
    op.drop_column("mind_settings", "last_curiosity_at")
    op.drop_column("emotion_snapshots", "fear")
    op.drop_column("emotion_snapshots", "curiosity")
    op.drop_column("emotion_baselines", "fear_half_life_seconds")
    op.drop_column("emotion_baselines", "curiosity_half_life_seconds")
    op.drop_column("emotion_baselines", "fear")
    op.drop_column("emotion_baselines", "curiosity")

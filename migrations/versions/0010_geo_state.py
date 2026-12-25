"""Add singleton geo state table for user location and cached weather.

Revision ID: 0010_geo_state
Revises: 0009_conversation_compression
Create Date: 2026-08-13
"""

from alembic import op
import sqlalchemy as sa

revision = "0010_geo_state"
down_revision = "0009_conversation_compression"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "geo_state",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("lat", sa.Float(), nullable=True),
        sa.Column("lon", sa.Float(), nullable=True),
        sa.Column("place_name", sa.String(length=200), nullable=True),
        sa.Column(
            "source",
            sa.String(length=24),
            nullable=False,
            server_default="manual",
        ),
        sa.Column("weather_json", sa.Text(), nullable=True),
        sa.Column(
            "weather_fetched_at", sa.DateTime(timezone=True), nullable=True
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
        sa.CheckConstraint("id = 1", name="ck_geo_state_singleton"),
        sa.CheckConstraint(
            "lat IS NULL OR (lat >= -90 AND lat <= 90)",
            name="ck_geo_state_lat",
        ),
        sa.CheckConstraint(
            "lon IS NULL OR (lon >= -180 AND lon <= 180)",
            name="ck_geo_state_lon",
        ),
        sa.CheckConstraint(
            "weather_fetched_at IS NULL OR weather_json IS NOT NULL",
            name="ck_geo_state_weather_pair",
        ),
    )


def downgrade() -> None:
    op.drop_table("geo_state")

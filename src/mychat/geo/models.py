"""Durable geo context: user location plus cached local weather."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from mychat.db import Base


class GeoState(Base):
    __tablename__ = "geo_state"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_geo_state_singleton"),
        CheckConstraint(
            "lat IS NULL OR (lat >= -90 AND lat <= 90)",
            name="ck_geo_state_lat",
        ),
        CheckConstraint(
            "lon IS NULL OR (lon >= -180 AND lon <= 180)",
            name="ck_geo_state_lon",
        ),
        CheckConstraint(
            "weather_fetched_at IS NULL OR weather_json IS NOT NULL",
            name="ck_geo_state_weather_pair",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    place_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    # AMap adcode (行政区域编码); enables the fast city-level AMap weather API
    # without an extra re-geocode round-trip on every weather refresh.
    adcode: Mapped[str | None] = mapped_column(String(12), nullable=True)
    source: Mapped[str] = mapped_column(
        String(24), nullable=False, default="manual"
    )
    weather_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    weather_fetched_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

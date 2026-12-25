"""Validated request contracts for temporal events."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, field_validator


class EventCreate(BaseModel):
    canonical_key: str = Field(min_length=1)
    value: object
    occurred_at: datetime
    timezone: str
    confidence: float = Field(default=1.0, ge=0, le=1)

    @field_validator("canonical_key")
    @classmethod
    def nonblank_canonical_key(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("canonical_key must not be blank")
        return normalized

    @field_validator("occurred_at")
    @classmethod
    def normalize_occurred_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("occurred_at must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        if value == "UTC":
            return value
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("timezone must be a valid IANA zone") from exc
        return value

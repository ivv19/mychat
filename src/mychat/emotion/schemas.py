"""Validated requests for emotional-state operations."""

from __future__ import annotations

import math
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

COORDINATE_NAMES = (
    "valence",
    "arousal",
    "trust",
    "intimacy",
    "concern",
    "curiosity",
    "fear",
)


class EmotionDeltaInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valence: float | None = None
    arousal: float | None = None
    trust: float | None = None
    intimacy: float | None = None
    concern: float | None = None
    curiosity: float | None = None
    fear: float | None = None

    @field_validator(*COORDINATE_NAMES, mode="before")
    @classmethod
    def reject_boolean_delta(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("emotion deltas must not be booleans")
        return value

    @field_validator(*COORDINATE_NAMES)
    @classmethod
    def finite_delta(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("emotion deltas must be finite")
        return value


class _EmotionEventInput(BaseModel):
    trigger_ref: str = Field(min_length=1, max_length=255)
    at: datetime

    @field_validator("trigger_ref")
    @classmethod
    def opaque_nonblank_trigger(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("trigger_ref must not be blank")
        return normalized

    @field_validator("at")
    @classmethod
    def aware_utc_time(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("at must be timezone-aware")
        return value.astimezone(UTC)


class EmotionApplyInput(_EmotionEventInput):
    deltas: EmotionDeltaInput


class EmotionResetInput(_EmotionEventInput):
    pass

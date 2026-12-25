"""Strict public contracts for proactive settings, jobs, and deliveries."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ProactiveJobType = Literal["reminder", "project_followup"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("next_run_at must be timezone-aware")
    return value.astimezone(UTC)


def _valid_iana_zone(value: str) -> str:
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError("timezone must be a valid IANA zone") from exc
    return value


class ProactiveSettingsUpdate(StrictModel):
    enabled: bool = Field(strict=True)
    timezone: str = Field(min_length=1, max_length=100)
    quiet_start_minutes: int = Field(ge=0, le=1439, strict=True)
    quiet_end_minutes: int = Field(ge=0, le=1439, strict=True)
    daily_max: int = Field(ge=1, le=3, strict=True)

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        return _valid_iana_zone(value)


class ToolRequestSpec(StrictModel):
    name: str = Field(min_length=1, max_length=64)
    arguments: object = Field(default_factory=dict)


class ProactiveJobCreate(StrictModel):
    type: ProactiveJobType
    title: str | None = Field(default=None, min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=2000)
    timezone: str = Field(min_length=1, max_length=100)
    next_run_at: datetime
    recurrence_seconds: int | None = Field(default=None, ge=1, strict=True)
    enabled: bool = Field(default=False, strict=True)
    tool_request: ToolRequestSpec | None = None

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        return _valid_iana_zone(value)

    @field_validator("next_run_at")
    @classmethod
    def normalize_next_run(cls, value: datetime) -> datetime:
        return _aware_utc(value)

    @field_validator("content")
    @classmethod
    def nonblank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value

    @field_validator("recurrence_seconds")
    @classmethod
    def finite_recurrence(cls, value: int | None) -> int | None:
        if value is not None and not math.isfinite(float(value)):
            raise ValueError("recurrence_seconds must be finite")
        return value


class ProactiveJobUpdate(StrictModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    content: str | None = Field(default=None, min_length=1, max_length=2000)
    timezone: str | None = Field(default=None, min_length=1, max_length=100)
    next_run_at: datetime | None = None
    recurrence_seconds: int | None = Field(default=None, ge=1, strict=True)
    enabled: bool | None = Field(default=None, strict=True)

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _valid_iana_zone(value)

    @field_validator("next_run_at")
    @classmethod
    def normalize_next_run(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _aware_utc(value)

    @model_validator(mode="after")
    def require_at_least_one_field(self) -> "ProactiveJobUpdate":
        provided = {
            key: value
            for key, value in self.model_dump().items()
            if value is not None
        }
        if not provided:
            raise ValueError("at least one field must be provided")
        return self


class ProactiveDueInput(StrictModel):
    at: datetime | None = None

    @field_validator("at")
    @classmethod
    def normalize_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _aware_utc(value)

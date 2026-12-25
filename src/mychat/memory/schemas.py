"""Input contracts for the memory service."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MemoryKind = Literal["fact", "preference", "experience", "relationship", "project", "boundary", "episode"]
MemoryStatus = Literal["proposed", "confirmed", "superseded", "archived"]
MemoryTier = Literal["long", "medium", "short"]
HeatTier = Literal["hot", "warm", "cold"]
Privacy = Literal["cloud", "private_local"]
SupportStyle = Literal["listen", "reflect", "plan"]
RESPONSE_STYLE_KEY = "response_style"
RESPONSE_STYLE_LABELS: dict[SupportStyle, str] = {
    "listen": "先听我说",
    "reflect": "帮我理清思路",
    "plan": "给我具体行动步骤",
}


class MemoryCreate(BaseModel):
    kind: MemoryKind
    tier: MemoryTier = "medium"
    content: str = Field(min_length=1)
    conversation_id: str | None = None
    source_message_id: str | None = None
    evidence: list[object] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0, le=1)
    privacy: Privacy = "cloud"
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    profile_key: str | None = None
    profile_value: object | None = None

    @model_validator(mode="after")
    def validate_response_preference(self) -> "MemoryCreate":
        if self.profile_key == RESPONSE_STYLE_KEY and (
            self.kind != "preference"
            or not isinstance(self.profile_value, str)
            or self.profile_value not in RESPONSE_STYLE_LABELS
        ):
            raise ValueError("response_style requires a supported response preference")
        return self

    @field_validator("valid_from", "valid_to")
    @classmethod
    def require_aware_utc_datetime(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("datetime values must include a UTC offset")
        return value.astimezone(UTC)

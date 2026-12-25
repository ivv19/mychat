"""Validated HTTP request contracts for persona operations."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PersonaRequest(BaseModel):
    """Strict public request base so removed controls cannot be smuggled in."""

    model_config = ConfigDict(extra="forbid")


class CoreUpdate(PersonaRequest):
    document: dict[str, object]
    diff: dict[str, object] = Field(default_factory=dict)
    reason: str | None = Field(default=None, max_length=500)
    actor: str = Field(default="user", min_length=1, max_length=64)


class OverlayProposalInput(PersonaRequest):
    trait: str = Field(min_length=1, max_length=100)
    target: float = Field(ge=-1, le=1)
    evidence_ids: list[str] = Field(min_length=3)
    reason: str | None = Field(default=None, max_length=500)
    actor: str = Field(default="adaptive", min_length=1, max_length=64)

    @field_validator("target", mode="before")
    @classmethod
    def reject_boolean_target(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("target must be a number, not a boolean")
        return value

    @field_validator("trait")
    @classmethod
    def nonblank_trait(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("trait must not be blank")
        return normalized

    @field_validator("evidence_ids")
    @classmethod
    def distinct_nonblank_evidence(cls, value: list[str]) -> list[str]:
        normalized = [item.strip() for item in value]
        if (
            any(not item for item in normalized)
            or len(normalized) < 3
            or len(set(normalized)) != len(normalized)
        ):
            raise ValueError("at least three distinct non-empty evidence IDs are required")
        return normalized


class ActivateInput(PersonaRequest):
    actor: str = Field(default="user", min_length=1, max_length=64)


class RollbackInput(PersonaRequest):
    target_version: int = Field(gt=0)
    actor: str = Field(default="user", min_length=1, max_length=64)

    @field_validator("target_version", mode="before")
    @classmethod
    def reject_boolean_version(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("target_version must be an integer, not a boolean")
        return value


class TraitLockInput(PersonaRequest):
    locked: bool
    actor: str = Field(default="user", min_length=1, max_length=64)

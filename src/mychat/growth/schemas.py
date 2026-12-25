"""Validated public contracts for the growth engines."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class KnowledgeDocumentUpload(StrictModel):
    title: str | None = Field(default=None, max_length=200)
    file_name: str = Field(min_length=1, max_length=255)
    mime_type: str = Field(min_length=1, max_length=128)
    data_base64: str = Field(min_length=1, max_length=14_000_000)
    tags: list[str] = Field(default_factory=list, max_length=20)


class GrowthSettingsUpdate(StrictModel):
    persona_evolution_enabled: bool = Field(strict=True)
    persona_auto_activate: bool = Field(strict=True)
    learning_enabled: bool = Field(strict=True)
    learning_fetch_enabled: bool = Field(strict=True)
    learning_daily_item_cap: int = Field(ge=1, le=20, strict=True)
    knowledge_share_daily_max: int | None = Field(default=None, ge=0, le=5, strict=True)
    knowledge_retention_days: int = Field(ge=30, le=3650, strict=True)
    knowledge_max_active_items: int = Field(ge=50, le=5000, strict=True)

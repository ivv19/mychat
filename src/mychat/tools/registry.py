"""Closed immutable tool registry with canonical argument encoding."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mychat.chat.estimation import (
    SerializedJSONTooLarge,
    serialized_json_utf8_size,
)
from mychat.tools.types import ToolHandler, ToolRisk

MAX_CANONICAL_ARGUMENTS_BYTES = 256 * 1024
_TOOL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Immutable authoritative tool contract; handlers are code-only."""

    name: str
    description: str
    risk: ToolRisk
    arguments_model: type[BaseModel]
    handler: ToolHandler

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _TOOL_NAME_PATTERN.fullmatch(
            self.name
        ):
            raise ValueError("tool name must match [a-z][a-z0-9_.-]{0,63}")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("tool description must be non-empty text")
        if not isinstance(self.risk, ToolRisk):
            raise ValueError("tool risk must be a closed ToolRisk value")
        if not (isinstance(self.arguments_model, type) and issubclass(
            self.arguments_model, BaseModel
        )):
            raise ValueError("tool arguments model must be a Pydantic model")
        from pydantic import RootModel

        if (
            self.arguments_model.model_config.get("extra") != "forbid"
            and not issubclass(self.arguments_model, RootModel)
        ):
            raise ValueError("tool arguments model must forbid extra fields")
        if not callable(self.handler):
            raise ValueError("tool handler must be callable")


def canonical_arguments(
    arguments_model: type[BaseModel], raw_arguments: object
) -> str:
    """Validate and serialize arguments to stable canonical JSON."""
    validated = arguments_model.model_validate(raw_arguments)
    json_value = validated.model_dump(
        mode="json",
        by_alias=True,
        exclude_none=False,
        round_trip=True,
    )
    try:
        serialized_json_utf8_size(
            json_value,
            max_bytes=MAX_CANONICAL_ARGUMENTS_BYTES,
        )
    except SerializedJSONTooLarge:
        raise ValueError("tool arguments exceed the size limit") from None
    try:
        return json.dumps(
            json_value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("tool arguments must be finite JSON") from exc


def definition_digest(definition: ToolDefinition) -> str:
    """Fingerprint name/risk/schema so stale approvals fail closed."""
    schema = definition.arguments_model.model_json_schema()
    canonical = json.dumps(
        {
            "name": definition.name,
            "risk": definition.risk.value,
            "schema": schema,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def arguments_digest(canonical: str) -> str:
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ToolRegistry:
    """The only component that resolves tools; callers never supply handlers."""

    def __init__(self) -> None:
        self._definitions: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        if not isinstance(definition, ToolDefinition):
            raise ValueError("only ToolDefinition instances can be registered")
        if definition.name in self._definitions:
            raise ValueError(f"tool {definition.name!r} is already registered")
        self._definitions[definition.name] = definition

    def resolve(self, name: str) -> ToolDefinition | None:
        if not isinstance(name, str):
            return None
        return self._definitions.get(name)

    def list(self) -> tuple[ToolDefinition, ...]:
        return tuple(self._definitions.values())


class CurrentTimeArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timezone: str = Field(min_length=1, max_length=100)

    @field_validator("timezone")
    @classmethod
    def valid_iana_zone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("timezone must be a valid IANA zone") from exc
        return value


def build_current_time_tool(
    *,
    now: Callable[[], datetime] | None = None,
) -> ToolDefinition:
    """Read-only built-in tool returning the current local time."""

    def current_time(arguments: CurrentTimeArguments) -> dict[str, str]:
        zone = ZoneInfo(arguments.timezone)
        instant = (now() if now is not None else datetime.now(UTC))
        local = instant.astimezone(zone)
        return {
            "timezone": arguments.timezone,
            "local_time": local.isoformat(),
            "utc_time": instant.astimezone(UTC).isoformat(),
        }

    return ToolDefinition(
        name="current_time",
        description=(
            "Return the current time in a validated IANA timezone. "
            "Read-only and safe to auto-execute."
        ),
        risk=ToolRisk.READ,
        arguments_model=CurrentTimeArguments,
        handler=current_time,
    )


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(build_current_time_tool())
    return registry

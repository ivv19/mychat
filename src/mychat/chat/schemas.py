"""Strict public request contracts for chat and OpenAI compatibility."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mychat.chat.estimation import (
    MAX_PUBLIC_TOOL_SCHEMA_BYTES,
    SerializedJSONTooLarge,
    serialized_json_utf8_size,
)
from mychat.chat.models import MemoryMode
from mychat.chat.response_style import RequestedStyle
from mychat.memory.schemas import Privacy, SupportStyle

if TYPE_CHECKING:
    from mychat.providers.types import ProviderToolDefinition


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("client_at must be timezone-aware")
    return value.astimezone(UTC)


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("value must not be blank")
    return value


def _reject_bool_or_string(value: object) -> object:
    if isinstance(value, (bool, str)):
        raise ValueError("value must be a JSON number")
    return value


class AttachmentInput(StrictRequest):
    name: str = Field(min_length=1, max_length=255)
    mime_type: str = Field(min_length=1, max_length=128)
    data_base64: str = Field(min_length=1, max_length=14_000_000)

    @field_validator("name", "mime_type")
    @classmethod
    def nonblank_attachment_field(cls, value: str) -> str:
        return _nonblank(value)


class ResponsePreferenceInput(StrictRequest):
    style: SupportStyle
    privacy: Privacy = "private_local"


class ChatStreamInput(StrictRequest):
    conversation_id: UUID | None = None
    new_conversation: bool = Field(default=False, strict=True)
    message: str = Field(min_length=0, max_length=100_000)
    client_at: datetime
    timezone: str = Field(min_length=1, max_length=100)
    mode: Literal["work", "companion", "mixed"] | None = None
    complexity: Literal["simple", "complex"] | None = None
    model: str | None = Field(default=None, min_length=1, max_length=128)
    cloud_allowed: bool = Field(default=True, strict=True)
    response_style: RequestedStyle = "auto"
    memory_mode: MemoryMode = "normal"
    memory_preference: ResponsePreferenceInput | None = None
    thinking: bool | None = Field(default=None, strict=True)
    reasoning_effort: Literal["low", "high", "max"] | None = None
    max_tokens: int = Field(default=1024, ge=1, le=65_536, strict=True)
    temperature: float | None = Field(default=None, ge=0, le=2, strict=True)
    top_p: float | None = Field(default=None, ge=0, le=1, strict=True)
    attachments: list[AttachmentInput] = Field(default_factory=list, max_length=8)

    @field_validator("client_at")
    @classmethod
    def normalize_client_at(cls, value: datetime) -> datetime:
        return _aware_utc(value)

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("timezone must be a valid IANA zone") from exc
        return value

    @field_validator("temperature", "top_p")
    @classmethod
    def finite_number(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("value must be finite")
        return value

    @model_validator(mode="after")
    def silent_mode_disallows_preference(self) -> "ChatStreamInput":
        if self.memory_mode == "silent" and self.memory_preference is not None:
            raise ValueError("silent mode cannot be combined with memory_preference")
        return self

    @model_validator(mode="after")
    def reasoning_requires_thinking(self) -> "ChatStreamInput":
        if self.reasoning_effort is not None and self.thinking is not True:
            raise ValueError("reasoning_effort requires thinking")
        return self

    @model_validator(mode="after")
    def message_required_without_attachments(self) -> "ChatStreamInput":
        if not self.message.strip() and not self.attachments:
            raise ValueError("message is required when no attachments are provided")
        return self

    @model_validator(mode="after")
    def new_conversation_requires_no_id(self) -> "ChatStreamInput":
        if self.new_conversation and self.conversation_id is not None:
            raise ValueError(
                "new_conversation cannot be combined with conversation_id"
            )
        return self


MAX_TOOL_ARGUMENTS_BYTES = 256 * 1024
MAX_TOOL_ARGUMENT_DEPTH = 16


def _assert_tool_argument_depth(value: object, depth: int) -> None:
    if depth > MAX_TOOL_ARGUMENT_DEPTH:
        raise ValueError("tool call arguments exceed the depth limit")
    if isinstance(value, dict):
        for item in value.values():
            _assert_tool_argument_depth(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _assert_tool_argument_depth(item, depth + 1)


class OpenAIFunctionCall(StrictRequest):
    name: str = Field(min_length=1, max_length=64)
    arguments: str = Field(min_length=2, max_length=300_000)

    @field_validator("name")
    @classmethod
    def nonblank_name(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("arguments")
    @classmethod
    def bounded_json_object(cls, value: str) -> str:
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            raise ValueError(
                "tool call arguments must be a bounded JSON object"
            ) from None
        if not isinstance(parsed, dict):
            raise ValueError(
                "tool call arguments must be a bounded JSON object"
            )
        try:
            serialized_json_utf8_size(
                value, max_bytes=MAX_TOOL_ARGUMENTS_BYTES
            )
        except SerializedJSONTooLarge:
            raise ValueError(
                "tool call arguments exceed the size limit"
            ) from None
        except ValueError:
            raise ValueError(
                "tool call arguments must be a bounded JSON object"
            ) from None
        _assert_tool_argument_depth(parsed, 0)
        return value


class OpenAIToolCall(StrictRequest):
    id: str = Field(min_length=1, max_length=128)
    type: Literal["function"]
    function: OpenAIFunctionCall

    @field_validator("id")
    @classmethod
    def nonblank_id(cls, value: str) -> str:
        return _nonblank(value)


class OpenAIMessage(StrictRequest):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = Field(default=None, min_length=1, max_length=100_000)
    name: str | None = Field(default=None, min_length=1, max_length=64)
    tool_call_id: str | None = Field(default=None, min_length=1, max_length=128)
    tool_calls: list[OpenAIToolCall] = Field(default_factory=list, max_length=64)

    @field_validator("name")
    @classmethod
    def nonblank_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _nonblank(value)

    @model_validator(mode="after")
    def role_invariants(self) -> "OpenAIMessage":
        if self.role in {"system", "user"}:
            if not self.content:
                raise ValueError("system and user messages require content")
            if self.tool_call_id is not None or self.tool_calls:
                raise ValueError(
                    "system and user messages cannot carry tool metadata"
                )
        elif self.role == "assistant":
            if self.tool_call_id is not None:
                raise ValueError(
                    "assistant messages cannot carry tool_call_id"
                )
            if not self.content and not self.tool_calls:
                raise ValueError(
                    "assistant messages need content or tool_calls"
                )
            call_ids = [call.id for call in self.tool_calls]
            if len(call_ids) != len(set(call_ids)):
                raise ValueError(
                    "assistant tool call ids must be unique"
                )
        else:
            if not self.content:
                raise ValueError("tool messages require content")
            if self.tool_call_id is None:
                raise ValueError("tool messages require tool_call_id")
            if self.tool_calls:
                raise ValueError("tool messages cannot carry tool_calls")
        return self


class OpenAIStreamOptions(StrictRequest):
    include_usage: bool = Field(default=False, strict=True)


class OpenAIFunctionDefinition(StrictRequest):
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=1024)
    parameters: dict[str, object]

    @field_validator("name")
    @classmethod
    def nonblank_name(cls, value: str) -> str:
        return _nonblank(value)


class OpenAIToolDefinition(StrictRequest):
    type: Literal["function"]
    function: OpenAIFunctionDefinition


class OpenAIChatCompletionInput(StrictRequest):
    model: str = Field(min_length=1, max_length=128)
    messages: list[OpenAIMessage] = Field(min_length=1, max_length=128)
    stream: bool = Field(default=False, strict=True)
    stream_options: OpenAIStreamOptions | None = None
    cloud_allowed: bool = Field(default=True, strict=True)
    thinking: bool | None = Field(default=None, strict=True)
    reasoning_effort: Literal["low", "high", "max"] | None = None
    max_tokens: int = Field(default=1024, ge=1, le=65_536, strict=True)
    temperature: float | None = Field(default=None, ge=0, le=2, strict=True)
    top_p: float | None = Field(default=None, ge=0, le=1, strict=True)
    tools: list[OpenAIToolDefinition] = Field(default_factory=list, max_length=64)

    @field_validator("temperature", "top_p")
    @classmethod
    def finite_number(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("value must be finite")
        return value

    @field_validator("tools", mode="before")
    @classmethod
    def bounded_combined_tool_schema(cls, value: object) -> object:
        try:
            serialized_json_utf8_size(
                value,
                max_bytes=MAX_PUBLIC_TOOL_SCHEMA_BYTES,
            )
        except SerializedJSONTooLarge:
            raise ValueError(
                "tool definitions exceed the serialized size limit"
            ) from None
        except ValueError:
            raise ValueError("tool definitions must contain bounded JSON") from None
        return value

    @model_validator(mode="after")
    def validate_tool_round_trip(self) -> "OpenAIChatCompletionInput":
        if self.reasoning_effort is not None and self.thinking is not True:
            raise ValueError("reasoning_effort requires thinking")
        outstanding: set[str] = set()
        for message in self.messages:
            if message.role == "assistant":
                if outstanding:
                    raise ValueError(
                        "outstanding tool calls must be resolved before "
                        "a new assistant message"
                    )
                outstanding.update(call.id for call in message.tool_calls)
            elif message.role == "tool":
                if message.tool_call_id not in outstanding:
                    raise ValueError(
                        "tool message references an unknown or "
                        "already-resolved tool call id"
                    )
                outstanding.remove(message.tool_call_id)
            elif outstanding:
                raise ValueError(
                    "outstanding tool calls must be resolved before "
                    "a new user or system message"
                )
        if outstanding:
            raise ValueError(
                "outstanding assistant tool calls must be resolved "
                "before the final message"
            )
        if self.messages[-1].role not in {"user", "tool"}:
            raise ValueError(
                "the final message must have role user or a completing "
                "tool result"
            )
        return self

    def provider_tools(self) -> tuple["ProviderToolDefinition", ...]:
        from mychat.providers.types import ProviderToolDefinition

        return tuple(
            ProviderToolDefinition(
                name=item.function.name,
                description=item.function.description,
                parameters=item.function.parameters,
            )
            for item in self.tools
        )


class BudgetPolicyUpdate(StrictRequest):
    soft_limit_cny: Decimal | None = None
    hard_limit_cny: Decimal | None = None
    enabled: bool | None = Field(default=None, strict=True)
    hard_override: bool | None = Field(default=None, strict=True)
    actor: str = Field(default="user", min_length=1, max_length=64)

    @field_validator("soft_limit_cny", "hard_limit_cny", mode="before")
    @classmethod
    def strict_decimal(cls, value: object) -> object:
        if value is None:
            return value
        return _reject_bool_or_string(value)

    @field_validator("soft_limit_cny", "hard_limit_cny")
    @classmethod
    def nonnegative_decimal(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and (not value.is_finite() or value < 0):
            raise ValueError("budget limits must be finite and non-negative")
        return value


class ChatIngestInput(StrictRequest):
    """Persist a system-generated assistant note (proactive/reminder) into chat."""

    conversation_id: UUID | None = None
    kind: Literal["proactive", "reminder"] = "proactive"
    content: str = Field(min_length=1, max_length=2000)
    client_at: datetime | None = Field(default=None)
    timezone: str = Field(default="Asia/Shanghai", min_length=1, max_length=100)

    @field_validator("content")
    @classmethod
    def nonblank_content(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("client_at")
    @classmethod
    def normalize_client_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _aware_utc(value)

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("timezone must be a valid IANA zone") from exc
        return value

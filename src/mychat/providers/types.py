"""Provider-neutral request, event, usage, and error types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from re import fullmatch
from types import MappingProxyType
from typing import Literal, Mapping, TypeAlias


MessageRole: TypeAlias = Literal["system", "user", "assistant", "tool"]
ReasoningEffort: TypeAlias = Literal["low", "high", "max"]
ProviderEventKind: TypeAlias = Literal[
    "text_delta", "reasoning_delta", "tool_call_delta", "usage", "done"
]


def _require_nonnegative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _freeze_json(value: object) -> object:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("Tool parameters must contain finite JSON numbers")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("Tool parameter object keys must be text")
            frozen[key] = _freeze_json(item)
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    raise ValueError("Tool parameters must contain only JSON-compatible values")


@dataclass(frozen=True, slots=True)
class ProviderToolCall:
    """A fully assembled assistant tool proposal in OpenAI shape."""

    id: str
    name: str
    arguments: str

    def __post_init__(self) -> None:
        for label, value in (("id", self.id), ("name", self.name)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Provider tool call {label} must be non-empty text"
                )
        if not isinstance(self.arguments, str):
            raise ValueError("Provider tool call arguments must be text")


@dataclass(frozen=True, slots=True)
class ProviderMessage:
    role: MessageRole
    content: str | None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ProviderToolCall, ...] = ()

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Unsupported provider message role")
        if self.content is not None and not isinstance(self.content, str):
            raise ValueError("Provider message content must be text")
        if self.role in {"system", "user", "tool"} and (
            not isinstance(self.content, str) or not self.content
        ):
            raise ValueError(
                f"{self.role} messages require non-empty content"
            )
        if self.name is not None and (
            not isinstance(self.name, str) or not self.name.strip()
        ):
            raise ValueError("Provider message name must be non-empty text")
        if self.tool_call_id is not None and (
            not isinstance(self.tool_call_id, str) or not self.tool_call_id
        ):
            raise ValueError("tool_call_id must be non-empty text")
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("Tool messages require tool_call_id")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError("Only tool messages may set tool_call_id")
        if self.tool_calls and not all(
            isinstance(item, ProviderToolCall) for item in self.tool_calls
        ):
            raise ValueError("tool_calls must contain ProviderToolCall values")
        if self.role != "assistant" and self.tool_calls:
            raise ValueError("Only assistant messages may carry tool_calls")
        if self.role == "assistant" and not self.content and not self.tool_calls:
            raise ValueError(
                "Assistant messages need content or at least one tool call"
            )


@dataclass(frozen=True, slots=True)
class ProviderToolDefinition:
    name: str
    description: str
    parameters: Mapping[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Tool name cannot be empty")
        if not isinstance(self.description, str):
            raise ValueError("Tool description must be text")
        if not isinstance(self.parameters, Mapping):
            raise ValueError("Tool parameters must be a mapping")
        frozen = _freeze_json(self.parameters)
        if not isinstance(frozen, Mapping):
            raise ValueError("Tool parameters must be a mapping")
        object.__setattr__(self, "parameters", frozen)


@dataclass(frozen=True, slots=True)
class ProviderToolCallFragment:
    index: int
    id: str | None = None
    name: str | None = None
    arguments_delta: str = ""

    def __post_init__(self) -> None:
        _require_nonnegative_int("Tool call index", self.index)
        if not isinstance(self.arguments_delta, str):
            raise ValueError("Tool call arguments fragment must be text")
        for name, value in (("id", self.id), ("name", self.name)):
            if value is not None and (
                not isinstance(value, str) or not value
            ):
                raise ValueError(f"Tool call {name} must be non-empty text")


@dataclass(frozen=True, slots=True)
class ProviderUsage:
    cache_hit_input_tokens: int
    cache_miss_input_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int

    def __post_init__(self) -> None:
        for name in (
            "cache_hit_input_tokens",
            "cache_miss_input_tokens",
            "completion_tokens",
            "reasoning_tokens",
            "total_tokens",
        ):
            _require_nonnegative_int(name, getattr(self, name))
        expected_total = (
            self.cache_hit_input_tokens
            + self.cache_miss_input_tokens
            + self.completion_tokens
        )
        if self.total_tokens != expected_total:
            raise ValueError("total_tokens must equal input plus completion tokens")
        if self.reasoning_tokens > self.completion_tokens:
            raise ValueError("reasoning_tokens cannot exceed completion_tokens")

    @property
    def input_tokens(self) -> int:
        return self.cache_hit_input_tokens + self.cache_miss_input_tokens


@dataclass(frozen=True, slots=True)
class ProviderRequest:
    request_id: str
    model: str
    messages: tuple[ProviderMessage, ...]
    max_output_tokens: int = 1024
    temperature: float | None = None
    top_p: float | None = None
    thinking: bool = False
    reasoning_effort: ReasoningEffort | None = None
    tools: tuple[ProviderToolDefinition, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id cannot be empty")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model cannot be empty")
        if not isinstance(self.messages, tuple):
            raise ValueError("messages must be a tuple")
        if not self.messages:
            raise ValueError("messages cannot be empty")
        if not all(isinstance(message, ProviderMessage) for message in self.messages):
            raise ValueError("messages must contain ProviderMessage values")
        if not isinstance(self.tools, tuple):
            raise ValueError("tools must be a tuple")
        if not all(isinstance(tool, ProviderToolDefinition) for tool in self.tools):
            raise ValueError("tools must contain ProviderToolDefinition values")
        if isinstance(self.max_output_tokens, bool) or not isinstance(
            self.max_output_tokens, int
        ) or not 1 <= self.max_output_tokens <= 65_536:
            raise ValueError("max_output_tokens must be between 1 and 65536")
        if not isinstance(self.thinking, bool):
            raise ValueError("thinking must be a boolean")
        if self.reasoning_effort not in {None, "low", "high", "max"}:
            raise ValueError("reasoning_effort must be low, high, or max")
        if self.reasoning_effort is not None and not self.thinking:
            raise ValueError("reasoning_effort requires thinking")
        for name, value in (("temperature", self.temperature), ("top_p", self.top_p)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise ValueError(f"{name} must be numeric")
            if value is not None and not isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.temperature is not None and not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if self.top_p is not None and not 0 <= self.top_p <= 1:
            raise ValueError("top_p must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class ProviderEvent:
    kind: ProviderEventKind
    text: str | None = None
    tool_call: ProviderToolCallFragment | None = None
    usage: ProviderUsage | None = None
    finish_reason: str | None = None
    resolved_model: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {
            "text_delta",
            "reasoning_delta",
            "tool_call_delta",
            "usage",
            "done",
        }:
            raise ValueError("Unsupported provider event kind")
        if self.kind in {"text_delta", "reasoning_delta"} and self.text is None:
            raise ValueError(f"{self.kind} requires text")
        if self.kind == "tool_call_delta" and self.tool_call is None:
            raise ValueError("tool_call_delta requires a fragment")
        if self.kind == "usage" and self.usage is None:
            raise ValueError("usage event requires usage")


class ProviderErrorCategory(StrEnum):
    AUTHENTICATION = "authentication"
    PAYMENT_REQUIRED = "payment_required"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    INVALID_REQUEST = "invalid_request"
    PROTOCOL = "protocol"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


_SAFE_ERROR_MESSAGES: Mapping[ProviderErrorCategory, str] = {
    ProviderErrorCategory.AUTHENTICATION: "Provider authentication failed",
    ProviderErrorCategory.PAYMENT_REQUIRED: "Provider balance is insufficient",
    ProviderErrorCategory.RATE_LIMIT: "Provider rate limit reached",
    ProviderErrorCategory.TIMEOUT: "Provider request timed out",
    ProviderErrorCategory.UNAVAILABLE: "Provider is temporarily unavailable",
    ProviderErrorCategory.INVALID_REQUEST: "Provider rejected the request",
    ProviderErrorCategory.PROTOCOL: "Provider returned an invalid stream",
    ProviderErrorCategory.CANCELLED: "Provider request was cancelled",
    ProviderErrorCategory.UNKNOWN: "Provider request failed",
}


class ProviderError(Exception):
    """A stable, sanitized provider-domain failure."""

    def __init__(
        self,
        category: ProviderErrorCategory,
        *,
        code: str,
        retryable: bool,
        status_code: int | None = None,
    ) -> None:
        if not isinstance(category, ProviderErrorCategory):
            raise ValueError("category must be a ProviderErrorCategory")
        if not isinstance(code, str) or fullmatch(r"[a-z0-9_]{1,64}", code) is None:
            raise ValueError("code must be a stable lowercase identifier")
        if not isinstance(retryable, bool):
            raise ValueError("retryable must be a boolean")
        if status_code is not None and (
            isinstance(status_code, bool)
            or not isinstance(status_code, int)
            or not 100 <= status_code <= 599
        ):
            raise ValueError("status_code must be a valid HTTP status")
        self.category = category
        self.code = code
        self.retryable = retryable
        self.status_code = status_code
        super().__init__(_SAFE_ERROR_MESSAGES[category])


@dataclass(slots=True)
class _ToolAssembly:
    """Internal streaming state for validating tool fragment order."""

    id: str
    name: str
    arguments: list[str] = field(default_factory=list)

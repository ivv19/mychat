"""Deterministic, provider-neutral request size estimation."""

from __future__ import annotations

import json
from collections.abc import Mapping

from mychat.providers.types import ProviderRequest

MAX_PUBLIC_TOOL_SCHEMA_BYTES = 1_000_000
REQUEST_WRAPPER_OVERHEAD_BYTES = 1_024


class SerializedJSONTooLarge(ValueError):
    """Raised as soon as a bounded JSON encoding crosses its byte limit."""


def serialized_json_utf8_size(
    value: object,
    *,
    max_bytes: int | None = None,
) -> int:
    """Count a deterministic conservative JSON encoding without materializing it."""

    if max_bytes is not None and max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    encoder = json.JSONEncoder(ensure_ascii=True, sort_keys=True)
    total = 0
    try:
        for chunk in encoder.iterencode(value):
            total += len(chunk.encode("utf-8"))
            if max_bytes is not None and total > max_bytes:
                raise SerializedJSONTooLarge(
                    f"serialized JSON exceeds {max_bytes} bytes"
                )
    except SerializedJSONTooLarge:
        raise
    except (RecursionError, TypeError, ValueError) as exc:
        raise ValueError("value must be bounded JSON") from exc
    return total


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def estimate_request_input_tokens(request: ProviderRequest) -> int:
    """Return a byte-based conservative upper bound for provider input tokens."""

    envelope = {
        "request_id": request.request_id,
        "model": request.model,
        "messages": [
            {
                "role": message.role,
                "content": message.content,
                "name": message.name,
                "tool_call_id": message.tool_call_id,
                **(
                    {
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.arguments,
                                },
                            }
                            for call in message.tool_calls
                        ],
                    }
                    if message.tool_calls
                    else {}
                ),
            }
            for message in request.messages
        ],
        "max_tokens": request.max_output_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "thinking": {
            "type": "enabled" if request.thinking else "disabled",
        },
        "temperature": request.temperature,
        "top_p": request.top_p,
        "reasoning_effort": request.reasoning_effort,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": _thaw_json(tool.parameters),
                },
            }
            for tool in request.tools
        ],
    }
    serialized_bytes = serialized_json_utf8_size(envelope)
    return max(1, serialized_bytes + REQUEST_WRAPPER_OVERHEAD_BYTES)

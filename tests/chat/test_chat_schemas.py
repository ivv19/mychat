from __future__ import annotations

from datetime import UTC

import pytest
from pydantic import ValidationError

from mychat.chat.schemas import (
    BudgetPolicyUpdate,
    ChatStreamInput,
    OpenAIChatCompletionInput,
)


def test_internal_chat_input_normalizes_aware_time_and_validates_iana_zone() -> None:
    data = ChatStreamInput.model_validate(
        {
            "message": "hello",
            "client_at": "2026-07-23T10:00:00+08:00",
            "timezone": "Asia/Shanghai",
            "mode": "work",
            "complexity": "complex",
            "thinking": True,
            "reasoning_effort": "low",
            "cloud_allowed": False,
        }
    )

    assert data.client_at.tzinfo is UTC
    assert data.client_at.isoformat() == "2026-07-23T02:00:00+00:00"
    assert data.reasoning_effort == "low"
    assert data.cloud_allowed is False

    unspecified = ChatStreamInput.model_validate(
        {
            "message": "hello",
            "client_at": "2026-07-23T10:00:00Z",
            "timezone": "UTC",
        }
    )
    assert unspecified.mode is None
    assert unspecified.thinking is None

    for field, value in (
        ("client_at", "2026-07-23T10:00:00"),
        ("timezone", "not/a-zone"),
    ):
        payload = {
            "message": "hello",
            "client_at": "2026-07-23T10:00:00+08:00",
            "timezone": "Asia/Shanghai",
        }
        payload[field] = value
        with pytest.raises(ValidationError):
            ChatStreamInput.model_validate(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("thinking", 1),
        ("cloud_allowed", "false"),
        ("cloud_allowed", 0),
        ("max_tokens", True),
        ("temperature", False),
        ("top_p", "0.5"),
    ],
)
def test_internal_chat_input_rejects_dangerous_coercions(
    field: str, value: object
) -> None:
    payload = {
        "message": "hello",
        "client_at": "2026-07-23T10:00:00Z",
        "timezone": "UTC",
        field: value,
    }
    with pytest.raises(ValidationError):
        ChatStreamInput.model_validate(payload)


def test_openai_shape_is_strict_and_translates_supported_tool_definitions() -> None:
    data = OpenAIChatCompletionInput.model_validate(
        {
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "cloud_allowed": False,
            "thinking": True,
            "reasoning_effort": "low",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Look up local data",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                        },
                    },
                }
            ],
        }
    )

    assert data.stream_options is not None
    assert data.stream_options.include_usage is True
    assert data.cloud_allowed is False
    assert data.reasoning_effort == "low"
    assert data.provider_tools()[0].name == "lookup"

    with pytest.raises(ValidationError):
        OpenAIChatCompletionInput.model_validate(
            {
                "model": "deepseek-v4-flash",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": 1,
            }
        )


def test_openai_shape_rejects_oversized_combined_tool_schema() -> None:
    with pytest.raises(ValidationError, match="tool definitions exceed"):
        OpenAIChatCompletionInput.model_validate(
            {
                "model": "deepseek-v4-flash",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "first_large_schema",
                            "parameters": {
                                "type": "object",
                                "description": "x" * 600_000,
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "second_large_schema",
                            "parameters": {
                                "type": "object",
                                "description": "y" * 600_000,
                            },
                        },
                    },
                ],
            }
        )


def test_budget_public_contract_has_no_client_controlled_audit_timestamp() -> None:
    with pytest.raises(ValidationError):
        BudgetPolicyUpdate.model_validate(
            {
                "hard_override": True,
                "actor": "user",
                "at": "2020-01-01T00:00:00Z",
            }
        )

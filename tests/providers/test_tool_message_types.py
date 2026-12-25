"""Provider tool-call message contract: round-trip-safe and role-constrained."""

from __future__ import annotations

import pytest

from mychat.providers.types import ProviderMessage, ProviderToolCall


def call(*, id: str = "call_1", name: str = "post_note", arguments: str = "{}") -> ProviderToolCall:
    return ProviderToolCall(id=id, name=name, arguments=arguments)


def test_provider_tool_call_validates_fields() -> None:
    with pytest.raises(ValueError):
        ProviderToolCall(id="", name="post_note", arguments="{}")
    with pytest.raises(ValueError):
        ProviderToolCall(id="call_1", name="  ", arguments="{}")
    with pytest.raises(ValueError):
        ProviderToolCall(id="call_1", name="post_note", arguments=42)  # type: ignore[arg-type]
    assert call().id == "call_1"
    assert call().name == "post_note"
    assert call().arguments == "{}"


def test_assistant_message_allows_null_content_with_tool_calls() -> None:
    message = ProviderMessage(
        role="assistant",
        content=None,
        tool_calls=(call(id="a"), call(id="b")),
    )
    assert message.content is None
    assert len(message.tool_calls) == 2
    with pytest.raises(ValueError):
        ProviderMessage(role="assistant", content=None)


def test_system_and_user_require_content_and_reject_tool_metadata() -> None:
    ProviderMessage(role="user", content="hello")
    with pytest.raises(ValueError):
        ProviderMessage(role="user", content=None)
    with pytest.raises(ValueError):
        ProviderMessage(role="user", content="hello", tool_calls=(call(),))
    with pytest.raises(ValueError):
        ProviderMessage(role="system", content="x", tool_call_id="t1")


def test_assistant_rejects_tool_call_id_but_allows_plain_text() -> None:
    ProviderMessage(role="assistant", content="plain text")
    with pytest.raises(ValueError):
        ProviderMessage(
            role="assistant",
            content="x",
            tool_call_id="t1",
        )


def test_tool_message_requires_content_and_call_id_and_no_calls() -> None:
    message = ProviderMessage(
        role="tool", content="result", tool_call_id="call_1"
    )
    assert message.tool_call_id == "call_1"
    with pytest.raises(ValueError):
        ProviderMessage(role="tool", content=None, tool_call_id="call_1")
    with pytest.raises(ValueError):
        ProviderMessage(role="tool", content="result")
    with pytest.raises(ValueError):
        ProviderMessage(
            role="tool",
            content="result",
            tool_call_id="call_1",
            tool_calls=(call(),),
        )
"""Prompt assembly keeps complete OpenAI tool round trips intact."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from mychat.chat.models import ChatMessage
from mychat.chat.prompt import PromptAssembler


def message(
    *,
    role: str,
    content: str | None,
    tool_call_id: str | None = None,
    tool_calls: list[dict[str, object]] | None = None,
    provider_visible: bool = True,
) -> ChatMessage:
    return ChatMessage(
        id=uuid4(),
        conversation_id=uuid4(),
        role=role,
        content=content,
        tool_call_id=tool_call_id,
        tool_calls=tool_calls,
        client_at=datetime(2026, 8, 1, 8, tzinfo=UTC),
        timezone="UTC",
        provider_visible=provider_visible,
    )


def call(*, id: str = "call_1", name: str = "post_note", arguments: str = "{}") -> dict[str, object]:
    return {
        "id": id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def assemble(history: list[ChatMessage], *, current: str = "please post a note"):
    return PromptAssembler().assemble(
        current_message=current,
        history=history,
        persona={},
        emotion={},
        memories=[],
        now_utc=datetime(2026, 8, 1, 8, tzinfo=UTC),
        local_timezone="UTC",
        trust="cloud",
    )


def test_assemble_preserves_assistant_tool_calls_and_tool_results() -> None:
    history = [
        message(role="user", content="please post a note"),
        message(
            role="assistant",
            content=None,
            tool_calls=[call(id="a"), call(id="b")],
        ),
        message(role="tool", content="first", tool_call_id="a"),
        message(role="tool", content="second", tool_call_id="b"),
    ]
    messages = assemble(history)
    roles = [item.role for item in messages]
    assert roles == ["system", "user", "assistant", "tool", "tool"]
    assistant = messages[2]
    assert assistant.content is None
    assert [item.id for item in assistant.tool_calls] == ["a", "b"]
    assert [item.name for item in assistant.tool_calls] == ["post_note", "post_note"]
    assert messages[3].role == "tool"
    assert messages[3].tool_call_id == "a"
    assert messages[3].content == "first"
    # the provider prompt tail is the last tool result, not a re-sent user turn
    assert messages[-1].role == "tool"
    assert messages[-1].tool_call_id == "b"
    assert messages[-1].content == "second"


def test_assemble_plain_history_still_ends_with_user() -> None:
    history = [
        message(role="user", content="hello"),
        message(role="assistant", content="hi there"),
    ]
    messages = assemble(history, current="hello")
    assert messages[-1].role == "user"
    assert messages[-1].content.startswith("hello")


def test_assemble_tool_tail_keeps_full_sequence_beyond_history_window() -> None:
    assembler = PromptAssembler(max_history_messages=2)
    history = [
        *[message(role="user", content="outside window") for _ in range(40)],
        message(role="assistant", content="recent"),
        message(role="user", content="older"),
        message(role="user", content="please post a note"),
        message(
            role="assistant",
            content=None,
            tool_calls=[call(id="a")],
        ),
        message(role="tool", content="result", tool_call_id="a"),
    ]
    messages = assembler.assemble(
        current_message="please post a note",
        history=history,
        persona={},
        emotion={},
        memories=[],
        now_utc=datetime(2026, 8, 1, 8, tzinfo=UTC),
        local_timezone="UTC",
        trust="cloud",
    )
    roles = [item.role for item in messages]
    # the tool tail pulls the full sequence back into context even though
    # the history window would otherwise cut the assistant proposal
    assert roles == ["system", "assistant", "user", "user", "assistant", "tool"]
    assert not any("outside window" in (item.content or "") for item in messages)
    assert [item.id for item in messages[-2].tool_calls] == ["a"]
    assert messages[-1].tool_call_id == "a"


def test_sensitive_tool_content_rejects_whole_request_without_echo() -> None:
    secret = "sk-TOOL_SECRET_123"
    history = [
        message(role="user", content="post it"),
        message(
            role="assistant",
            content=None,
            tool_calls=[call(id="a", arguments=f'{{"target":"{secret}"}}')],
        ),
        message(role="tool", content="ok", tool_call_id="a"),
    ]
    with pytest.raises(ValueError, match="sensitive tool") as caught:
        assemble(history)
    assert secret not in str(caught.value)

    history2 = [
        message(role="user", content="post it"),
        message(
            role="assistant",
            content=None,
            tool_calls=[call(id="a")],
        ),
        message(role="tool", content=f"done {secret}", tool_call_id="a"),
    ]
    with pytest.raises(ValueError, match="sensitive tool") as caught:
        assemble(history2)
    assert secret not in str(caught.value)


def test_plain_sensitive_assistant_text_is_omitted_not_rejected() -> None:
    history = [
        message(role="user", content="hello"),
        message(role="assistant", content="token sk-PLAIN_SECRET here"),
    ]
    messages = assemble(history, current="hello")
    rendered = "\n".join(item.content or "" for item in messages)
    assert "sk-PLAIN_SECRET" not in rendered
    assert messages[-1].role == "user"

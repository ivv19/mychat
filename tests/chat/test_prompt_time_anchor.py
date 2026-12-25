"""Time anchoring: readable clock in the system prompt and per-message stamps."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from mychat.chat.models import ChatMessage
from mychat.chat.prompt import PromptAssembler
from mychat.memory.models import Memory


def message(
    *,
    role: str,
    content: str | None,
    client_at: datetime,
    timezone: str = "Asia/Shanghai",
    tool_call_id: str | None = None,
    tool_calls: list[dict[str, object]] | None = None,
) -> ChatMessage:
    return ChatMessage(
        id=uuid4(),
        conversation_id=uuid4(),
        role=role,
        content=content,
        tool_call_id=tool_call_id,
        tool_calls=tool_calls,
        client_at=client_at,
        timezone=timezone,
        provider_visible=True,
    )


def assemble(history: list[ChatMessage], *, current: str = "hello again"):
    return PromptAssembler().assemble(
        current_message=current,
        history=history,
        persona={},
        emotion={},
        memories=[],
        now_utc=datetime(2026, 7, 1, tzinfo=UTC),
        local_timezone="Asia/Shanghai",
        trust="cloud",
    )


def test_system_prompt_is_static_and_tail_anchors_readable_local_time() -> None:
    messages = assemble([])
    system = messages[0].content
    assert "Today is" not in system
    assert "Current UTC time" not in system
    tail = messages[-1].content
    expected_weekday = datetime(2026, 7, 1, tzinfo=UTC).astimezone(
        __import__("zoneinfo").ZoneInfo("Asia/Shanghai")
    ).strftime("%A")
    assert f"Today is {expected_weekday}, 2026-07-01" in tail
    assert "08:00:00" in tail
    assert "Asia/Shanghai" in tail
    assert "UTC+0800" in tail


def test_history_messages_carry_wall_clock_anchor() -> None:
    history = [
        message(
            role="user",
            content="hello",
            client_at=datetime(2026, 7, 1, 0, 0, tzinfo=UTC),
        ),
        message(
            role="assistant",
            content="hi there",
            client_at=datetime(2026, 7, 1, 0, 0, 5, tzinfo=UTC),
        ),
    ]
    messages = assemble(history)
    assert messages[1].content == "[2026-07-01 08:00] hello"
    assert messages[2].content == "[2026-07-01 08:00] hi there"
    assert messages[-1].content.startswith("hello again")


def test_sqlite_utc_history_crosses_midnight_in_original_zone() -> None:
    messages = assemble([
        message(role="user", content="yesterday", client_at=datetime(2026, 6, 30, 17, 15))
    ])
    assert messages[1].content == "[2026-07-01 01:15] yesterday"


def test_current_turn_is_never_stamped() -> None:
    history = [
        message(
            role="user",
            content="hello",
            client_at=datetime(2026, 7, 1, 0, 0, tzinfo=UTC),
        ),
    ]
    messages = assemble(history)
    assert messages[-1].role == "user"
    assert messages[-1].content.startswith("hello again")


def test_tool_messages_are_not_stamped() -> None:
    history = [
        message(
            role="user",
            content="post it",
            client_at=datetime(2026, 7, 1, 0, 0, tzinfo=UTC),
        ),
        message(
            role="assistant",
            content=None,
            client_at=datetime(2026, 7, 1, 0, 0, 1, tzinfo=UTC),
            tool_calls=[
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "post_note", "arguments": "{}"},
                }
            ],
        ),
        message(
            role="tool",
            content="ok",
            client_at=datetime(2026, 7, 1, 0, 0, 2, tzinfo=UTC),
            tool_call_id="a",
        ),
    ]
    messages = assemble(history, current="post it")
    assert messages[2].content is None
    assert messages[3].content == "ok"


def test_missing_or_invalid_time_is_left_untouched() -> None:
    history = [
        message(
            role="user",
            content="hello",
            client_at=datetime(2026, 7, 1, 0, 0, tzinfo=UTC),
            timezone="Not/AZone",
        ),
    ]
    messages = assemble(history)
    assert messages[1].content == "hello"

def test_memories_carry_saved_date_and_conflict_rule() -> None:
    memories = [
        Memory(
            kind="preference",
            content="user likes blue",
            normalized_content="user likes blue",
            evidence=[],
            confidence=0.9,
            status="confirmed",
            privacy="cloud",
            valid_from=datetime(2026, 8, 10, tzinfo=UTC),
        ),
        Memory(
            kind="preference",
            content="user likes purple",
            normalized_content="user likes purple",
            evidence=[],
            confidence=0.9,
            status="confirmed",
            privacy="cloud",
            valid_from=datetime(2026, 8, 13, tzinfo=UTC),
        ),
    ]
    messages = PromptAssembler().assemble(
        current_message="what color do I like?",
        history=[],
        persona={},
        emotion={},
        memories=memories,
        now_utc=datetime(2026, 8, 13, tzinfo=UTC),
        local_timezone="Asia/Shanghai",
        trust="cloud",
    )
    system = messages[0].content
    assert "user likes" not in system
    assert '"content":"user likes blue","saved_utc":"2026-08-10"' in messages[-1].content
    assert '"content":"user likes purple","saved_utc":"2026-08-13"' in messages[-1].content
    assert "prefer the most recently saved one" in system
    assert "latest message always overrides older memories" in system


def test_memory_without_valid_date_still_lists() -> None:
    memory_item = Memory(
        kind="fact",
        content="plain fact",
        normalized_content="plain fact",
        evidence=[],
        confidence=0.5,
        status="confirmed",
        privacy="cloud",
    )
    messages = PromptAssembler().assemble(
        current_message="hi",
        history=[],
        persona={},
        emotion={},
        memories=[memory_item],
        now_utc=datetime(2026, 8, 13, tzinfo=UTC),
        local_timezone="UTC",
        trust="cloud",
    )
    assert '"content":"plain fact","saved_utc":"unknown date"' in messages[-1].content

def test_mind_state_absent_by_default() -> None:
    messages = assemble([])
    assert "XinChao state" not in messages[0].content
    assert "XinChao state" not in messages[-1].content


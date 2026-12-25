"""Tool-call persistence: ChatStore metadata and provider-message seeding."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi import HTTPException
from sqlalchemy import select

from mychat.chat.models import ChatMessage
from mychat.chat.service import ChatStore, ChatTurnService
from mychat.providers.types import ProviderMessage, ProviderToolCall


def tool_call(*, id: str = "call_1", name: str = "post_note", arguments: str = "{}") -> ProviderToolCall:
    return ProviderToolCall(id=id, name=name, arguments=arguments)


@pytest.mark.asyncio
async def test_append_assistant_tool_calls_with_null_content(session) -> None:
    store = ChatStore(session)
    conversation = await store.create_conversation(mode="mixed")
    message = await store.append_message(
        conversation.id,
        role="assistant",
        content=None,
        client_at=datetime(2026, 8, 1, 8, tzinfo=UTC),
        timezone="UTC",
        tool_calls=[
            {"id": "call_1", "type": "function",
             "function": {"name": "post_note", "arguments": '{"target":"x"}'}},
        ],
    )
    assert message.content is None
    assert message.tool_calls == [
        {"id": "call_1", "type": "function",
         "function": {"name": "post_note", "arguments": '{"target":"x"}'}},
    ]
    reloaded = await session.get(ChatMessage, message.id)
    assert reloaded.content is None
    assert reloaded.tool_calls is not None


@pytest.mark.asyncio
async def test_append_tool_result_with_call_id(session) -> None:
    store = ChatStore(session)
    conversation = await store.create_conversation(mode="mixed")
    message = await store.append_message(
        conversation.id,
        role="tool",
        content="result text",
        client_at=datetime(2026, 8, 1, 8, tzinfo=UTC),
        timezone="UTC",
        tool_call_id="call_1",
    )
    assert message.tool_call_id == "call_1"


@pytest.mark.asyncio
async def test_append_rejects_role_metadata_violations(session) -> None:
    store = ChatStore(session)
    conversation = await store.create_conversation(mode="mixed")
    with pytest.raises(HTTPException):
        await store.append_message(
            conversation.id,
            role="user",
            content="x",
            client_at=datetime(2026, 8, 1, 8, tzinfo=UTC),
            timezone="UTC",
            tool_call_id="call_1",
        )
    with pytest.raises(HTTPException):
        await store.append_message(
            conversation.id,
            role="tool",
            content="x",
            client_at=datetime(2026, 8, 1, 8, tzinfo=UTC),
            timezone="UTC",
        )
    with pytest.raises(HTTPException):
        await store.append_message(
            conversation.id,
            role="assistant",
            content=None,
            client_at=datetime(2026, 8, 1, 8, tzinfo=UTC),
            timezone="UTC",
        )
    with pytest.raises(HTTPException):
        await store.append_message(
            conversation.id,
            role="tool",
            content=None,
            client_at=datetime(2026, 8, 1, 8, tzinfo=UTC),
            timezone="UTC",
            tool_call_id="call_1",
        )


@pytest.mark.asyncio
async def test_persist_provider_messages_keeps_round_trip_and_user_seed(session) -> None:
    service = ChatTurnService(session, user_timezone="UTC")
    seed = await service.persist_provider_messages(
        messages=(
            ProviderMessage(role="user", content="please post a note"),
            ProviderMessage(
                role="assistant",
                content=None,
                tool_calls=(tool_call(id="a"), tool_call(id="b")),
            ),
            ProviderMessage(
                role="tool", content="first", tool_call_id="a"
            ),
            ProviderMessage(
                role="tool", content="second", tool_call_id="b"
            ),
        ),
        timezone="UTC",
    )
    # routing seed uses the last user content, not the tool tail
    assert seed.current_message == "please post a note"
    store = ChatStore(session)
    history = await store.history(seed.conversation_id)
    assert [item.role for item in history] == [
        "user", "assistant", "tool", "tool",
    ]
    assert history[1].content is None
    assert [call["id"] for call in history[1].tool_calls] == ["a", "b"]
    assert history[2].tool_call_id == "a"
    assert history[2].content == "first"
    assert history[3].tool_call_id == "b"
    assert history[3].content == "second"
    assert seed.user_message_id == history[0].id


@pytest.mark.asyncio
async def test_persist_provider_messages_rejects_missing_user(session) -> None:
    service = ChatTurnService(session, user_timezone="UTC")
    with pytest.raises(HTTPException):
        await service.persist_provider_messages(
            messages=(
                ProviderMessage(
                    role="assistant",
                    content=None,
                    tool_calls=(tool_call(id="a"),),
                ),
                ProviderMessage(role="tool", content="x", tool_call_id="a"),
            ),
            timezone="UTC",
        )
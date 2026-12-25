"""Early-conversation compression into memory summaries."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select

from mychat.chat.compress import (
    KEEP_RECENT_MESSAGES,
    messages_to_compress,
    should_compress,
    summarize_messages,
    uncompressed_messages,
)
from mychat.chat.models import ChatMessage, Conversation
from mychat.chat.service import ChatStore, ChatTurnService
from mychat.memory.models import Memory
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import ProviderEvent, ProviderRequest


class StubLocalProvider:
    name = "local_llama"

    async def stream(self, request: ProviderRequest):
        del request
        if False:
            yield ProviderEvent(kind="done")


def routed_service(session) -> ChatTurnService:
    registry = ProviderRegistry()
    registry.register(StubLocalProvider(), models=("local-qwen3-8b",))
    return ChatTurnService(
        session,
        user_timezone="Asia/Shanghai",
        provider_registry=registry,
    )


def message(content: str, at: datetime) -> ChatMessage:
    return ChatMessage(
        conversation_id=None,
        role="user" if content.endswith("u") else "assistant",
        content=content,
        client_at=at,
        timezone="UTC",
        provider_visible=True,
    )


def test_should_compress_thresholds() -> None:
    base = datetime(2026, 8, 1, tzinfo=UTC)
    short = [message(f"m{i}u", base + timedelta(minutes=i)) for i in range(10)]
    assert should_compress(short) is False

    long = [
        message(f"m{i}u", base + timedelta(minutes=i))
        for i in range(45)
    ]
    assert should_compress(long) is True
    assert len(messages_to_compress(long)) == 45 - KEEP_RECENT_MESSAGES
    assert len(uncompressed_messages(long, None)) == 45 - KEEP_RECENT_MESSAGES


def test_uncompressed_messages_respects_marker() -> None:
    base = datetime(2026, 8, 1, tzinfo=UTC)
    history = [
        message(f"m{i}u", base + timedelta(minutes=i))
        for i in range(45)
    ]
    marker = base + timedelta(minutes=10)
    remaining = uncompressed_messages(history, marker)
    assert remaining
    assert all(item.client_at > marker for item in remaining)


def test_summarize_messages_bounds_length() -> None:
    base = datetime(2026, 8, 1, tzinfo=UTC)
    history = [
        message(f"line-{index} " + "x" * 200 + "u", base + timedelta(minutes=index))
        for index in range(40)
    ]
    summary = summarize_messages(history)
    assert summary
    assert len(summary) <= 901
    assert "用户:" in summary


@pytest.mark.asyncio
async def test_prepare_compresses_long_conversation_into_memory(session) -> None:
    store = ChatStore(session)
    conversation = await store.create_conversation(mode="mixed")
    base = datetime(2026, 8, 1, tzinfo=UTC)
    for index in range(44):
        role = "user" if index % 2 == 0 else "assistant"
        if index == 4:
            await routed_service(session).persist_user(
                conversation_id=conversation.id,
                message="private silent request",
                client_at=base + timedelta(minutes=index),
                timezone="UTC",
                mode=None,
                memory_mode="silent",
            )
            continue
        await store.append_message(
            conversation.id,
            role=role,
            content={2: "请别记住，机密内容", 3: "好的，机密内容"}.get(index, f"early-{index}"),
            client_at=base + timedelta(minutes=index),
            timezone="UTC",
            provider_visible=True,
        )
    service = routed_service(session)
    seed = await service.persist_user(
        conversation_id=conversation.id,
        message="current question",
        client_at=base + timedelta(minutes=45),
        timezone="Asia/Shanghai",
        mode=None,
    )
    prepared = await service.prepare(
        seed,
        request_id="compress-req",
        complexity="simple",
        model=None,
        cloud_allowed=False,
        thinking=None,
        reasoning_effort=None,
        max_output_tokens=64,
    )

    assert "early-0" not in prepared.request.messages[0].content
    assert '"summary":' in prepared.request.messages[-1].content
    assert "early-0" in prepared.request.messages[-1].content
    assert "机密内容" not in prepared.request.messages[-1].content

    stored_memory = await session.scalar(
        select(Memory).where(
            Memory.kind == "experience",
            Memory.conversation_id == str(conversation.id),
        )
    )
    assert stored_memory is not None
    assert stored_memory.privacy == "private_local"
    assert stored_memory.status == "confirmed"
    assert "机密内容" not in stored_memory.content
    assert "private silent request" not in stored_memory.content
    assert "early-5" not in stored_memory.content

    await session.refresh(conversation)
    assert conversation.compressed_until_at is not None
    marker = conversation.compressed_until_at
    compressed_span = await session.scalar(
        select(func.count())
        .select_from(ChatMessage)
        .where(
            ChatMessage.conversation_id == conversation.id,
            ChatMessage.client_at <= marker,
        )
    )
    assert compressed_span == 25

    # second prepare must not re-compress already compacted messages
    seed2 = await service.persist_user(
        conversation_id=conversation.id,
        message="another question",
        client_at=base + timedelta(minutes=46),
        timezone="Asia/Shanghai",
        mode=None,
    )
    prepared2 = await service.prepare(
        seed2,
        request_id="compress-req-2",
        complexity="simple",
        model=None,
        cloud_allowed=False,
        thinking=None,
        reasoning_effort=None,
        max_output_tokens=64,
    )
    # No re-compaction happened, but the stored summary is reused from
    # memory and injected via the early-summary path on the next turn.
    assert '"summary":' in prepared2.request.messages[-1].content
    assert "early-0" in prepared2.request.messages[-1].content
    count = await session.scalar(
        select(func.count()).select_from(Memory).where(
            Memory.kind == "experience",
            Memory.conversation_id == str(conversation.id),
        )
    )
    assert count == 1

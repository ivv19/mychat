from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from fastapi import HTTPException
from sqlalchemy import func, select

from mychat.chat.models import ChatMessage, UsageRecord
from mychat.chat.service import ChatStore, ChatTurnService
from mychat.memory.schemas import MemoryCreate
from mychat.memory.service import MemoryService
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import (
    ProviderEvent,
    ProviderRequest,
    ProviderUsage,
)


class StubProvider:
    def __init__(self, name: str) -> None:
        self.name = name

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        del request
        if False:
            yield ProviderEvent(kind="done")


def routed_service(
    session,
    *,
    user_timezone: str,
    local: bool = False,
) -> ChatTurnService:
    registry = ProviderRegistry()
    if local:
        registry.register(
            StubProvider("local_llama"),
            models=("local-qwen3-8b",),
        )
    else:
        registry.register(StubProvider("deepseek"))
    return ChatTurnService(
        session,
        user_timezone=user_timezone,
        provider_registry=registry,
    )


@pytest.mark.asyncio
async def test_prepare_reuses_existing_mode_and_explicit_thinking(session) -> None:
    store = ChatStore(session)
    conversation = await store.create_conversation(mode="work")
    service = routed_service(session, user_timezone="Asia/Shanghai")
    seed = await service.persist_user(
        conversation_id=conversation.id,
        message="solve this",
        client_at=datetime(2026, 7, 23, tzinfo=UTC),
        timezone="Asia/Shanghai",
        mode=None,
    )
    prepared = await service.prepare(
        seed,
        request_id="req-canonical",
        complexity="complex",
        model="deepseek-v4-pro",
        cloud_allowed=True,
        thinking=True,
        reasoning_effort=None,
        max_output_tokens=100,
    )

    assert seed.mode == "work"
    assert prepared.request.model == "deepseek-v4-pro"
    assert prepared.request.thinking is True
    assert prepared.request.messages[-1].content.startswith("solve this")
    assert prepared.reservation.record.status == "reserved"


@pytest.mark.asyncio
async def test_prepare_rejects_retired_deepseek_model_names(session) -> None:
    service = routed_service(session, user_timezone="UTC")
    seed = await service.persist_user(
        conversation_id=None,
        message="solve this",
        client_at=datetime(2026, 7, 26, tzinfo=UTC),
        timezone="UTC",
        mode="work",
    )

    with pytest.raises(HTTPException) as rejected:
        await service.prepare(
            seed,
            request_id="req-retired-model",
            complexity="complex",
            model="deepseek-reasoner",
            cloud_allowed=True,
            thinking=None,
            reasoning_effort=None,
            max_output_tokens=100,
        )

    assert rejected.value.status_code == 422
    assert "retired on 2026-07-24" in rejected.value.detail


@pytest.mark.asyncio
async def test_new_turn_defaults_to_mixed_and_complex_explicit_work_uses_pro(session) -> None:
    service = routed_service(session, user_timezone="UTC")
    mixed_seed = await service.persist_user(
        conversation_id=None,
        message="simple",
        client_at=datetime(2026, 7, 23, tzinfo=UTC),
        timezone="UTC",
        mode=None,
    )
    assert mixed_seed.mode == "mixed"

    work_seed = await service.persist_user(
        conversation_id=None,
        message="complex",
        client_at=datetime(2026, 7, 23, tzinfo=UTC),
        timezone="UTC",
        mode="work",
    )
    prepared = await service.prepare(
        work_seed,
        request_id="req-pro",
        complexity="complex",
        model=None,
        cloud_allowed=True,
        thinking=None,
        reasoning_effort=None,
        max_output_tokens=50,
    )
    assert prepared.request.model == "deepseek-v4-pro"
    assert prepared.request.thinking is False


@pytest.mark.asyncio
async def test_success_is_atomic_and_repeated_completion_does_not_duplicate_charge_or_message(
    session,
) -> None:
    service = routed_service(session, user_timezone="UTC", local=True)
    memory = await MemoryService(session).create(
        MemoryCreate(kind="fact", content="Comet observatory"), auto_confirm=True
    )
    seed = await service.persist_user(
        conversation_id=None,
        message="Comet observatory",
        client_at=datetime(2026, 7, 23, tzinfo=UTC),
        timezone="UTC",
        mode=None,
    )
    prepared = await service.prepare(
        seed,
        request_id="req-complete",
        complexity=None,
        model=None,
        cloud_allowed=True,
        thinking=None,
        reasoning_effort=None,
        max_output_tokens=20,
    )
    usage = ProviderUsage(
        cache_hit_input_tokens=0,
        cache_miss_input_tokens=10,
        completion_tokens=4,
        reasoning_tokens=0,
        total_tokens=14,
    )

    assert prepared.request.model == "local-qwen3-8b"
    assert [item.id for item in prepared.applied_memories] == [memory.id]
    assert memory.recall_count == 0

    first = await service.complete(prepared, assistant_text="answer", usage=usage)
    second = await service.complete(prepared, assistant_text="answer", usage=usage)

    await session.refresh(memory)
    assert memory.recall_count == 1
    assert memory.last_recalled_at is not None
    assert first.id == second.id
    assert first.status == "succeeded"
    assert first.cost_cny == Decimal("0")
    assistant_count = await session.scalar(
        select(func.count()).select_from(ChatMessage).where(
            ChatMessage.conversation_id == seed.conversation_id,
            ChatMessage.role == "assistant",
        )
    )
    usage_count = await session.scalar(
        select(func.count()).select_from(UsageRecord).where(
            UsageRecord.provider_request_id == "req-complete"
        )
    )
    assert assistant_count == 1
    assert usage_count == 1
    assistant = await session.scalar(
        select(ChatMessage).where(ChatMessage.role == "assistant")
    )
    assert assistant is not None
    assert assistant.provider_request_id == "req-complete"


@pytest.mark.asyncio
async def test_failed_turn_retains_user_and_audit_estimate_but_no_partial_assistant(
    session,
) -> None:
    service = routed_service(session, user_timezone="UTC")
    memory = await MemoryService(session).create(
        MemoryCreate(kind="fact", content="persist me"), auto_confirm=True
    )
    seed = await service.persist_user(
        conversation_id=None,
        message="persist me",
        client_at=datetime(2026, 7, 23, tzinfo=UTC),
        timezone="UTC",
        mode=None,
    )
    prepared = await service.prepare(
        seed,
        request_id="req-failed",
        complexity=None,
        model=None,
        cloud_allowed=True,
        thinking=None,
        reasoning_effort=None,
        max_output_tokens=20,
    )
    estimate = prepared.reservation.record.reserved_cost_cny

    record = await service.fail(prepared)

    assert [item.id for item in prepared.applied_memories] == [memory.id]
    await session.refresh(memory)
    assert memory.recall_count == 0
    assert memory.last_recalled_at is None
    messages = await ChatStore(session).history(seed.conversation_id)
    assert [(message.role, message.content) for message in messages] == [
        ("user", "persist me")
    ]
    assert record.status == "failed"
    assert record.reserved_cost_cny == estimate
    assert record.estimated_input_tokens > 0


@pytest.mark.asyncio
async def test_completion_fails_closed_if_reserved_price_metadata_no_longer_matches(
    session,
) -> None:
    service = routed_service(session, user_timezone="UTC")
    seed = await service.persist_user(
        conversation_id=None,
        message="hello",
        client_at=datetime(2026, 7, 23, tzinfo=UTC),
        timezone="UTC",
        mode=None,
    )
    prepared = await service.prepare(
        seed,
        request_id="req-price-version",
        complexity=None,
        model=None,
        cloud_allowed=True,
        thinking=None,
        reasoning_effort=None,
        max_output_tokens=20,
    )
    prepared.reservation.record.price_table_version = "retired-price-table"
    await session.flush()
    usage = ProviderUsage(
        cache_hit_input_tokens=0,
        cache_miss_input_tokens=1,
        completion_tokens=1,
        reasoning_tokens=0,
        total_tokens=2,
    )

    with pytest.raises(HTTPException, match="pricing metadata"):
        await service.complete(prepared, assistant_text="answer", usage=usage)

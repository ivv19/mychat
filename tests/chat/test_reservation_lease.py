from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import func, select

from mychat.app import create_app
from mychat.chat.models import RESERVATION_TTL, ChatMessage, UsageRecord
from mychat.chat.openai_router import _collect_completion, _stream_completion
from mychat.chat.router import stream_internal_events
from mychat.chat.service import BudgetService, ChatTurnService, PreparedTurn, as_utc
from mychat.config import Settings
from mychat.db import Base
from mychat.providers.types import ProviderEvent, ProviderRequest, ProviderUsage


class BlockingSuccessfulProvider:
    name = "deepseek"

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False

    async def stream(self, request: ProviderRequest):
        try:
            self.started.set()
            await self.release.wait()
            yield ProviderEvent(
                kind="text_delta", text="complete", resolved_model=request.model
            )
            yield ProviderEvent(
                kind="usage",
                usage=ProviderUsage(
                    cache_hit_input_tokens=0,
                    cache_miss_input_tokens=2,
                    completion_tokens=1,
                    reasoning_tokens=0,
                    total_tokens=3,
                ),
                resolved_model=request.model,
            )
            yield ProviderEvent(
                kind="done", finish_reason="stop", resolved_model=request.model
            )
        finally:
            self.closed = True


class NeverStartProvider:
    name = "deepseek"

    def __init__(self) -> None:
        self.started = False

    async def stream(self, request: ProviderRequest):
        del request
        self.started = True
        if False:
            yield
        raise AssertionError("provider must not start after its reservation lease is lost")


class UsageAfterFirstDeltaProvider:
    name = "deepseek"

    def __init__(self) -> None:
        self.closed = False

    async def stream(self, request: ProviderRequest):
        try:
            yield ProviderEvent(
                kind="text_delta", text="partial", resolved_model=request.model
            )
            yield ProviderEvent(
                kind="usage",
                usage=ProviderUsage(
                    cache_hit_input_tokens=0,
                    cache_miss_input_tokens=2,
                    completion_tokens=1,
                    reasoning_tokens=0,
                    total_tokens=3,
                ),
                resolved_model=request.model,
            )
            yield ProviderEvent(
                kind="done", finish_reason="stop", resolved_model=request.model
            )
        finally:
            self.closed = True


async def _make_app(provider):
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            user_timezone="UTC",
            _env_file=None,
        ),
        provider=provider,
    )
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    return app


async def _prepare_expiring_turn(
    app,
    *,
    request_id: str,
    expires_in: timedelta = timedelta(seconds=1),
) -> PreparedTurn:
    now = datetime.now(UTC)
    async with app.state.database.session() as session:
        seed = await ChatTurnService(session, user_timezone="UTC").persist_user(
            conversation_id=None,
            message="lease test",
            client_at=now,
            timezone="UTC",
            mode="work",
        )
        await session.commit()
    async with app.state.database.session() as session:
        turn = await ChatTurnService(
            session,
            user_timezone="UTC",
            provider_registry=app.state.provider_registry,
            model_router=app.state.model_router,
        ).prepare(
            seed,
            request_id=request_id,
            complexity="complex",
            model=None,
            cloud_allowed=True,
            thinking=None,
            reasoning_effort=None,
            max_output_tokens=16,
            now_utc=now - RESERVATION_TTL + expires_in,
        )
        await session.commit()
        return turn


async def _reservation_expiry(app, usage_id: UUID) -> datetime:
    async with app.state.database.session() as session:
        record = await session.get(UsageRecord, usage_id)
        assert record is not None
        expires_at = as_utc(record.reservation_expires_at)
        assert expires_at is not None
        return expires_at


async def _wait_for_committed_renewal(app, turn: PreparedTurn) -> datetime:
    minimum = datetime.now(UTC) + timedelta(minutes=20)
    for _ in range(50):
        expires_at = await _reservation_expiry(app, turn.usage_id)
        if expires_at > minimum:
            return expires_at
        await asyncio.sleep(0.01)
    raise AssertionError("active reservation was not renewed in an independent transaction")


async def _consume_adapter(adapter: str, app, turn: PreparedTurn):
    if adapter == "internal":
        return [chunk async for chunk in stream_internal_events(app, turn)]
    if adapter == "openai_stream":
        return [
            chunk
            async for chunk in _stream_completion(
                app,
                turn,
                completion_id=turn.request.request_id,
                created=1,
                include_usage=True,
            )
        ]
    return await _collect_completion(
        app,
        turn,
        completion_id=turn.request.request_id,
        created=1,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", ["internal", "openai_stream", "openai_nonstream"])
async def test_active_stream_renews_in_independent_throttled_transactions(
    adapter: str,
) -> None:
    provider = BlockingSuccessfulProvider()
    app = await _make_app(provider)
    task: asyncio.Task[object] | None = None
    try:
        turn = await _prepare_expiring_turn(
            app, request_id=f"lease-{adapter}"
        )
        task = asyncio.create_task(_consume_adapter(adapter, app, turn))
        await asyncio.wait_for(provider.started.wait(), timeout=1)

        renewed_expiry = await _wait_for_committed_renewal(app, turn)
        await asyncio.sleep(0.05)
        assert await _reservation_expiry(app, turn.usage_id) == renewed_expiry

        provider.release.set()
        await asyncio.wait_for(task, timeout=1)
        assert provider.closed is True
        async with app.state.database.session() as session:
            record = await session.get(UsageRecord, turn.usage_id)
            assistant_count = await session.scalar(
                select(func.count()).select_from(ChatMessage).where(
                    ChatMessage.conversation_id == turn.conversation_id,
                    ChatMessage.role == "assistant",
                )
            )
        assert record is not None
        assert record.status == "succeeded"
        assert assistant_count == 1
    finally:
        provider.release.set()
        if task is not None and not task.done():
            await asyncio.wait_for(task, timeout=1)
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_renewal_fails_closed_before_provider_start_if_lease_was_lost() -> None:
    provider = NeverStartProvider()
    app = await _make_app(provider)
    try:
        turn = await _prepare_expiring_turn(app, request_id="lease-lost")
        async with app.state.database.session() as session:
            record = await session.get(UsageRecord, turn.usage_id)
            assert record is not None
            record.status = "expired"
            await session.commit()

        frames = [chunk async for chunk in stream_internal_events(app, turn)]

        assert provider.started is False
        assert [frame for frame in frames if b"event: error" in frame]
        async with app.state.database.session() as session:
            record = await session.get(UsageRecord, turn.usage_id)
            messages = list(
                (
                    await session.scalars(
                        select(ChatMessage).where(
                            ChatMessage.conversation_id == turn.conversation_id
                        )
                    )
                ).all()
            )
        assert record is not None
        assert record.status == "expired"
        assert [(item.role, item.content) for item in messages] == [
            ("user", "lease test")
        ]
    finally:
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_usage_remains_billable_if_lease_is_lost_after_provider_start() -> None:
    provider = UsageAfterFirstDeltaProvider()
    app = await _make_app(provider)
    stream = None
    try:
        turn = await _prepare_expiring_turn(
            app, request_id="lease-lost-after-start"
        )
        stream = stream_internal_events(app, turn)
        route = await anext(stream)
        context = await anext(stream)
        first = await anext(stream)
        assert b"event: route" in route
        assert b"event: response_context" in context
        assert b"event: delta" in first

        async with app.state.database.session() as session:
            record = await session.get(UsageRecord, turn.usage_id)
            assert record is not None
            record.status = "expired"
            await session.commit()

        remaining = [chunk async for chunk in stream]

        assert [frame for frame in remaining if b"event: error" in frame]
        assert provider.closed is True
        async with app.state.database.session() as session:
            record = await session.get(UsageRecord, turn.usage_id)
            assistant_count = await session.scalar(
                select(func.count()).select_from(ChatMessage).where(
                    ChatMessage.conversation_id == turn.conversation_id,
                    ChatMessage.role == "assistant",
                )
            )
        assert record is not None
        assert record.status == "failed"
        assert record.cache_miss_input_tokens == 2
        assert record.completion_tokens == 1
        assert record.total_tokens == 3
        # 2 cache-miss tokens at 3.132 CNY/MTok plus 1 output token at
        # 6.264 CNY/MTok equals 0.000012528 CNY.
        assert str(record.cost_cny) == "0.000012528"
        assert assistant_count == 0
    finally:
        if stream is not None:
            await stream.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_never_started_iterator_does_not_renew_and_expires_normally() -> None:
    provider = NeverStartProvider()
    app = await _make_app(provider)
    stream = None
    try:
        turn = await _prepare_expiring_turn(app, request_id="lease-never-started")
        stream = stream_internal_events(app, turn)
        expiry = as_utc(turn.reservation.record.reservation_expires_at)
        assert expiry is not None

        async with app.state.database.session() as session:
            replacement = await BudgetService(session, user_timezone="UTC").reserve(
                conversation_id=turn.conversation_id,
                provider_request_id="lease-replacement",
                provider="deepseek",
                model="deepseek-v4-pro",
                resolved_mode="work",
                cache_miss_input_tokens=1,
                requested_completion_tokens=1,
                estimated_cost_cny=turn.reservation.record.reserved_cost_cny,
                price_table_version=turn.reservation.record.price_table_version,
                price_effective_date=turn.reservation.record.price_effective_date,
                at=expiry,
            )
            await session.commit()
            stale = await session.get(UsageRecord, turn.usage_id)

        assert stale is not None
        assert stale.status == "expired"
        assert replacement.record.status == "reserved"
        assert provider.started is False
    finally:
        if stream is not None:
            await stream.aclose()
        await app.state.database.dispose()

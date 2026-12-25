from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID

import httpx
import pytest
from sqlalchemy import select

from mychat.app import create_app
from mychat.chat.models import ChatMessage, UsageRecord
from mychat.emotion.models import EmotionSnapshot
from mychat.chat.router import stream_internal_events
from mychat.chat.service import BudgetService, ChatTurnService
from mychat.config import Settings
from mychat.db import Base
from mychat.providers.types import (
    ProviderError,
    ProviderErrorCategory,
    ProviderEvent,
    ProviderRequest,
    ProviderUsage,
)


class SuccessfulProvider:
    name = "deepseek"

    def __init__(self) -> None:
        self.requests: list[ProviderRequest] = []

    async def stream(self, request: ProviderRequest):
        self.requests.append(request)
        yield ProviderEvent(
            kind="text_delta", text="first\n", resolved_model=request.model
        )
        yield ProviderEvent(kind="text_delta", text="second", resolved_model=request.model)
        yield ProviderEvent(
            kind="usage",
            usage=ProviderUsage(
                cache_hit_input_tokens=2,
                cache_miss_input_tokens=3,
                completion_tokens=4,
                reasoning_tokens=1,
                total_tokens=9,
            ),
            resolved_model=request.model,
        )
        yield ProviderEvent(
            kind="done", finish_reason="stop", resolved_model=request.model
        )


class ExplodingProvider:
    name = "deepseek"

    async def stream(self, request: ProviderRequest):
        del request
        if False:
            yield
        raise RuntimeError("sk-RAW_PROVIDER_SECRET")


class CancellableProvider:
    name = "deepseek"

    def __init__(self) -> None:
        self.closed = False

    async def stream(self, request: ProviderRequest):
        try:
            yield ProviderEvent(
                kind="text_delta", text="partial", resolved_model=request.model
            )
            raise AssertionError("stream should have been closed after cancellation")
        finally:
            self.closed = True


class UsageThenFailureProvider:
    name = "deepseek"

    def __init__(self, *, cancelled: bool = False) -> None:
        self.cancelled = cancelled

    async def stream(self, request: ProviderRequest):
        yield ProviderEvent(
            kind="text_delta", text="partial", resolved_model=request.model
        )
        yield ProviderEvent(
            kind="usage",
            usage=ProviderUsage(
                cache_hit_input_tokens=2,
                cache_miss_input_tokens=3,
                completion_tokens=4,
                reasoning_tokens=1,
                total_tokens=9,
            ),
            resolved_model=request.model,
        )
        if self.cancelled:
            raise ProviderError(
                ProviderErrorCategory.CANCELLED,
                code="provider_cancelled",
                retryable=False,
            )
        yield ProviderEvent(
            kind="text_delta", text="invalid-after-usage", resolved_model=request.model
        )


def parse_sse_events(body: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    for frame in body.strip().split("\n\n"):
        lines = frame.splitlines()
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = next(line[6:] for line in lines if line.startswith("data: "))
        events.append((event, json.loads(data)))
    return events


async def make_client(provider) -> tuple[httpx.AsyncClient, object]:
    settings = Settings(
        environment="test",
        database_url="sqlite+aiosqlite:///:memory:",
        user_timezone="Asia/Shanghai",
        _env_file=None,
    )
    app = create_app(settings, provider=provider)
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    return client, app


@pytest.mark.asyncio
async def test_internal_stream_orders_events_and_commits_terminal_data() -> None:
    provider = SuccessfulProvider()
    client, app = await make_client(provider)
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "solve",
                "client_at": "2026-07-23T10:00:00+08:00",
                "timezone": "Asia/Shanghai",
                "mode": "work",
                "complexity": "complex",
                "max_tokens": 32,
            },
        )

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        events = parse_sse_events(response.text)
        assert [event for event, _ in events] == [
            "route",
            "response_context",
            "delta",
            "delta",
            "usage",
            "done",
        ]
        assert events[2][1]["text"] == "first\n"
        assert events[-1][1]["finish_reason"] == "stop"
        conversation_id = events[-1][1]["conversation_id"]

        assert len(provider.requests) == 1
        assert provider.requests[0].model == "deepseek-v4-pro"
        async with app.state.database.session() as session:
            messages = list(
                (
                    await session.scalars(
                        select(ChatMessage)
                        .where(ChatMessage.conversation_id == UUID(conversation_id))
                        .order_by(ChatMessage.client_at)
                    )
                ).all()
            )
            usage = await session.scalar(select(UsageRecord))
        assert [(item.role, item.content) for item in messages] == [
            ("user", "solve"),
            ("assistant", "first\nsecond"),
        ]
        assert usage is not None
        assert usage.status == "succeeded"
        assert usage.total_tokens == 9
        metrics = await client.get("/v1/metrics/usage")
        assert metrics.status_code == 200
        assert metrics.json()["records"][0]["usage_known"] is True
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_provider_failure_keeps_committed_user_in_a_new_session_and_is_sanitized() -> None:
    client, app = await make_client(ExplodingProvider())
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "must survive",
                "client_at": "2026-07-23T02:00:00Z",
                "timezone": "UTC",
            },
        )
        assert response.status_code == 200
        assert "sk-RAW_PROVIDER_SECRET" not in response.text
        events = parse_sse_events(response.text)
        assert [event for event, _ in events] == ["route", "response_context", "error"]
        assert events[-1][1] == {
            "error": {
                "category": "unknown",
                "code": "chat_stream_failed",
                "message": "Chat stream failed",
            }
        }

        async with app.state.database.session() as independent_session:
            messages = list((await independent_session.scalars(select(ChatMessage))).all())
            usage = await independent_session.scalar(select(UsageRecord))
        assert [(item.role, item.content) for item in messages] == [
            ("user", "must survive")
        ]
        assert usage is not None
        assert usage.status == "failed"
        assert not hasattr(usage, "prompt")
        assert not hasattr(usage, "response")
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancelled", "expected_status"),
    [(False, "failed"), (True, "cancelled")],
)
async def test_terminal_usage_is_reconciled_when_delivery_fails(
    cancelled: bool, expected_status: str
) -> None:
    client, app = await make_client(UsageThenFailureProvider(cancelled=cancelled))
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "preserve exact billed usage",
                "client_at": "2026-07-23T02:00:00Z",
                "timezone": "UTC",
            },
        )

        assert response.status_code == 200
        events = parse_sse_events(response.text)
        assert [event for event, _ in events] == ["route", "response_context", "delta", "error"]
        async with app.state.database.session() as session:
            record = await session.scalar(select(UsageRecord))
            messages = list((await session.scalars(select(ChatMessage))).all())
            monthly = await BudgetService(
                session, user_timezone=app.state.settings.user_timezone
            ).monthly_total(datetime.now(UTC))
        assert record is not None
        assert record.status == expected_status
        assert record.cache_hit_input_tokens == 2
        assert record.cache_miss_input_tokens == 3
        assert record.completion_tokens == 4
        assert record.reasoning_tokens == 1
        assert record.total_tokens == 9
        # 2 hit, 3 miss and 4 output tokens at the exact Flash CNY quote
        # produce 0.00001112832 CNY, stored at 9 decimal places.
        assert record.cost_cny == Decimal("0.000011128")
        assert monthly == Decimal("0.000011128")
        assert [(item.role, item.content) for item in messages] == [
            ("user", "preserve exact billed usage")
        ]
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_internal_hard_limit_returns_402_and_commits_rejected_audit() -> None:
    provider = SuccessfulProvider()
    client, app = await make_client(provider)
    try:
        async with app.state.database.session() as session:
            await BudgetService(
                session, user_timezone=app.state.settings.user_timezone
            ).update_policy(
                soft_limit_cny=Decimal("0"),
                hard_limit_cny=Decimal("0"),
                hard_override=False,
                actor="user",
            )
            await session.commit()

        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "keep the audit only",
                "client_at": "2026-07-23T02:00:00Z",
                "timezone": "UTC",
            },
        )

        assert response.status_code == 402
        assert response.json() == {
            "detail": "monthly budget hard limit exceeded"
        }
        assert provider.requests == []
        async with app.state.database.session() as session:
            record = await session.scalar(select(UsageRecord))
            messages = list(
                (await session.scalars(select(ChatMessage))).all()
            )
        assert record is not None
        assert record.status == "rejected"
        assert record.cost_cny == Decimal("0")
        assert record.reserved_cost_cny > 0
        assert record.estimated_input_tokens > 0
        assert record.requested_output_tokens > 0
        assert [(item.role, item.content) for item in messages] == [
            ("user", "keep the audit only")
        ]
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_budget_override_rejects_client_supplied_audit_time() -> None:
    client, app = await make_client(SuccessfulProvider())
    try:
        response = await client.put(
            "/v1/metrics/budget",
            json={
                "hard_override": True,
                "actor": "user",
                "at": "2000-01-01T00:00:00Z",
            },
        )
        assert response.status_code == 422
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_closing_stream_cancels_usage_closes_provider_and_keeps_only_user() -> None:
    provider = CancellableProvider()
    client, app = await make_client(provider)
    try:
        async with app.state.database.session() as session:
            seed = await ChatTurnService(
                session, user_timezone=app.state.settings.user_timezone
            ).persist_user(
                conversation_id=None,
                message="keep me",
                client_at=datetime(2026, 7, 23, tzinfo=UTC),
                timezone="UTC",
                mode=None,
            )
            await session.commit()
        async with app.state.database.session() as session:
            turn = await ChatTurnService(
                session,
                user_timezone=app.state.settings.user_timezone,
                provider_registry=app.state.provider_registry,
                model_router=app.state.model_router,
            ).prepare(
                seed,
                request_id="req-cancelled-api",
                complexity=None,
                model=None,
                cloud_allowed=True,
                thinking=None,
                reasoning_effort=None,
                max_output_tokens=10,
            )
            await session.commit()

        stream = stream_internal_events(app, turn)
        route_frame = (await anext(stream)).decode("utf-8")
        context_frame = (await anext(stream)).decode("utf-8")
        first_frame = (await anext(stream)).decode("utf-8")
        assert route_frame.startswith("event: route\n")
        assert context_frame.startswith("event: response_context\n")
        assert first_frame.startswith("event: delta\n")
        await stream.aclose()

        assert provider.closed is True
        async with app.state.database.session() as independent_session:
            messages = list((await independent_session.scalars(select(ChatMessage))).all())
            usage = await independent_session.scalar(select(UsageRecord))
        assert [(item.role, item.content) for item in messages] == [
            ("user", "keep me")
        ]
        assert usage is not None
        assert usage.status == "cancelled"
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_future_client_at_does_not_brick_chat_or_push_emotion_head() -> None:
    """A client clock ahead of the server must not 409 later turns."""
    provider = SuccessfulProvider()
    client, app = await make_client(provider)
    future = datetime.now(UTC) + timedelta(hours=1)
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "future clock",
                "client_at": future.isoformat(),
                "timezone": "UTC",
                "mode": "work",
                "complexity": "complex",
                "max_tokens": 32,
            },
        )
        assert response.status_code == 200
        events = parse_sse_events(response.text)
        assert events[-1][0] == "done"

        # The emotion head must not be pushed into the future.
        async with app.state.database.session() as session:
            head = await session.scalar(
                select(EmotionSnapshot).order_by(
                    EmotionSnapshot.occurred_at.desc()
                )
            )
        assert head is not None
        head_at = head.occurred_at
        if head_at.tzinfo is None:
            head_at = head_at.replace(tzinfo=UTC)
        assert head_at <= datetime.now(UTC)

        # A follow-up turn with a sane clock also succeeds.
        follow = await client.post(
            "/v1/chat/stream",
            json={
                "message": "follow up",
                "client_at": datetime.now(UTC).isoformat(),
                "timezone": "UTC",
                "mode": "work",
                "complexity": "complex",
                "max_tokens": 32,
                "conversation_id": str(events[-1][1]["conversation_id"]),
            },
        )
        assert follow.status_code == 200
        follow_events = parse_sse_events(follow.text)
        assert follow_events[-1][0] == "done"
    finally:
        await client.aclose()
        await app.state.database.dispose()

@pytest.mark.asyncio
async def test_missing_conversation_id_resumes_latest_until_new_flag() -> None:
    """Requests without an id continue the latest conversation."""
    provider = SuccessfulProvider()
    client, app = await make_client(provider)
    try:
        first = await client.post(
            "/v1/chat/stream",
            json={
                "message": "remember this seed",
                "client_at": "2026-07-23T10:00:00+08:00",
                "timezone": "Asia/Shanghai",
                "mode": "work",
                "max_tokens": 32,
            },
        )
        assert first.status_code == 200
        first_conversation = parse_sse_events(first.text)[-1][1][
            "conversation_id"
        ]

        second = await client.post(
            "/v1/chat/stream",
            json={
                "message": "what was the seed?",
                "client_at": "2026-07-23T10:01:00+08:00",
                "timezone": "Asia/Shanghai",
                "mode": "work",
                "max_tokens": 32,
            },
        )
        assert second.status_code == 200
        second_done = parse_sse_events(second.text)[-1][1]
        assert second_done["conversation_id"] == first_conversation
        assert len(provider.requests) == 2
        assert any(
            item.role == "user" and item.content == "[2026-07-23 10:00] remember this seed"
            for item in provider.requests[1].messages
        )

        fresh = await client.post(
            "/v1/chat/stream",
            json={
                "message": "start over",
                "client_at": "2026-07-23T10:02:00+08:00",
                "timezone": "Asia/Shanghai",
                "mode": "work",
                "max_tokens": 32,
                "new_conversation": True,
            },
        )
        assert fresh.status_code == 200
        fresh_done = parse_sse_events(fresh.text)[-1][1]
        assert fresh_done["conversation_id"] != first_conversation
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_new_conversation_flag_rejects_explicit_conversation_id() -> None:
    client, app = await make_client(SuccessfulProvider())
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "conflict",
                "client_at": "2026-07-23T10:00:00+08:00",
                "timezone": "Asia/Shanghai",
                "conversation_id": "00000000-0000-0000-0000-000000000000",
                "new_conversation": True,
            },
        )
        assert response.status_code == 422
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_companion_message_with_no_direction_uses_balanced_style() -> None:
    provider = SuccessfulProvider()
    client, app = await make_client(provider)
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "我是不是很懦弱",
                "client_at": "2026-07-23T10:00:00+08:00",
                "timezone": "Asia/Shanghai",
                "mode": "companion",
                "complexity": "simple",
                "max_tokens": 32,
            },
        )
        assert response.status_code == 200
        events = parse_sse_events(response.text)
        assert events[-1][0] == "done"
        assert dict(events)["response_context"]["response_style"] == "balanced"

        async with app.state.database.session() as session:
            snapshot = await session.scalar(
                select(EmotionSnapshot).where(
                    EmotionSnapshot.trigger_ref == "affect_self_deprecation"
                )
            )
        assert snapshot is None

        assert len(provider.requests) == 1
        tail = provider.requests[0].messages[-1].content
        assert "心疼" not in tail
        assert "我是不是很懦弱" in tail
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_keen_care_work_mode_never_analyzes() -> None:
    """Work-mode messages never produce keen-care emotion snapshots."""
    provider = SuccessfulProvider()
    client, app = await make_client(provider)
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "我是不是很懦弱",
                "client_at": "2026-07-23T10:00:00+08:00",
                "timezone": "Asia/Shanghai",
                "mode": "work",
                "complexity": "simple",
                "max_tokens": 32,
            },
        )
        assert response.status_code == 200
        events = parse_sse_events(response.text)
        assert events[-1][0] == "done"

        async with app.state.database.session() as session:
            snapshot = await session.scalar(
                select(EmotionSnapshot).where(
                    EmotionSnapshot.trigger_ref == "affect_self_deprecation"
                )
            )
        assert snapshot is None
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_chat_ingest_persists_reminder_note() -> None:
    """A reminder note lands in the conversation and shows in history."""
    provider = SuccessfulProvider()
    client, app = await make_client(provider)
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "create convo",
                "client_at": "2026-07-23T10:00:00+08:00",
                "timezone": "Asia/Shanghai",
                "mode": "companion",
                "complexity": "simple",
                "max_tokens": 32,
            },
        )
        assert response.status_code == 200
        conversation_id = parse_sse_events(response.text)[-1][1]["conversation_id"]

        ingest = await client.post(
            "/v1/chat/ingest",
            json={
                "conversation_id": conversation_id,
                "kind": "reminder",
                "content": "PUSHPIN 提醒：喝水",
                "client_at": "2026-07-23T13:00:00+08:00",
                "timezone": "Asia/Shanghai",
            },
        )
        assert ingest.status_code == 201
        saved = ingest.json()
        assert saved["conversation_id"] == conversation_id
        assert saved["role"] == "assistant"
        assert saved["client_at"].startswith("2026-07-23T05:00:00")

        history = await client.get(
            "/v1/chat/history",
            params={"conversation_id": conversation_id},
        )
        messages = history.json()["messages"]
        contents = [item["content"] for item in messages]
        assert "PUSHPIN 提醒：喝水" in contents
        assert [item["role"] for item in messages].count("assistant") == 2
        note = next(item for item in messages if "PUSHPIN" in item["content"])
        assert note["role"] == "assistant"
        assert note["client_at"] == "2026-07-23T05:00:00+00:00"
        latest = await client.get("/v1/chat/history/latest")
        for payload in (history.json(), latest.json()):
            conversation = payload["conversation"]
            assert conversation["created_at"].endswith("+00:00")
            assert conversation["updated_at"].endswith("+00:00")
            user = next(item for item in payload["messages"] if item["role"] == "user")
            assert user["client_at"] == "2026-07-23T02:00:00+00:00"
            assert all(item["client_at"].endswith("+00:00") for item in payload["messages"])
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_chat_ingest_falls_back_to_latest_companion_conversation() -> None:
    provider = SuccessfulProvider()
    client, app = await make_client(provider)
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "create convo",
                "client_at": "2026-07-23T10:00:00+08:00",
                "timezone": "Asia/Shanghai",
                "mode": "companion",
                "complexity": "simple",
                "max_tokens": 32,
            },
        )
        conversation_id = parse_sse_events(response.text)[-1][1]["conversation_id"]

        ingest = await client.post(
            "/v1/chat/ingest",
            json={
                "kind": "proactive",
                "content": "BELL hello",
                "client_at": "2026-07-23T10:05:00+08:00",
                "timezone": "Asia/Shanghai",
            },
        )
        assert ingest.status_code == 201
        assert ingest.json()["conversation_id"] == conversation_id
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_chat_ingest_requires_conversation_and_rejects_secrets() -> None:
    client, app = await make_client(SuccessfulProvider())
    try:
        missing = await client.post(
            "/v1/chat/ingest",
            json={"kind": "proactive", "content": "hello"},
        )
        assert missing.status_code == 404

        secret = await client.post(
            "/v1/chat/ingest",
            json={
                "kind": "proactive",
                "content": "my key is sk-abc123",
                "client_at": "2026-07-23T10:00:00+08:00",
            },
        )
        assert secret.status_code == 422
    finally:
        await client.aclose()
        await app.state.database.dispose()


class HangingProvider:
    """Yields one delta then stalls far beyond any reasonable deadline."""

    name = "deepseek"

    async def stream(self, request: ProviderRequest):
        yield ProviderEvent(
            kind="text_delta", text="partial", resolved_model=request.model
        )
        await asyncio.sleep(30)


@pytest.mark.asyncio
async def test_stream_overall_deadline_settles_failed_and_emits_timeout() -> None:
    client, app = await make_client(HangingProvider())
    try:
        app.state.settings.chat_stream_deadline_seconds = 0.2
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "slow upstream",
                "client_at": "2026-07-23T02:00:00Z",
                "timezone": "UTC",
            },
        )
        assert response.status_code == 200
        events = parse_sse_events(response.text)
        assert [event for event, _ in events] == ["route", "response_context", "delta", "error"]
        assert events[-1][1]["error"]["category"] == "timeout"
        assert events[-1][1]["error"]["code"] == "provider_stream_deadline_exceeded"
        async with app.state.database.session() as session:
            usage = await session.scalar(select(UsageRecord))
        assert usage is not None
        assert usage.status == "failed"
    finally:
        await client.aclose()
        await app.state.database.dispose()

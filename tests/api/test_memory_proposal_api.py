"""Internal SSE memory proposal integration tests (local-only, auto-storing)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest
from sqlalchemy import func, select

from mychat.app import create_app
from mychat.chat.models import ChatMessage
from mychat.config import Settings
from mychat.db import Base
from mychat.memory.models import Memory
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import (
    ProviderEvent,
    ProviderRequest,
    ProviderUsage,
)


class ReplyProvider:
    def __init__(self, name: str, reply: str) -> None:
        self.name = name
        self.reply = reply

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        del request
        yield ProviderEvent(kind="text_delta", text=self.reply)
        yield ProviderEvent(
            kind="usage",
            usage=ProviderUsage(
                cache_hit_input_tokens=1,
                cache_miss_input_tokens=2,
                completion_tokens=3,
                reasoning_tokens=0,
                total_tokens=6,
            ),
        )
        yield ProviderEvent(kind="done", finish_reason="stop")


def registry_with(
    *,
    local: ReplyProvider | None = None,
    deepseek: ReplyProvider | None = None,
) -> ProviderRegistry:
    registry = ProviderRegistry()
    if local is not None:
        registry.register(local, models=("local-qwen3-8b",))
    if deepseek is not None:
        registry.register(deepseek)
    return registry


async def make_client(
    registry: ProviderRegistry, *, memory_proposals_enabled: bool = False
):
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            user_timezone="UTC",
            memory_proposals_enabled=memory_proposals_enabled,
            _env_file=None,
        ),
        provider_registry=registry,
    )
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    )
    return client, app


def internal_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "message": "hello",
        "client_at": "2026-07-28T00:00:00Z",
        "timezone": "UTC",
        "mode": "work",
        "max_tokens": 16,
    }
    payload.update(overrides)
    return payload


def parse_internal(body: str) -> list[tuple[str, dict[str, object]]]:
    frames: list[tuple[str, dict[str, object]]] = []
    for raw in body.strip().split("\n\n"):
        lines = raw.splitlines()
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads(
            next(line[6:] for line in lines if line.startswith("data: "))
        )
        frames.append((event, data))
    return frames


async def memory_count(app) -> int:
    async with app.state.database.session() as session:
        return int(
            await session.scalar(select(func.count()).select_from(Memory))
        )


async def assistant_contents(app) -> list[str]:
    async with app.state.database.session() as session:
        rows = await session.scalars(
            select(ChatMessage)
            .where(ChatMessage.role == "assistant")
            .order_by(ChatMessage.created_at)
        )
        return [row.content for row in rows]


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [
    "我叫小明，这件事不要记住。",
    "别记住，我喜欢绿茶。",
    "翻译这句话，我喜欢绿茶。",
    "朋友的介绍是“我叫小明”。",
    "Please don't remember that my name is Alice.",
    "我喜欢咖啡。API_KEY=TEST_ONLY",
])
async def test_skip_auto_memory_in_both_extraction_paths(message: str) -> None:
    from unittest.mock import AsyncMock

    local = ReplyProvider(
        "local_llama",
        'ok\n[memory_proposals]{"kind":"fact","content":"suppressed",'
        '"confidence":0.8}[/memory_proposals]',
    )
    client, app = await make_client(registry_with(local=local), memory_proposals_enabled=True)
    extractor = AsyncMock(available=True)
    app.state.memory_extractor = extractor
    app.state.settings.memory_extraction_enabled = True
    try:
        response = await client.post("/v1/chat/stream", json=internal_payload(message=message))
        events = dict(parse_internal(response.text))
        assert "done" in events
        assert "memory_proposal" not in events
        assert "memory_saved" not in events
        assert await memory_count(app) == 0
        assert await assistant_contents(app) == ["ok"]
        extractor.extract.assert_not_awaited()
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_rolled_back_auto_memory_never_reports_success(monkeypatch) -> None:
    from mychat.memory.service import MemoryService

    original = MemoryService.store_auto
    calls = 0

    async def fail_second_write(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated rollback")
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(MemoryService, "store_auto", fail_second_write)
    local = ReplyProvider("local_llama", "hello")
    client, app = await make_client(registry_with(local=local), memory_proposals_enabled=True)
    try:
        response = await client.post(
            "/v1/chat/stream", json=internal_payload(message="我叫小秋，我喜欢看电影。")
        )
        events = dict(parse_internal(response.text))
        assert calls == 2
        assert "done" in events
        assert "memory_proposal" in events
        assert "memory_saved" not in events
        assert await memory_count(app) == 0
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_local_route_auto_stores_proposals_with_tier_and_time_fact() -> None:
    local = ReplyProvider(
        "local_llama",
        reply=(
            "I will note that.\n"
            '[memory_proposals]\n'
            '[{"kind": "fact", "content": "User prefers tea", "confidence": 0.9, "tier": "long"},'
            ' {"kind": "preference", "content": "User works at night", '
            '"confidence": 0.7}]\n'
            "[/memory_proposals]"
        ),
    )
    client, app = await make_client(
        registry_with(local=local),
        memory_proposals_enabled=True,
    )
    try:
        response = await client.post(
            "/v1/chat/stream",
            json=internal_payload(message="remember: I prefer tea"),
        )
        assert response.status_code == 200
        events = parse_internal(response.text)
        assert [name for name, _ in events] == [
            "route",
            "response_context",
            "delta",
            "memory_proposal",
            "memory_saved",
            "usage",
            "done",
        ]
        proposal_event = dict(events)["memory_proposal"]
        assert proposal_event == {
            "proposals": [
                {
                    "kind": "fact",
                    "tier": "long",
                    "content": "User prefers tea",
                    "confidence": 0.9,
                    "privacy": "cloud",
                },
                {
                    "kind": "preference",
                    "tier": "long",
                    "content": "User works at night",
                    "confidence": 0.7,
                    "privacy": "cloud",
                },
            ]
        }
        saved_event = dict(events)["memory_saved"]
        saved = saved_event["saved"]
        assert [item["kind"] for item in saved] == ["fact", "preference"]
        assert [item["tier"] for item in saved] == ["long", "long"]
        assert all(item["content"] for item in saved)
        assert all(item["updated_at"] for item in saved)
        # The reply persisted without the structured block.
        assert await assistant_contents(app) == ["I will note that."]
        # Proposals are auto-stored as confirmed memory truth with time facts.
        assert await memory_count(app) == 2
        async with app.state.database.session() as session:
            from mychat.memory.models import Memory
            from mychat.temporal.models import TemporalEvent

            rows = (
                await session.scalars(
                    select(Memory).order_by(Memory.created_at)
                )
            ).all()
            assert [row.status for row in rows] == ["confirmed", "confirmed"]
            keys = (
                await session.scalars(
                    select(TemporalEvent.canonical_key).order_by(
                        TemporalEvent.canonical_key
                    )
                )
            ).all()
            # Each memory gets its own timeline fact key (per-memory UUID),
            # so unrelated facts of the same kind never supersede each other.
            assert len(keys) == 2
            assert len(set(keys)) == 2
            assert all(key.startswith("memory:") for key in keys)
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_disabled_flag_emits_no_proposal_event() -> None:
    local = ReplyProvider(
        "local_llama",
        reply=(
            "reply\n"
            '[memory_proposals]\n'
            '{"kind": "fact", "content": "User prefers tea", "confidence": 0.9}\n'
            "[/memory_proposals]"
        ),
    )
    client, app = await make_client(registry_with(local=local))
    try:
        response = await client.post(
            "/v1/chat/stream",
            json=internal_payload(message="hello"),
        )
        assert response.status_code == 200
        events = parse_internal(response.text)
        assert [name for name, _ in events] == ["route", "response_context", "delta", "usage", "done"]
        # Block stays untouched when the pass is disabled.
        contents = await assistant_contents(app)
        assert "memory_proposals" in contents[0]
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_cloud_route_stores_proposals_when_enabled() -> None:
    deepseek = ReplyProvider(
        "deepseek",
        reply=(
            "reply\n"
            '[memory_proposals]\n'
            '{"kind": "fact", "content": "User prefers tea", "confidence": 0.9}\n'
            "[/memory_proposals]"
        ),
    )
    client, app = await make_client(
        registry_with(deepseek=deepseek),
        memory_proposals_enabled=True,
    )
    try:
        response = await client.post(
            "/v1/chat/stream",
            json=internal_payload(message="remember: I prefer tea", complexity="complex"),
        )
        assert response.status_code == 200
        events = parse_internal(response.text)
        assert [name for name, _ in events] == [
            "route",
            "response_context",
            "delta",
            "memory_proposal",
            "memory_saved",
            "usage",
            "done",
        ]
        assert await memory_count(app) == 1
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_cloud_route_skips_proposals_when_disabled() -> None:
    deepseek = ReplyProvider(
        "deepseek",
        reply=(
            "reply\n"
            '[memory_proposals]\n'
            '{"kind": "fact", "content": "secret", "confidence": 0.9}\n'
            "[/memory_proposals]"
        ),
    )
    client, app = await make_client(registry_with(deepseek=deepseek))
    try:
        response = await client.post(
            "/v1/chat/stream",
            json=internal_payload(message="hello", complexity="complex"),
        )
        assert response.status_code == 200
        events = parse_internal(response.text)
        assert [name for name, _ in events] == ["route", "response_context", "delta", "usage", "done"]
        assert await memory_count(app) == 0
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_malformed_block_is_removed_without_proposal_or_leak() -> None:
    local = ReplyProvider(
        "local_llama",
        reply="reply\n[memory_proposals]\nbroken json\n[/memory_proposals]",
    )
    client, app = await make_client(
        registry_with(local=local),
        memory_proposals_enabled=True,
    )
    try:
        response = await client.post(
            "/v1/chat/stream",
            json=internal_payload(message="hello"),
        )
        assert response.status_code == 200
        events = parse_internal(response.text)
        assert [name for name, _ in events] == ["route", "response_context", "delta", "usage", "done"]
        assert await assistant_contents(app) == ["reply"]
        assert await memory_count(app) == 0
    finally:
        await client.aclose()
        await app.state.database.dispose()

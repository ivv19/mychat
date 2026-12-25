from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import httpx
import pytest
from sqlalchemy import inspect, select

from mychat.app import create_app
from mychat.chat.models import ChatResponseContext, UsageRecord
from mychat.chat.service import BudgetService, ChatStore
from mychat.config import Settings
from mychat.db import Base
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import (
    ProviderEvent,
    ProviderRequest,
    ProviderUsage,
)


class RecordingProvider:
    def __init__(
        self,
        name: str,
        *,
        resolved_model: object | None = None,
        explode: bool = False,
    ) -> None:
        self.name = name
        self.resolved_model = resolved_model
        self.explode = explode
        self.requests: list[ProviderRequest] = []

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        self.requests.append(request)
        if self.explode:
            raise RuntimeError("raw-private-upstream-failure")
        resolved = (
            self.resolved_model
            if self.resolved_model is not None
            else request.model
        )
        yield ProviderEvent(
            kind="text_delta",
            text=f"{self.name}-answer",
            resolved_model=resolved,  # type: ignore[arg-type]
        )
        yield ProviderEvent(
            kind="usage",
            usage=ProviderUsage(
                cache_hit_input_tokens=1,
                cache_miss_input_tokens=2,
                completion_tokens=3,
                reasoning_tokens=1 if request.thinking else 0,
                total_tokens=6,
            ),
            resolved_model=resolved,  # type: ignore[arg-type]
        )
        yield ProviderEvent(
            kind="done",
            finish_reason="stop",
            resolved_model=resolved,  # type: ignore[arg-type]
        )


def registry_with(
    *,
    local: RecordingProvider | None = None,
    deepseek: RecordingProvider | None = None,
    kimi: RecordingProvider | None = None,
) -> ProviderRegistry:
    registry = ProviderRegistry()
    if local is not None:
        registry.register(local, models=("local-qwen3-8b",))
    if deepseek is not None:
        registry.register(deepseek)
    if kimi is not None:
        registry.register(kimi)
    return registry


async def make_client(registry: ProviderRegistry):
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            user_timezone="UTC",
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


@pytest.mark.asyncio
async def test_silent_turn_keeps_history_but_skips_memory_and_rejects_preference(monkeypatch):
    from unittest.mock import AsyncMock

    from mychat.growth.service import GrowthService
    from mychat.memory.models import Memory
    from mychat.memory.schemas import MemoryCreate
    from mychat.memory.service import MemoryService

    local = RecordingProvider("local_llama")
    client, app = await make_client(registry_with(local=local))
    app.state.settings.memory_proposals_enabled = True
    app.state.settings.memory_extraction_enabled = True
    extractor = AsyncMock(available=True)
    app.state.memory_extractor = extractor
    try:
        async with app.state.database.session() as session:
            saved = await MemoryService(session).create(
                MemoryCreate(kind="fact", content="用户喜欢看电影"), auto_confirm=True
            )
            memory_id = saved.id
            await session.commit()
        for invalid in (
            {"memory_mode": "other"},
            {"memory_mode": "silent", "memory_preference": {"style": "listen"}},
        ):
            rejected = await client.post("/v1/chat/stream", json=internal_payload(**invalid))
            assert rejected.status_code == 422
        assert not local.requests
        # Only this conversation's regular history should reach the prompt.
        async with app.state.database.session() as session:
            store = ChatStore(session)
            conversation = await store.create_conversation(mode="work")
            conversation_id = str(conversation.id)
            await store.append_message(
                conversation.id, role="user", content="previous exchange",
                client_at=datetime(2026, 7, 25, tzinfo=UTC), timezone="UTC", provider_visible=True,
            )
            await session.commit()
        blocked = AsyncMock(side_effect=AssertionError("silent mode queried memory"))
        monkeypatch.setattr(MemoryService, "recall", blocked)
        monkeypatch.setattr(MemoryService, "active_response_style", blocked)
        monkeypatch.setattr(GrowthService, "recall_documents", blocked)
        response = await client.post(
            "/v1/chat/stream",
            json=internal_payload(
                message="我喜欢看电影。",
                conversation_id=conversation_id,
                memory_mode="silent",
                response_style="reflect",
            ),
        )
        events = dict(parse_internal(response.text))
        assert "done" in events
        context = events["response_context"]
        assert context["memory_mode"] == "silent"
        assert context["memories"] == []
        assert context["response_style"] == "reflect"
        assert "memory_saved" not in events and "memory_proposal" not in events
        blocked.assert_not_awaited()
        extractor.extract.assert_not_awaited()
        prompt = "\n".join(item.content for item in local.requests[0].messages)
        assert "previous exchange" in prompt and "我喜欢看电影。" in prompt
        assert "用户喜欢看电影" not in prompt
        assert "[memory_proposals]" not in prompt
        history = await client.get("/v1/chat/history", params={"conversation_id": conversation_id})
        rows = history.json()["messages"]
        assert rows[-1]["response_context"] == context
        assert rows[-2]["content"] == "我喜欢看电影。"
        assert "response_context" not in rows[-2]
        async with app.state.database.session() as session:
            memories = (await session.scalars(select(Memory))).all()
            assert [(item.id, item.recall_count) for item in memories] == [(memory_id, 0)]
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_internal_routes_local_complex_and_explicit_kimi_with_consistent_metadata() -> None:
    local = RecordingProvider("local_llama")
    deepseek = RecordingProvider("deepseek")
    kimi = RecordingProvider("kimi")
    client, app = await make_client(
        registry_with(local=local, deepseek=deepseek, kimi=kimi)
    )
    try:
        cases = [
            (
                internal_payload(message="hi"),
                local,
                "local-qwen3-8b",
                "local",
                "auto_simple_local",
            ),
            (
                internal_payload(
                    message="analyze and debug this architecture",
                    complexity="complex",
                ),
                deepseek,
                "deepseek-v4-pro",
                "cloud",
                "explicit_complex_cloud",
            ),
            (
                internal_payload(message="long context", model="kimi-k3"),
                kimi,
                "kimi-k3",
                "cloud",
                "explicit_model",
            ),
        ]
        for payload, provider, model, trust, reason in cases:
            response = await client.post("/v1/chat/stream", json=payload)
            assert response.status_code == 200
            events = parse_internal(response.text)
            assert [name for name, _ in events] == [
                "route",
                "response_context",
                "delta",
                "usage",
                "done",
            ]
            route = events[0][1]
            usage = events[-2][1]
            done = events[-1][1]
            expected = {
                "provider": provider.name,
                "model": model,
                "trust": trust,
                "reason": reason,
                "left_device": trust == "cloud",
            }
            for key, value in expected.items():
                assert route[key] == value
                assert usage[key] == value
                assert done[key] == value
            assert route["source"] == done["source"]

        assert len(local.requests) == len(deepseek.requests) == len(kimi.requests) == 1
        assert local.requests[0].model == "local-qwen3-8b"
        assert deepseek.requests[0].model == "deepseek-v4-pro"
        assert kimi.requests[0].model == "kimi-k3"
        assert kimi.requests[0].thinking is True
        assert kimi.requests[0].reasoning_effort == "max"
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_response_preference_lifecycle_respects_consent_and_route() -> None:
    local = RecordingProvider("local_llama")
    deepseek = RecordingProvider("deepseek")
    client, app = await make_client(registry_with(local=local, deepseek=deepseek))

    async def send(**options):
        response = await client.post(
            "/v1/chat/stream",
            json=internal_payload(new_conversation=True, **options),
        )
        assert response.status_code == 200, response.text
        events = dict(parse_internal(response.text))
        assert "done" in events
        return events

    try:
        proposed = await send(
            message="今天想聊聊进度",
            cloud_allowed=False,
            response_style="reflect",
            memory_preference={"style": "listen"},
        )
        pending = proposed["response_preference_proposed"]["memory"]
        assert pending["status"] == "proposed"
        assert pending["privacy"] == "private_local"
        assert proposed["response_context"]["response_style"] == "reflect"
        assert proposed["response_context"]["memories"] == []
        preference_id = pending["id"]

        before = await send(cloud_allowed=False)
        assert before["response_context"]["response_style"] == "balanced"
        assert before["response_context"]["memories"] == []

        confirmed = await client.post(f"/v1/memories/{preference_id}/confirm")
        assert confirmed.status_code == 200
        source = confirmed.json()
        assert source["status"] == "confirmed"
        assert source["conversation_id"] == proposed["done"]["conversation_id"]
        assert source["evidence"][0]["message_id"] == source["source_message_id"]
        provenance = await client.get(f"/v1/memories/{preference_id}/source")
        assert provenance.status_code == 200
        assert provenance.headers["cache-control"] == "no-store"
        assert provenance.json() == {
            "message_id": source["source_message_id"],
            "content": "今天想聊聊进度",
            "client_at": "2026-07-28T00:00:00Z",
        }
        for claimed_conversation_id in (before["done"]["conversation_id"], source["conversation_id"]):
            points_to_other_conversation = claimed_conversation_id != source["conversation_id"]
            source_id = source["source_message_id"]
            if not points_to_other_conversation:
                source_history = await client.get(
                    "/v1/chat/history", params={"conversation_id": claimed_conversation_id}
                )
                source_id = source_history.json()["messages"][-1]["id"]
            fabricated = await client.post("/v1/memories", json={
                "kind": "fact",
                "content": f"synthetic reference {points_to_other_conversation}",
                "conversation_id": claimed_conversation_id,
                "source_message_id": source_id,
            })
            assert fabricated.status_code == 201
            inaccessible = await client.get(f"/v1/memories/{fabricated.json()['id']}/source")
            assert inaccessible.status_code == 404
            assert inaccessible.headers["cache-control"] == "no-store"

        applied = await send(cloud_allowed=False)
        assert applied["response_context"] == {
            "response_style": "listen",
            "response_style_source": "preference",
            "model_id": "local-qwen3-8b",
            "trust": "local",
            "memories": [
                {
                    "id": preference_id,
                    "content": source["content"],
                    "source_message_id": source["source_message_id"],
                    "reason": "preference",
                    "heat_before": "warm",
                    "origin": "other_chat",
                    "created_at": source["created_at"].replace("Z", "+00:00"),
                }
            ],
        }
        assert source["content"] not in local.requests[-1].messages[0].content
        assert source["content"] in local.requests[-1].messages[-1].content
        assert "Give them space" in local.requests[-1].messages[0].content

        for message in (
            "帮我写一个 Python 函数，把列表按日期排序。",
            "Translate this paragraph into English.",
            "请总结这份会议纪要。",
            "我有点紧张，但请帮我总结这份会议纪要。",
        ):
            task_turn = await send(message=message, mode="companion", cloud_allowed=False)
            assert task_turn["response_context"]["response_style"] == "balanced"
            assert task_turn["response_context"]["response_style_source"] == "default"
            assert task_turn["response_context"]["memories"] == []
            task_prompt = local.requests[-1].messages[0].content
            assert source["content"] not in task_prompt
            assert source["content"] not in local.requests[-1].messages[-1].content
            assert "Give them space" not in task_prompt

        manual_turn = await send(
            message="Summarize this transcript.",
            response_style="reflect",
            cloud_allowed=False,
        )
        assert manual_turn["response_context"]["response_style"] == "reflect"
        assert manual_turn["response_context"]["response_style_source"] == "explicit"

        direct_turn = await send(
            message="先听我说。帮我写一个正则表达式。",
            cloud_allowed=False,
        )
        assert direct_turn["response_context"]["response_style"] == "listen"
        assert direct_turn["response_context"]["response_style_source"] == "explicit"
        assert direct_turn["response_context"]["memories"] == []

        emotional_turn = await send(
            message="我有点紧张，想先说说最近发生的事。",
            mode="work",
            cloud_allowed=False,
        )
        assert emotional_turn["response_context"]["response_style"] == "listen"
        assert emotional_turn["response_context"]["response_style_source"] == "preference"
        assert emotional_turn["response_context"]["memories"] == [
            {**applied["response_context"]["memories"][0], "heat_before": "hot"}
        ]

        quoted_turn = await send(
            message="我收到消息「请帮我总结这份会议纪要」，这让我压力很大。",
            cloud_allowed=False,
        )
        assert quoted_turn["response_context"]["response_style_source"] == "preference"

        cloud_turn = await send(model="deepseek-v4-flash")
        assert cloud_turn["response_context"]["trust"] == "cloud"
        assert cloud_turn["response_context"]["response_style"] == "balanced"
        assert cloud_turn["response_context"]["memories"] == []
        assert all(source["content"] not in message.content for message in deepseek.requests[-1].messages)

        this_turn = await send(message="给我具体建议，月底要交稿。", cloud_allowed=False)
        assert this_turn["response_context"]["response_style_source"] == "explicit"
        assert this_turn["response_context"]["response_style"] == "plan"
        assert this_turn["response_context"]["memories"] == []

        changed = await send(
            cloud_allowed=False,
            memory_preference={"style": "plan", "privacy": "cloud"},
        )
        replacement_id = changed["response_preference_proposed"]["memory"]["id"]
        assert changed["response_context"]["response_style"] == "listen"
        response = await client.post(f"/v1/memories/{replacement_id}/confirm")
        assert response.status_code == 200

        old_history_params = {"conversation_id": applied["done"]["conversation_id"]}
        old_history = await client.get("/v1/chat/history", params=old_history_params)
        assert old_history.status_code == 200
        old_assistant = old_history.json()["messages"][-1]
        old_context = old_assistant["response_context"]
        assert old_context["response_style"] == "listen"
        assert old_context["memories"] == [
            {**applied["response_context"]["memories"][0], "status": "superseded"}
        ]
        assert (await client.get(f"/v1/memories/{preference_id}/source")).json() == provenance.json()
        async with app.state.database.session() as session:
            snapshots = (await session.scalars(select(ChatResponseContext))).all()
        assert any(row.snapshot["memory_ids"] == [preference_id] for row in snapshots)
        assert all(source["content"] not in json.dumps(row.snapshot, ensure_ascii=False) for row in snapshots)

        deleted = await client.delete(f"/v1/memories/{preference_id}")
        assert deleted.status_code == 204
        assert (await client.get(f"/v1/memories/{preference_id}/source")).status_code == 404
        restored = await client.get("/v1/chat/history", params=old_history_params)
        assert restored.status_code == 200
        restored_context = restored.json()["messages"][-1]["response_context"]
        assert restored_context["response_style"] == "listen"
        assert restored_context["memories"] == [
            {"id": preference_id, "content": None, "source_message_id": None, "status": None}
        ]
        assert source["content"] not in restored.text

        after = await send(model="deepseek-v4-flash")
        assert after["response_context"]["response_style"] == "plan"
        assert [item["id"] for item in after["response_context"]["memories"]] == [replacement_id]

        archived = await client.post(f"/v1/memories/{replacement_id}/archive")
        assert archived.status_code == 200
        profile = await client.get("/v1/profile")
        assert profile.status_code == 200
        assert all(item["key"] != "response_style" for item in profile.json())
        revoked = await send(cloud_allowed=False)
        assert revoked["response_context"]["response_style"] == "balanced"
        assert revoked["response_context"]["memories"] == []
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_unversioned_desktop_database_restores_legacy_chat(tmp_path) -> None:
    database_path = tmp_path / "legacy.db"
    app = create_app(
        Settings(
            environment="test",
            database_url=f"sqlite+aiosqlite:///{database_path.as_posix()}",
            _env_file=None,
        ),
        provider_registry=registry_with(local=RecordingProvider("local_llama")),
    )
    legacy_tables = [
        table for table in Base.metadata.sorted_tables
        if table.name != "chat_response_contexts"
    ]
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all, tables=legacy_tables)
    async with app.state.database.session() as session:
        store = ChatStore(session)
        conversation = await store.create_conversation(mode="mixed")
        await store.append_message(
            conversation.id,
            role="assistant",
            content="legacy reply",
            client_at=datetime(2026, 7, 28, tzinfo=UTC),
            timezone="UTC",
        )
        await session.commit()

    async with app.router.lifespan_context(app):
        async with app.state.database.engine.connect() as connection:
            tables = await connection.run_sync(lambda conn: inspect(conn).get_table_names())
        assert "chat_response_contexts" in tables
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/v1/chat/history/latest")
            silent = await client.post(
                "/v1/chat/stream",
                json=internal_payload(memory_mode="silent", message="silent restart"),
            )
            assert "done" in dict(parse_internal(silent.text))
        assert response.status_code == 200
        item = response.json()["messages"][0]
        assert item["content"] == "legacy reply"
        assert "response_context" not in item

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            history = (await client.get("/v1/chat/history/latest")).json()["messages"]
            assert "legacy reply" in [row["content"] for row in history]
            assert "silent restart" in [row["content"] for row in history]
            assert history[-1]["response_context"]["memory_mode"] == "silent"


@pytest.mark.asyncio
async def test_cloud_disallowed_never_calls_cloud_and_local_ignores_exhausted_cloud_budget() -> None:
    local = RecordingProvider("local_llama")
    deepseek = RecordingProvider("deepseek")
    client, app = await make_client(
        registry_with(local=local, deepseek=deepseek)
    )
    try:
        async with app.state.database.session() as session:
            await BudgetService(session, user_timezone="UTC").update_policy(
                soft_limit_cny=Decimal("0"),
                hard_limit_cny=Decimal("0"),
                hard_override=False,
                actor="user",
            )
            await session.commit()

        response = await client.post(
            "/v1/chat/stream",
            json=internal_payload(
                message="analyze complex private material",
                complexity="complex",
                cloud_allowed=False,
            ),
        )

        assert response.status_code == 200
        events = parse_internal(response.text)
        assert events[0][1]["trust"] == "local"
        assert Decimal(events[-2][1]["cost_cny"]) == Decimal("0")
        assert events[-2][1]["soft_limit_warning"] is False
        assert len(local.requests) == 1
        assert deepseek.requests == []
        async with app.state.database.session() as session:
            record = await session.scalar(select(UsageRecord))
        assert record is not None
        assert record.provider == "local_llama"
        assert record.model == "local-qwen3-8b"
        assert record.status == "succeeded"
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            "/v1/chat/stream",
            internal_payload(cloud_allowed="false"),
        ),
        (
            "/v1/chat/stream",
            internal_payload(cloud_allowed=0),
        ),
        (
            "/v1/chat/completions",
            {
                "model": "mychat-auto",
                "messages": [{"role": "user", "content": "hello"}],
                "cloud_allowed": "false",
            },
        ),
    ],
)
async def test_cloud_allowed_is_a_strict_public_boolean(
    path: str, payload: dict[str, object]
) -> None:
    client, app = await make_client(ProviderRegistry())
    try:
        response = await client.post(path, json=payload)
        assert response.status_code == 422
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_invalid_and_unavailable_models_have_distinct_safe_statuses() -> None:
    deepseek = RecordingProvider("deepseek")
    client, app = await make_client(registry_with(deepseek=deepseek))
    attacker_model = "attacker-controlled-model"
    try:
        unavailable = await client.post(
            "/v1/chat/stream",
            json=internal_payload(model="local-qwen3-8b"),
        )
        unknown = await client.post(
            "/v1/chat/stream",
            json=internal_payload(model=attacker_model),
        )
        local_only = await client.post(
            "/v1/chat/stream",
            json=internal_payload(cloud_allowed=False),
        )

        assert unavailable.status_code == 503
        assert unavailable.json() == {"detail": "Selected model is unavailable"}
        assert unknown.status_code == 422
        assert attacker_model not in unknown.text
        assert local_only.status_code == 503
        assert local_only.json() == {"detail": "No local model is available"}
        assert deepseek.requests == []
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_schema_validation_does_not_echo_oversized_model_input() -> None:
    client, app = await make_client(ProviderRegistry())
    private_model_input = "private-model-token-" + ("x" * 200)
    try:
        response = await client.post(
            "/v1/chat/stream",
            json=internal_payload(model=private_model_input),
        )

        assert response.status_code == 422
        assert private_model_input not in response.text
        assert "private-model-token" not in response.text
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_resolved_model",
    ["private-upstream-gguf-alias", ["private-upstream-gguf-alias"]],
)
async def test_provider_model_mismatch_is_protocol_error_and_never_leaks_alias(
    bad_resolved_model: object,
) -> None:
    private_alias = "private-upstream-gguf-alias"
    local = RecordingProvider(
        "local_llama",
        resolved_model=bad_resolved_model,
    )
    client, app = await make_client(registry_with(local=local))
    try:
        response = await client.post(
            "/v1/chat/stream",
            json=internal_payload(model="local-qwen3-8b"),
        )

        assert response.status_code == 200
        events = parse_internal(response.text)
        assert [name for name, _ in events] == ["route", "response_context", "error"]
        assert events[-1][1]["error"]["category"] == "protocol"
        assert private_alias not in response.text
        async with app.state.database.session() as session:
            record = await session.scalar(select(UsageRecord))
        assert record is not None
        assert record.status == "failed"
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_zero_event_local_failure_does_not_trigger_implicit_cloud_fallback() -> None:
    local = RecordingProvider("local_llama", explode=True)
    deepseek = RecordingProvider("deepseek")
    client, app = await make_client(
        registry_with(local=local, deepseek=deepseek)
    )
    try:
        response = await client.post(
            "/v1/chat/stream",
            json=internal_payload(message="simple local turn"),
        )

        assert response.status_code == 200
        assert [name for name, _ in parse_internal(response.text)] == [
            "route",
            "response_context",
            "error",
        ]
        assert len(local.requests) == 1
        assert deepseek.requests == []
        assert "raw-private-upstream-failure" not in response.text
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "mychat-auto",
        "local-qwen3-8b",
        "deepseek-v4-flash",
        "kimi-k3",
    ],
)
async def test_openai_responses_use_only_the_frozen_stable_route_model(
    model: str,
) -> None:
    local = RecordingProvider("local_llama")
    deepseek = RecordingProvider("deepseek")
    kimi = RecordingProvider("kimi")
    client, app = await make_client(
        registry_with(local=local, deepseek=deepseek, kimi=kimi)
    )
    try:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

        assert response.status_code == 200
        body = response.json()
        expected_model = (
            "local-qwen3-8b" if model == "mychat-auto" else model
        )
        assert body["model"] == expected_model
        assert body["mychat_route"]["model"] == expected_model
        assert body["mychat_route"]["left_device"] == (
            expected_model
            in {"deepseek-v4-flash", "deepseek-v4-pro", "kimi-k3"}
        )
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_openai_stream_chunks_keep_one_stable_model_and_safe_route_metadata() -> None:
    local = RecordingProvider("local_llama")
    client, app = await make_client(registry_with(local=local))
    try:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "local-qwen3-8b",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )

        assert response.status_code == 200
        assert response.text.count("data: [DONE]") == 1
        chunks = [
            json.loads(frame.removeprefix("data: "))
            for frame in response.text.strip().split("\n\n")
            if frame != "data: [DONE]"
        ]
        assert all(
            chunk.get("model") == "local-qwen3-8b"
            for chunk in chunks
            if "error" not in chunk
        )
        route_chunks = [
            chunk["mychat_route"]
            for chunk in chunks
            if "mychat_route" in chunk
        ]
        assert route_chunks
        assert all(route["left_device"] is False for route in route_chunks)
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_openai_model_mismatch_is_sanitized_for_both_response_modes(
    stream: bool,
) -> None:
    private_alias = "private-openai-upstream-alias"
    local = RecordingProvider(
        "local_llama",
        resolved_model=private_alias,
    )
    client, app = await make_client(registry_with(local=local))
    try:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "local-qwen3-8b",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": stream,
            },
        )

        assert response.status_code == (200 if stream else 502)
        assert private_alias not in response.text
        assert "Chat completion failed" in response.text
        if stream:
            assert response.text.count("data: [DONE]") == 1
        async with app.state.database.session() as session:
            record = await session.scalar(select(UsageRecord))
        assert record is not None
        assert record.status == "failed"
    finally:
        await client.aclose()
        await app.state.database.dispose()

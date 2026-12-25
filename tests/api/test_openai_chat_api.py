from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal

import httpx
import pytest
from sqlalchemy import func, select

from mychat.app import create_app
from mychat.chat.models import ChatMessage, UsageRecord
from mychat.chat.service import BudgetService
from mychat.config import Settings
from mychat.db import Base
from mychat.providers.types import (
    ProviderEvent,
    ProviderRequest,
    ProviderToolCallFragment,
    ProviderUsage,
)


class OpenAIFakeProvider:
    name = "deepseek"

    def __init__(self, *, tool_call: bool = False) -> None:
        self.requests: list[ProviderRequest] = []
        self.tool_call = tool_call
        self.executed = False

    async def stream(self, request: ProviderRequest):
        self.requests.append(request)
        if self.tool_call:
            yield ProviderEvent(
                kind="tool_call_delta",
                tool_call=ProviderToolCallFragment(
                    index=0,
                    id="call_1",
                    name="lookup",
                    arguments_delta='{"query":',
                ),
                resolved_model=request.model,
            )
            yield ProviderEvent(
                kind="tool_call_delta",
                tool_call=ProviderToolCallFragment(
                    index=0,
                    arguments_delta='"tea"}',
                ),
                resolved_model=request.model,
            )
        else:
            yield ProviderEvent(
                kind="text_delta", text="hello ", resolved_model=request.model
            )
            yield ProviderEvent(
                kind="text_delta", text="world", resolved_model=request.model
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
        yield ProviderEvent(
            kind="done",
            finish_reason="tool_calls" if self.tool_call else "stop",
            resolved_model=request.model,
        )


class OpenAIExplodingProvider:
    name = "deepseek"

    async def stream(self, request: ProviderRequest):
        del request
        if False:
            yield
        raise RuntimeError("sk-OPENAI_RAW_SECRET")


class OpenAIUsageThenProtocolFailureProvider:
    name = "deepseek"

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
        yield ProviderEvent(
            kind="text_delta", text="invalid-after-usage", resolved_model=request.model
        )


async def make_openai_client(provider):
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
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    return client, app


def openai_payload(*, stream: bool, include_usage: bool | None = None):
    payload: dict[str, object] = {
        "model": "deepseek-v4-flash",
        "messages": [
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": "Say hello"},
        ],
        "stream": stream,
        "max_tokens": 32,
    }
    if include_usage is not None:
        payload["stream_options"] = {"include_usage": include_usage}
    return payload


@pytest.mark.asyncio
async def test_openai_nonstream_response_and_usage_shape() -> None:
    provider = OpenAIFakeProvider()
    client, app = await make_openai_client(provider)
    try:
        response = await client.post(
            "/v1/chat/completions", json=openai_payload(stream=False)
        )
        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "chat.completion"
        assert body["id"].startswith("chatcmpl-")
        assert body["model"] == "deepseek-v4-flash"
        assert body["choices"] == [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello world"},
                "finish_reason": "stop",
            }
        ]
        assert body["usage"]["prompt_tokens"] == 5
        assert body["usage"]["completion_tokens"] == 4
        assert body["usage"]["total_tokens"] == 9
        assert provider.requests[0].messages[-1].content.startswith("Say hello")
        async with app.state.database.session() as session:
            usage = await session.scalar(select(UsageRecord))
        assert usage is not None
        assert usage.status == "succeeded"
        assert not hasattr(usage, "prompt")
        assert not hasattr(usage, "response")
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_openai_endpoint_cannot_bypass_monthly_hard_limit() -> None:
    provider = OpenAIFakeProvider()
    client, app = await make_openai_client(provider)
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
            "/v1/chat/completions", json=openai_payload(stream=False)
        )
        assert response.status_code == 402
        assert provider.requests == []
        async with app.state.database.session() as session:
            rejected = await session.scalar(select(UsageRecord))
        assert rejected is not None
        assert rejected.status == "rejected"
        assert rejected.cost_cny == Decimal("0")
        assert rejected.reserved_cost_cny > 0
        assert rejected.estimated_input_tokens > 0
        assert rejected.requested_output_tokens == 32
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_openai_errors_are_sanitized_and_failed_usage_is_durable(
    stream: bool,
) -> None:
    client, app = await make_openai_client(OpenAIExplodingProvider())
    try:
        response = await client.post(
            "/v1/chat/completions", json=openai_payload(stream=stream)
        )
        assert response.status_code == (200 if stream else 502)
        assert "sk-OPENAI_RAW_SECRET" not in response.text
        assert "Chat completion failed" in response.text
        if stream:
            assert response.text.count("data: [DONE]") == 1
        async with app.state.database.session() as session:
            usage = await session.scalar(select(UsageRecord))
            count = await session.scalar(
                select(func.count()).select_from(UsageRecord)
            )
        assert count == 1
        assert usage is not None
        assert usage.status == "failed"
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_openai_delivery_failure_keeps_exact_terminal_usage(stream: bool) -> None:
    client, app = await make_openai_client(OpenAIUsageThenProtocolFailureProvider())
    try:
        response = await client.post(
            "/v1/chat/completions", json=openai_payload(stream=stream)
        )

        assert response.status_code == (200 if stream else 502)
        async with app.state.database.session() as session:
            record = await session.scalar(select(UsageRecord))
            assistant_count = await session.scalar(
                select(func.count())
                .select_from(ChatMessage)
                .where(ChatMessage.role == "assistant")
            )
            monthly = await BudgetService(session, user_timezone="UTC").monthly_total(
                datetime.now(UTC)
            )
        assert record is not None
        assert record.status == "failed"
        assert record.cache_hit_input_tokens == 2
        assert record.cache_miss_input_tokens == 3
        assert record.completion_tokens == 4
        assert record.reasoning_tokens == 1
        assert record.total_tokens == 9
        # 2 hit, 3 miss and 4 output tokens at the exact Flash CNY quote
        # produce 0.00001112832 CNY, stored at 9 decimal places.
        assert record.cost_cny == Decimal("0.000011128")
        assert monthly == Decimal("0.000011128")
        assert assistant_count == 0
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("include_usage", [False, True])
async def test_openai_stream_has_exactly_one_done_and_optional_usage_chunk(
    include_usage: bool,
) -> None:
    provider = OpenAIFakeProvider()
    client, app = await make_openai_client(provider)
    try:
        response = await client.post(
            "/v1/chat/completions",
            json=openai_payload(stream=True, include_usage=include_usage),
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.text.count("data: [DONE]") == 1
        frames = [
            frame
            for frame in response.text.strip().split("\n\n")
            if frame != "data: [DONE]"
        ]
        chunks = [json.loads(frame.removeprefix("data: ")) for frame in frames]
        assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
        usage_chunks = [chunk for chunk in chunks if chunk.get("usage") is not None]
        assert len(usage_chunks) == (1 if include_usage else 0)
        if include_usage:
            assert usage_chunks[0]["choices"] == []
            assert usage_chunks[0]["usage"]["total_tokens"] == 9
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_openai_tool_calls_are_translated_but_never_executed() -> None:
    provider = OpenAIFakeProvider(tool_call=True)
    client, app = await make_openai_client(provider)
    try:
        payload = openai_payload(stream=False)
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up local data",
                    "parameters": {"type": "object"},
                },
            }
        ]
        response = await client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200
        choice = response.json()["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["tool_calls"] == [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"query":"tea"}'},
            }
        ]
        assert provider.executed is False
        assert provider.requests[0].tools[0].name == "lookup"
    finally:
        await client.aclose()
        await app.state.database.dispose()

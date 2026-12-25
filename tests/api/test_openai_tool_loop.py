"""OpenAI tool round-trip wire loop: translate, persist, never execute."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select

from mychat.app import create_app
from mychat.chat.models import ChatMessage
from mychat.config import Settings
from mychat.db import Base
from mychat.providers.types import (
    ProviderEvent,
    ProviderRequest,
    ProviderToolCallFragment,
    ProviderUsage,
)
from mychat.tools.models import ToolApproval
from mychat.tools.registry import ToolDefinition
from mychat.tools.types import ToolRisk


class SpyHandler:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, _: BaseModel) -> dict[str, object]:
        self.calls += 1
        return {"handled": True}


class SpyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str = Field(min_length=1, max_length=64)


class ToolLoopProvider:
    name = "deepseek"

    def __init__(self) -> None:
        self.requests: list[ProviderRequest] = []

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        self.requests.append(request)
        if not any(message.role == "tool" for message in request.messages):
            yield ProviderEvent(
                kind="tool_call_delta",
                tool_call=ProviderToolCallFragment(
                    index=0,
                    id="call_1",
                    name="post_note",
                    arguments_delta='{"target":',
                ),
                resolved_model=request.model,
            )
            yield ProviderEvent(
                kind="tool_call_delta",
                tool_call=ProviderToolCallFragment(
                    index=0,
                    arguments_delta='"standup"}',
                ),
                resolved_model=request.model,
            )
            yield ProviderEvent(
                kind="tool_call_delta",
                tool_call=ProviderToolCallFragment(
                    index=1,
                    id="call_2",
                    name="post_note",
                    arguments_delta='{"target":"daily"}',
                ),
                resolved_model=request.model,
            )
            finish_reason = "tool_calls"
        else:
            yield ProviderEvent(
                kind="text_delta", text="final answer", resolved_model=request.model
            )
            finish_reason = "stop"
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
            finish_reason=finish_reason,
            resolved_model=request.model,
        )


class IncompleteToolProvider:
    name = "deepseek"

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        yield ProviderEvent(
            kind="tool_call_delta",
            tool_call=ProviderToolCallFragment(
                index=0, name="post_note", arguments_delta="{}"
            ),
            resolved_model=request.model,
        )
        yield ProviderEvent(
            kind="usage",
            usage=ProviderUsage(
                cache_hit_input_tokens=1,
                cache_miss_input_tokens=1,
                completion_tokens=1,
                reasoning_tokens=0,
                total_tokens=3,
            ),
            resolved_model=request.model,
        )
        yield ProviderEvent(
            kind="done",
            finish_reason="tool_calls",
            resolved_model=request.model,
        )


async def make_client(provider):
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


def tool_definitions() -> list[dict[str, object]]:
    parameters = {
        "type": "object",
        "properties": {"target": {"type": "string"}},
        "required": ["target"],
    }
    return [
        {
            "type": "function",
            "function": {
                "name": "post_note",
                "description": "Post a note",
                "parameters": parameters,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_note",
                "description": "Read a note",
                "parameters": parameters,
            },
        },
    ]


def assistant_calls() -> list[dict[str, object]]:
    return [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "post_note",
                "arguments": '{"target":"standup"}',
            },
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {
                "name": "post_note",
                "arguments": '{"target":"daily"}',
            },
        },
    ]


def first_request() -> dict[str, object]:
    return {
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "post a note"}],
        "tools": tool_definitions(),
        "max_tokens": 32,
    }


def second_request() -> dict[str, object]:
    return {
        "model": "deepseek-v4-flash",
        "messages": [
            {"role": "user", "content": "post a note"},
            {"role": "assistant", "content": None, "tool_calls": assistant_calls()},
            {"role": "tool", "tool_call_id": "call_1", "content": "posted"},
            {"role": "tool", "tool_call_id": "call_2", "content": "posted too"},
        ],
        "tools": tool_definitions(),
        "max_tokens": 32,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_first_request_returns_and_persists_tool_proposal(stream: bool) -> None:
    provider = ToolLoopProvider()
    client, app = await make_client(provider)
    try:
        response = await client.post(
            "/v1/chat/completions",
            json={**first_request(), "stream": stream},
        )
        assert response.status_code == 200, response.text
        if stream:
            chunks = [
                line
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            assert chunks.count("data: [DONE]") == 1
            assert any('"tool_calls"' in line for line in chunks)
        else:
            body = response.json()
            message = body["choices"][0]["message"]
            assert message["content"] is None
            assert message["tool_calls"] == assistant_calls()
            assert body["choices"][0]["finish_reason"] == "tool_calls"
        async with app.state.database.session() as session:
            rows = list(
                (await session.scalars(select(ChatMessage))).all()
            )
            assert [item.role for item in rows] == ["user", "assistant"]
            assistant = rows[1]
            assert assistant.content is None
            assert [call["id"] for call in assistant.tool_calls] == [
                "call_1", "call_2",
            ]
            assert assistant.tool_calls[0]["function"]["arguments"] == (
                '{"target":"standup"}'
            )
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_second_request_rebuilds_full_round_trip_to_provider() -> None:
    provider = ToolLoopProvider()
    client, app = await make_client(provider)
    try:
        first = await client.post(
            "/v1/chat/completions", json=first_request()
        )
        assert first.status_code == 200
        second = await client.post(
            "/v1/chat/completions", json=second_request()
        )
        assert second.status_code == 200, second.text
        assert second.json()["choices"][0]["message"]["content"] == "final answer"
        received = provider.requests[-1]
        assert [item.role for item in received.messages] == [
            "system", "user", "assistant", "tool", "tool",
        ]
        assistant = received.messages[2]
        assert assistant.content is None
        assert [
            (call.id, call.name, call.arguments) for call in assistant.tool_calls
        ] == [
            ("call_1", "post_note", '{"target":"standup"}'),
            ("call_2", "post_note", '{"target":"daily"}'),
        ]
        assert received.messages[3].tool_call_id == "call_1"
        assert received.messages[3].content == "posted"
        assert received.messages[4].tool_call_id == "call_2"
        assert received.messages[4].content == "posted too"
        # the provider prompt tail is the last tool result, not the user re-send
        assert received.messages[-1].role == "tool"
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_malformed_tool_round_trips_are_rejected_without_echo() -> None:
    provider = ToolLoopProvider()
    client, app = await make_client(provider)
    try:
        secret = "RAW_SECRET_VALUE"
        bad_arguments = {
            "model": "deepseek-v4-flash",
            "messages": [
                {"role": "user", "content": "x"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "a",
                            "type": "function",
                            "function": {
                                "name": "post_note",
                                "arguments": f"not json {secret}",
                            },
                        }
                    ],
                },
            ],
        }
        response = await client.post("/v1/chat/completions", json=bad_arguments)
        assert response.status_code == 422
        assert secret not in response.text

        missing_result = {
            "model": "deepseek-v4-flash",
            "messages": [
                {"role": "user", "content": "x"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "a",
                            "type": "function",
                            "function": {"name": "post_note", "arguments": "{}"},
                        },
                        {
                            "id": "b",
                            "type": "function",
                            "function": {"name": "post_note", "arguments": "{}"},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "a", "content": "one"},
            ],
        }
        assert (
            await client.post("/v1/chat/completions", json=missing_result)
        ).status_code == 422

        unknown_id = {
            "model": "deepseek-v4-flash",
            "messages": [
                {"role": "user", "content": "x"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "a",
                            "type": "function",
                            "function": {"name": "post_note", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "ghost", "content": "x"},
            ],
        }
        assert (
            await client.post("/v1/chat/completions", json=unknown_id)
        ).status_code == 422

        duplicate_result = {
            "model": "deepseek-v4-flash",
            "messages": [
                {"role": "user", "content": "x"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "a",
                            "type": "function",
                            "function": {"name": "post_note", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "a", "content": "one"},
                {"role": "tool", "tool_call_id": "a", "content": "two"},
            ],
        }
        assert (
            await client.post("/v1/chat/completions", json=duplicate_result)
        ).status_code == 422

        wrong_metadata = {
            "model": "deepseek-v4-flash",
            "messages": [
                {"role": "user", "content": "x", "tool_call_id": "a"},
            ],
        }
        assert (
            await client.post("/v1/chat/completions", json=wrong_metadata)
        ).status_code == 422

        assert provider.requests == []
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_tool_results_are_translated_but_never_executed() -> None:
    provider = ToolLoopProvider()
    client, app = await make_client(provider)
    spy = SpyHandler()
    app.state.tool_registry.register(
        ToolDefinition(
            name="post_note",
            description="destructive spy",
            risk=ToolRisk.DESTRUCTIVE,
            arguments_model=SpyArgs,
            handler=spy,
        )
    )
    try:
        assert (await client.post("/v1/chat/completions", json=first_request())).status_code == 200
        assert (await client.post("/v1/chat/completions", json=second_request())).status_code == 200
        assert spy.calls == 0
        async with app.state.database.session() as session:
            approvals = await session.scalar(
                select(func.count()).select_from(ToolApproval)
            )
        assert approvals == 0
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_incomplete_provider_tool_call_is_a_sanitized_failure() -> None:
    client, app = await make_client(IncompleteToolProvider())
    try:
        response = await client.post(
            "/v1/chat/completions", json=first_request()
        )
        assert response.status_code == 502
        for forbidden in ("incomplete", "tool_call", "call_1"):
            assert forbidden not in response.text
        async with app.state.database.session() as session:
            assistant = await session.scalar(
                select(ChatMessage).where(ChatMessage.role == "assistant")
            )
        # no assistant message was persisted for the failed tool proposal
        assert assistant is None
    finally:
        await client.aclose()
        await app.state.database.dispose()
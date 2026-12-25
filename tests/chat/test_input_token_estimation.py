from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest

from mychat.chat.estimation import (
    REQUEST_WRAPPER_OVERHEAD_BYTES,
    estimate_request_input_tokens,
)
from mychat.chat.prompt import PromptAssembler
from mychat.chat.service import ChatStore, ChatTurnService
from mychat.providers.deepseek import DeepSeekProvider
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import (
    ProviderEvent,
    ProviderMessage,
    ProviderRequest,
    ProviderToolDefinition,
)


class _StubProvider:
    def __init__(self, name: str) -> None:
        self.name = name

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        del request
        if False:
            yield ProviderEvent(kind="done")


def _registry(*, local: bool = False) -> ProviderRegistry:
    registry = ProviderRegistry()
    if local:
        registry.register(
            _StubProvider("local_llama"),
            models=("local-qwen3-8b",),
        )
    else:
        registry.register(_StubProvider("deepseek"))
    return registry


class _ComplexPromptAssembler(PromptAssembler):
    def assemble(self, **_kwargs: object) -> tuple[ProviderMessage, ...]:
        return (
            ProviderMessage(
                role="system",
                content="system ASCII",
                name="system-name-🙂",
            ),
            ProviderMessage(role="user", content="历史中文"),
            ProviderMessage(role="assistant", content="assistant reply"),
            ProviderMessage(
                role="tool",
                content='{"结果":"好"}',
                tool_call_id="call_工具_🙂",
            ),
            ProviderMessage(role="user", content="final 🚀"),
        )


@pytest.mark.asyncio
async def test_prepare_estimate_covers_complete_serialized_provider_request(
    session,
) -> None:
    store = ChatStore(session)
    conversation = await store.create_conversation(mode="mixed")
    started_at = datetime(2026, 7, 26, tzinfo=UTC)
    await store.append_message(
        conversation.id,
        role="user",
        content="ASCII history",
        client_at=started_at,
        timezone="UTC",
    )
    await store.append_message(
        conversation.id,
        role="assistant",
        content="中文经历",
        client_at=started_at + timedelta(seconds=1),
        timezone="UTC",
    )
    service = ChatTurnService(
        session,
        user_timezone="UTC",
        provider_registry=_registry(),
        prompt_assembler=_ComplexPromptAssembler(),
    )
    seed = await service.persist_user(
        conversation_id=conversation.id,
        message="emoji 🙂",
        client_at=started_at + timedelta(seconds=2),
        timezone="UTC",
        mode=None,
    )
    tool = ProviderToolDefinition(
        name="lookup_资料",
        description="查找 nested 🙂 data",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "中文 and emoji 🚀",
                },
                "filters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "标签": {"type": "string"},
                            "active": {"type": "boolean"},
                        },
                    },
                },
            },
            "required": ["query"],
        },
    )

    prepared = await service.prepare(
        seed,
        request_id="req-utf8-estimate",
        complexity="complex",
        model="deepseek-v4-pro",
        cloud_allowed=True,
        thinking=True,
        reasoning_effort="high",
        max_output_tokens=20,
        temperature=0.25,
        top_p=0.75,
        tools=(tool,),
    )

    payload = DeepSeekProvider._request_payload(
        prepared.request,
        prepared.request.model,
    )
    serialized_payload_bytes = len(
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    content_bytes = sum(
        len(message.content.encode("utf-8"))
        for message in prepared.request.messages
    )
    expected_envelope = {
        "request_id": prepared.request.request_id,
        "model": prepared.request.model,
        "messages": [
            {
                "role": message.role,
                "content": message.content,
                "name": message.name,
                "tool_call_id": message.tool_call_id,
            }
            for message in prepared.request.messages
        ],
        "max_tokens": prepared.request.max_output_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "thinking": {"type": "enabled"},
        "temperature": 0.25,
        "top_p": 0.75,
        "reasoning_effort": "high",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_资料",
                    "description": "查找 nested 🙂 data",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "中文 and emoji 🚀",
                            },
                            "filters": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "标签": {"type": "string"},
                                        "active": {"type": "boolean"},
                                    },
                                },
                            },
                        },
                        "required": ["query"],
                    },
                },
            }
        ],
    }
    expected_estimate = (
        len(
            json.dumps(
                expected_envelope,
                ensure_ascii=True,
                sort_keys=True,
            ).encode("utf-8")
        )
        + REQUEST_WRAPPER_OVERHEAD_BYTES
    )
    assert content_bytes < serialized_payload_bytes
    assert estimate_request_input_tokens(prepared.request) == expected_estimate
    assert prepared.reservation.record.estimated_input_tokens == expected_estimate
    assert (
        prepared.reservation.record.estimated_input_tokens
        >= serialized_payload_bytes
    )


class _EmptyPromptAssembler(PromptAssembler):
    def assemble(self, **_kwargs: object) -> tuple[ProviderMessage, ...]:
        return (ProviderMessage(role="system", content=" "),)


@pytest.mark.asyncio
async def test_prepare_estimate_is_at_least_one_for_empty_message_content(
    session,
) -> None:
    service = ChatTurnService(
        session,
        user_timezone="UTC",
        provider_registry=_registry(local=True),
        prompt_assembler=_EmptyPromptAssembler(),
    )
    seed = await service.persist_user(
        conversation_id=None,
        message="not forwarded by the test assembler",
        client_at=datetime(2026, 7, 26, tzinfo=UTC),
        timezone="UTC",
        mode=None,
    )

    prepared = await service.prepare(
        seed,
        request_id="req-minimum-estimate",
        complexity=None,
        model=None,
        cloud_allowed=True,
        thinking=None,
        reasoning_effort=None,
        max_output_tokens=20,
    )

    assert prepared.reservation.record.estimated_input_tokens >= 1

from __future__ import annotations

import json
import gzip
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from mychat.providers.deepseek import DeepSeekProvider
from mychat.providers.types import (
    ProviderError,
    ProviderErrorCategory,
    ProviderMessage,
    ProviderRequest,
    ProviderToolDefinition,
)


class ChunkStream(httpx.AsyncByteStream):
    def __init__(
        self,
        chunks: list[bytes],
        *,
        error_after: int | None = None,
    ) -> None:
        self.chunks = chunks
        self.error_after = error_after
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index, chunk in enumerate(self.chunks):
            if self.error_after == index:
                raise httpx.ReadTimeout("raw upstream timeout contains sk-secret")
            yield chunk
        if self.error_after == len(self.chunks):
            raise httpx.ReadTimeout("raw upstream timeout contains sk-secret")

    async def aclose(self) -> None:
        self.closed = True


def _request(
    *,
    thinking: bool = False,
    reasoning_effort: str | None = None,
    tools: tuple[ProviderToolDefinition, ...] = (),
) -> ProviderRequest:
    return ProviderRequest(
        request_id="req-deepseek",
        model="deepseek-v4-flash",
        messages=(ProviderMessage(role="user", content="你好"),),
        max_output_tokens=321,
        temperature=0.2,
        top_p=0.9,
        thinking=thinking,
        reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
        tools=tools,
    )


def _sse(*payloads: dict[str, Any] | str, newline: str = "\n") -> bytes:
    pieces: list[str] = []
    for payload in payloads:
        data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        pieces.append(f"data: {data}{newline}{newline}")
    return "".join(pieces).encode()


def _text_payload(text: str, *, finish_reason: str | None = None) -> dict[str, Any]:
    return {
        "id": "chat-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "deepseek-v4-flash",
        "choices": [
            {
                "index": 0,
                "delta": {"content": text},
                "finish_reason": finish_reason,
            }
        ],
        "usage": None,
    }


def _usage_payload() -> dict[str, Any]:
    return {
        "id": "chat-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "deepseek-v4-flash",
        "choices": [],
        "usage": {
            "prompt_tokens": 7,
            "completion_tokens": 5,
            "total_tokens": 12,
            "prompt_cache_hit_tokens": 2,
            "prompt_cache_miss_tokens": 5,
            "completion_tokens_details": {"reasoning_tokens": 3},
        },
    }


def _reasoning_payload(text: str) -> dict[str, Any]:
    payload = _text_payload("")
    payload["choices"][0]["delta"] = {"reasoning_content": text}
    return payload


async def _client_for(
    handler: Callable[[httpx.Request], httpx.Response]
) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_payload_uses_official_url_server_auth_and_explicitly_disables_thinking() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        content = _sse(_text_payload("ok", finish_reason="stop"), _usage_payload(), "[DONE]")
        return httpx.Response(200, stream=ChunkStream([content]))

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    assert [event.kind for event in events] == ["text_delta", "usage", "done"]
    assert str(captured[0].url) == "https://api.deepseek.com/chat/completions"
    assert captured[0].headers["authorization"] == "Bearer sk-secret"
    body = json.loads(captured[0].content)
    assert body["model"] == "deepseek-v4-flash"
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["thinking"] == {"type": "disabled"}
    assert body["max_tokens"] == 321
    assert body["temperature"] == 0.2
    assert body["top_p"] == 0.9
    assert "sk-secret" not in repr(provider)


@pytest.mark.asyncio
async def test_thinking_and_tools_are_serialized_without_execution() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            stream=ChunkStream(
                [_sse(_text_payload("ok"), _usage_payload(), "[DONE]")]
            ),
        )

    tool = ProviderToolDefinition(
        name="read_note",
        description="Read a note",
        parameters={"type": "object", "properties": {"id": {"type": "string"}}},
    )
    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        _ = [
            event
            async for event in provider.stream(
                _request(thinking=True, reasoning_effort="max", tools=(tool,))
            )
        ]

    assert bodies[0]["thinking"] == {"type": "enabled"}
    assert bodies[0]["reasoning_effort"] == "max"
    assert bodies[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "read_note",
                "description": "Read a note",
                "parameters": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                },
            },
        }
    ]


@pytest.mark.asyncio
async def test_sse_parser_handles_every_utf8_byte_boundary_and_final_empty_choices_usage() -> None:
    wire = _sse(
        _text_payload("你"),
        _text_payload("好", finish_reason="stop"),
        _usage_payload(),
        "[DONE]",
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([bytes([byte]) for byte in wire]))

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    assert "".join(event.text or "" for event in events) == "你好"
    usage = next(event.usage for event in events if event.kind == "usage")
    assert usage.cache_hit_input_tokens == 2
    assert usage.cache_miss_input_tokens == 5
    assert usage.completion_tokens == 5
    assert usage.reasoning_tokens == 3
    assert usage.total_tokens == 12
    assert events[-1].kind == "done"
    assert events[-1].finish_reason == "stop"


@pytest.mark.asyncio
async def test_compressed_sse_is_decoded_before_utf8_event_parsing() -> None:
    compressed = gzip.compress(
        _sse(_text_payload("compressed"), _usage_payload(), "[DONE]")
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-encoding": "gzip"},
            stream=ChunkStream([compressed[:7], compressed[7:]]),
        )

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    assert "".join(event.text or "" for event in events) == "compressed"


@pytest.mark.asyncio
async def test_reasoning_content_is_emitted_separately_from_visible_text() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=ChunkStream(
                [
                    _sse(
                        _reasoning_payload("internal reasoning"),
                        _text_payload("answer", finish_reason="stop"),
                        _usage_payload(),
                        "[DONE]",
                    )
                ]
            ),
        )

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        events = [event async for event in provider.stream(_request(thinking=True))]

    assert [(event.kind, event.text) for event in events[:2]] == [
        ("reasoning_delta", "internal reasoning"),
        ("text_delta", "answer"),
    ]


@pytest.mark.asyncio
async def test_sse_parser_supports_crlf_comments_and_multiline_data() -> None:
    payload = json.dumps(_text_payload("multi"), separators=(",", ":"))
    split_at = payload.index('"choices"')
    wire = (
        ": keep-alive\r\n"
        "event: ignored\r\n"
        f"data: {payload[:split_at]}\r\n"
        f"data: {payload[split_at:]}\r\n"
        "\r\n"
    ).encode() + _sse(_usage_payload(), "[DONE]", newline="\r\n")

    def handler(_request: httpx.Request) -> httpx.Response:
        chunks = [wire[:1], wire[1:17], wire[17:31], wire[31:]]
        return httpx.Response(200, stream=ChunkStream(chunks))

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    assert events[0].kind == "text_delta"
    assert events[0].text == "multi"
    assert events[-2].kind == "usage"
    assert events[-1].kind == "done"


@pytest.mark.asyncio
async def test_tool_call_fragments_are_ordered_and_never_executed_or_parsed() -> None:
    first = {
        **_text_payload(""),
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "read_note", "arguments": '{"id":'},
                        }
                    ]
                },
                "finish_reason": None,
            }
        ],
    }
    second = {
        **_text_payload(""),
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": '"42"}'}}
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, stream=ChunkStream([_sse(first, second, _usage_payload(), "[DONE]")])
        )

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    fragments = [event.tool_call for event in events if event.kind == "tool_call_delta"]
    assert [fragment.arguments_delta for fragment in fragments if fragment] == [
        '{"id":',
        '"42"}',
    ]
    assert fragments[0].id == "call-1"  # type: ignore[union-attr]
    assert fragments[0].name == "read_note"  # type: ignore[union-attr]
    assert fragments[1].id is None  # type: ignore[union-attr]
    assert events[-1].finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_conflicting_or_missing_tool_fragments_raise_safe_protocol_error() -> None:
    malformed = {
        **_text_payload(""),
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": "secret raw args"}}
                    ]
                },
                "finish_reason": None,
            }
        ],
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([_sse(malformed, "[DONE]")]))

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        with pytest.raises(ProviderError) as caught:
            _ = [event async for event in provider.stream(_request())]

    assert caught.value.category == ProviderErrorCategory.PROTOCOL
    assert caught.value.retryable is False
    assert "secret raw args" not in str(caught.value)


@pytest.mark.parametrize(
    "tool_calls",
    [
        [
            {
                "index": 1,
                "id": "call-1",
                "function": {"name": "tool", "arguments": "{}"},
            }
        ],
        [
            {
                "index": 0,
                "id": "call-1",
                "function": {"name": "tool", "arguments": ""},
            }
        ],
    ],
)
@pytest.mark.asyncio
async def test_out_of_order_or_conflicting_tool_identity_is_a_safe_protocol_error(
    tool_calls: list[dict[str, Any]],
) -> None:
    first = {
        **_text_payload(""),
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": tool_calls},
                "finish_reason": None,
            }
        ],
    }
    if tool_calls[0]["index"] == 0:
        second_calls = [
            {
                "index": 0,
                "id": "conflicting-id",
                "function": {"name": "conflicting-name", "arguments": "private"},
            }
        ]
        wire = _sse(
            first,
            {
                **_text_payload(""),
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": second_calls},
                        "finish_reason": None,
                    }
                ],
            },
            "[DONE]",
        )
    else:
        wire = _sse(first, "[DONE]")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([wire]))

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        with pytest.raises(ProviderError) as caught:
            _ = [event async for event in provider.stream(_request())]

    assert caught.value.category == ProviderErrorCategory.PROTOCOL
    assert "private" not in str(caught.value)


@pytest.mark.asyncio
async def test_done_terminates_exactly_once_and_ignores_trailing_data() -> None:
    wire = _sse(
        _text_payload("before", finish_reason="stop"),
        _usage_payload(),
        "[DONE]",
        _text_payload("must-not-appear"),
        "[DONE]",
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([wire]))

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    assert "".join(event.text or "" for event in events) == "before"
    assert [event.kind for event in events].count("done") == 1


@pytest.mark.parametrize(
    "wire",
    [
        _sse(_text_payload("no done"), _usage_payload()),
        _sse(_text_payload("no usage"), "[DONE]"),
    ],
)
@pytest.mark.asyncio
async def test_missing_done_or_terminal_usage_is_an_explicit_protocol_error(
    wire: bytes,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([wire]))

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        with pytest.raises(ProviderError) as caught:
            _ = [event async for event in provider.stream(_request())]

    assert caught.value.category == ProviderErrorCategory.PROTOCOL


@pytest.mark.asyncio
async def test_terminal_usage_shared_with_final_choice_matches_real_wire() -> None:
    final = _usage_payload()
    final["choices"] = [
        {"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}
    ]
    wire = _sse(_text_payload("ok"), final, "[DONE]")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([wire]))

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    assert [event.kind for event in events] == ["text_delta", "usage", "done"]
    assert events[-1].finish_reason == "stop"


@pytest.mark.asyncio
async def test_content_shared_with_usage_is_streamed_before_terminal_usage() -> None:
    combined = _usage_payload()
    combined["choices"] = _text_payload("late")["choices"]
    wire = _sse(combined, "[DONE]")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([wire]))

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    assert [event.kind for event in events] == ["text_delta", "usage", "done"]
    assert events[0].text == "late"


@pytest.mark.asyncio
async def test_data_after_terminal_usage_is_rejected_before_it_can_be_exposed() -> None:
    wire = _sse(_usage_payload(), _text_payload("late"), "[DONE]")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([wire]))

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        received = []
        with pytest.raises(ProviderError) as caught:
            async for event in provider.stream(_request()):
                received.append(event)

    assert [event.kind for event in received] == ["usage"]
    assert caught.value.category == ProviderErrorCategory.PROTOCOL


@pytest.mark.asyncio
async def test_multiple_choices_and_invalid_utf8_fail_as_safe_protocol_errors() -> None:
    multiple = _text_payload("one")
    multiple["choices"].append(
        {"index": 1, "delta": {"content": "two"}, "finish_reason": None}
    )
    wires = [_sse(multiple, _usage_payload(), "[DONE]"), b"data: \xff\n\n"]

    for wire in wires:
        def handler(_request: httpx.Request, wire: bytes = wire) -> httpx.Response:
            return httpx.Response(200, stream=ChunkStream([wire]))

        async with await _client_for(handler) as client:
            provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
            with pytest.raises(ProviderError) as caught:
                _ = [event async for event in provider.stream(_request())]
        assert caught.value.category == ProviderErrorCategory.PROTOCOL


@pytest.mark.parametrize(
    ("status", "category", "retryable", "expected_attempts"),
    [
        (400, ProviderErrorCategory.INVALID_REQUEST, False, 1),
        (401, ProviderErrorCategory.AUTHENTICATION, False, 1),
        (402, ProviderErrorCategory.PAYMENT_REQUIRED, True, 2),
        (429, ProviderErrorCategory.RATE_LIMIT, True, 2),
        (503, ProviderErrorCategory.UNAVAILABLE, True, 2),
    ],
)
@pytest.mark.asyncio
async def test_http_errors_are_categorized_retried_only_when_safe_and_sanitized(
    status: int,
    category: ProviderErrorCategory,
    retryable: bool,
    expected_attempts: int,
) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            status,
            headers={"x-secret": "sk-secret"},
            content=b'raw provider body with sk-secret and private prompt',
        )

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(
            api_key=SecretStr("sk-secret"), client=client, max_retries=1
        )
        with pytest.raises(ProviderError) as caught:
            _ = [event async for event in provider.stream(_request())]

    assert attempts == expected_attempts
    assert caught.value.category == category
    assert caught.value.retryable is retryable
    rendered = str(caught.value)
    assert "sk-secret" not in rendered
    assert "private prompt" not in rendered
    assert "raw provider" not in rendered
    assert "sk-secret" not in repr(caught.value)
    assert "private prompt" not in repr(caught.value)


@pytest.mark.asyncio
async def test_timeout_retries_before_first_visible_delta() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(200, stream=ChunkStream([], error_after=0))
        return httpx.Response(
            200,
            stream=ChunkStream(
                [_sse(_text_payload("once"), _usage_payload(), "[DONE]")]
            ),
        )

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(
            api_key=SecretStr("sk-secret"), client=client, max_retries=1
        )
        events = [event async for event in provider.stream(_request())]

    assert attempts == 2
    assert "".join(event.text or "" for event in events) == "once"


@pytest.mark.asyncio
async def test_timeout_after_visible_delta_is_not_retried() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            200,
            stream=ChunkStream([_sse(_text_payload("visible"))], error_after=1),
        )

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(
            api_key=SecretStr("sk-secret"), client=client, max_retries=3
        )
        received = []
        with pytest.raises(ProviderError) as caught:
            async for event in provider.stream(_request()):
                received.append(event)

    assert attempts == 1
    assert received[0].text == "visible"
    assert caught.value.category == ProviderErrorCategory.TIMEOUT
    assert "sk-secret" not in str(caught.value)


@pytest.mark.asyncio
async def test_closing_consumer_generator_closes_upstream_response_promptly() -> None:
    stream = ChunkStream([_sse(_text_payload("first")), _sse(_text_payload("second"))])

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=SecretStr("sk-secret"), client=client)
        generator = provider.stream(_request())
        first = await anext(generator)
        assert first.text == "first"
        await generator.aclose()

    assert stream.closed is True


@pytest.mark.asyncio
async def test_missing_key_fails_only_when_provider_is_selected() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("no network should be attempted")

    async with await _client_for(handler) as client:
        provider = DeepSeekProvider(api_key=None, client=client)
        with pytest.raises(ProviderError) as caught:
            _ = [event async for event in provider.stream(_request())]

    assert caught.value.category == ProviderErrorCategory.AUTHENTICATION


@pytest.mark.parametrize(
    "base_url",
    [
        "http://api.deepseek.com",
        "https://evil.example",
        "https://api.deepseek.com.evil.example",
        "https://user@api.deepseek.com",
        "https://api.deepseek.com/path",
        "https://api.deepseek.com?redirect=evil",
    ],
)
def test_base_url_is_restricted_to_the_official_https_origin(base_url: str) -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    try:
        with pytest.raises(ValueError, match="official DeepSeek HTTPS origin"):
            DeepSeekProvider(
                api_key=SecretStr("sk-secret"), client=client, base_url=base_url
            )
    finally:
        import asyncio

        asyncio.run(client.aclose())

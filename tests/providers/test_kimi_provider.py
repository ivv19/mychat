from __future__ import annotations

import asyncio
import json
import ssl
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

import mychat.providers.kimi as kimi_module
from mychat.providers.kimi import KimiProvider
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
                raise httpx.ReadTimeout(
                    "raw Kimi timeout with sk-kimi-secret and private prompt"
                )
            yield chunk
        if self.error_after == len(self.chunks):
            raise httpx.ReadTimeout(
                "raw Kimi timeout with sk-kimi-secret and private prompt"
            )

    async def aclose(self) -> None:
        self.closed = True


def _request(
    *,
    model: str = "kimi-k3",
    thinking: bool = True,
    reasoning_effort: str | None = None,
    tools: tuple[ProviderToolDefinition, ...] = (),
) -> ProviderRequest:
    return ProviderRequest(
        request_id="req-kimi",
        model=model,
        messages=(ProviderMessage(role="user", content="你好，保留隐私"),),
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
        data = (
            payload
            if isinstance(payload, str)
            else json.dumps(payload, ensure_ascii=False)
        )
        pieces.append(f"data: {data}{newline}{newline}")
    return "".join(pieces).encode()


def _chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    choice: dict[str, Any] = {
        "index": 0,
        "delta": delta,
        "finish_reason": finish_reason,
    }
    if usage is not None:
        choice["usage"] = usage
    return {
        "id": "kimi-chat-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "kimi-k3",
        "choices": [choice],
    }


def _usage() -> dict[str, Any]:
    return {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "cached_tokens": 4,
        "completion_tokens_details": {"reasoning_tokens": 3},
    }


async def _client_for(
    handler: Callable[[httpx.Request], httpx.Response],
) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class UnknownAsyncTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(
        self, _request: httpx.Request
    ) -> httpx.Response:
        raise AssertionError("unsafe transport must be rejected before use")


def _uds_transport() -> httpx.AsyncBaseTransport:
    return httpx.AsyncHTTPTransport(uds=r"\\.\pipe\kimi-transport-secret")


def _unknown_transport() -> httpx.AsyncBaseTransport:
    return UnknownAsyncTransport()


def _unknown_backend_transport() -> httpx.AsyncBaseTransport:
    transport = httpx.AsyncHTTPTransport()
    transport._pool._network_backend = object()
    return transport


class UnsafeAuth(httpx.Auth):
    def auth_flow(
        self, request: httpx.Request
    ) -> Iterator[httpx.Request]:
        yield request


class AsyncClientSubclass(httpx.AsyncClient):
    pass


async def _unsafe_request_hook(_request: httpx.Request) -> None:
    raise AssertionError("event hook must never receive provider data")


def _verify_false_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(verify=False, trust_env=False)


def _custom_ca_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        verify=ssl.create_default_context(),
        trust_env=False,
    )


def _event_hook_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        event_hooks={"request": [_unsafe_request_hook]},
        trust_env=False,
    )


def _custom_auth_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(auth=UnsafeAuth(), trust_env=False)


def _subclassed_mock_client() -> httpx.AsyncClient:
    return AsyncClientSubclass(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(500)
        ),
        trust_env=False,
    )


@pytest.mark.asyncio
async def test_payload_uses_official_endpoint_k3_and_default_max_reasoning() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            stream=ChunkStream(
                [_sse(_chunk(content="好", finish_reason="stop", usage=_usage()), "[DONE]")]
            ),
        )

    async with await _client_for(handler) as client:
        provider = KimiProvider(api_key=SecretStr("sk-kimi-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    assert provider.name == "kimi"
    assert [event.kind for event in events] == ["text_delta", "usage", "done"]
    assert all(event.resolved_model == "kimi-k3" for event in events)
    assert str(captured[0].url) == "https://api.moonshot.ai/v1/chat/completions"
    assert captured[0].headers["authorization"] == "Bearer sk-kimi-secret"
    body = json.loads(captured[0].content)
    assert body == {
        "model": "kimi-k3",
        "messages": [{"role": "user", "content": "你好，保留隐私"}],
        "max_completion_tokens": 321,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "max",
    }
    rendered = repr(provider)
    assert "sk-kimi-secret" not in rendered
    assert "api.moonshot.ai" not in rendered
    assert "chat/completions" not in rendered


@pytest.mark.asyncio
async def test_explicit_reasoning_and_tools_are_serialized_without_execution() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            stream=ChunkStream(
                [_sse(_chunk(finish_reason="stop", usage=_usage()), "[DONE]")]
            ),
        )

    tool = ProviderToolDefinition(
        name="read_note",
        description="Read a note",
        parameters={"type": "object", "properties": {"id": {"type": "string"}}},
    )
    async with await _client_for(handler) as client:
        provider = KimiProvider(api_key=SecretStr("sk-kimi-secret"), client=client)
        _ = [
            event
            async for event in provider.stream(
                _request(reasoning_effort="high", tools=(tool,))
            )
        ]

    assert bodies[0]["reasoning_effort"] == "high"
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
    assert "thinking" not in bodies[0]
    assert "max_tokens" not in bodies[0]


@pytest.mark.asyncio
async def test_configured_low_reasoning_effort_is_supported() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            stream=ChunkStream(
                [_sse(_chunk(finish_reason="stop", usage=_usage()), "[DONE]")]
            ),
        )

    async with await _client_for(handler) as client:
        provider = KimiProvider(
            api_key=SecretStr("sk-kimi-secret"),
            client=client,
            default_reasoning_effort="low",
        )
        _ = [event async for event in provider.stream(_request())]

    assert bodies[0]["reasoning_effort"] == "low"


@pytest.mark.parametrize("reasoning_effort", ["low", "high", "max"])
def test_all_official_reasoning_efforts_are_valid_provider_defaults(
    reasoning_effort: str,
) -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200))
    )
    try:
        provider = KimiProvider(
            api_key=SecretStr("sk-kimi-secret"),
            client=client,
            default_reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
        )
        assert reasoning_effort in repr(provider)
    finally:
        asyncio.run(client.aclose())


def test_unknown_reasoning_effort_is_rejected() -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200))
    )
    try:
        with pytest.raises(ValueError, match="reasoning_effort"):
            KimiProvider(
                api_key=SecretStr("sk-kimi-secret"),
                client=client,
                default_reasoning_effort="medium",  # type: ignore[arg-type]
            )
    finally:
        asyncio.run(client.aclose())


@pytest.mark.parametrize(
    ("provider_request", "code"),
    [
        (_request(model="kimi-k2.6"), "unsupported_provider_model"),
        (_request(thinking=False), "provider_thinking_required"),
    ],
)
@pytest.mark.asyncio
async def test_model_and_always_thinking_constraints_fail_before_network(
    provider_request: ProviderRequest,
    code: str,
) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    async with await _client_for(handler) as client:
        provider = KimiProvider(api_key=SecretStr("sk-kimi-secret"), client=client)
        with pytest.raises(ProviderError) as caught:
            _ = [event async for event in provider.stream(provider_request)]

    assert calls == 0
    assert caught.value.category == ProviderErrorCategory.INVALID_REQUEST
    assert caught.value.code == code
    assert caught.value.retryable is False


@pytest.mark.asyncio
async def test_missing_key_fails_only_when_selected_and_without_network() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    async with await _client_for(handler) as client:
        provider = KimiProvider(api_key=None, client=client)
        with pytest.raises(ProviderError) as caught:
            _ = [event async for event in provider.stream(_request())]

    assert calls == 0
    assert caught.value.category == ProviderErrorCategory.AUTHENTICATION
    assert caught.value.code == "provider_key_missing"


@pytest.mark.parametrize(
    "base_url",
    [
        "http://api.moonshot.ai/v1",
        "https://evil.example/v1",
        "https://api.moonshot.ai.evil.example/v1",
        "https://user@api.moonshot.ai/v1",
        "https://api.moonshot.ai:443/v1",
        "https://api.moonshot.ai/v1/chat",
        "https://api.moonshot.ai/v1?redirect=evil",
        "https://api.moonshot.ai/v1#fragment",
    ],
)
def test_base_url_rejects_every_non_official_origin_shape(base_url: str) -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200))
    )
    try:
        with pytest.raises(ValueError, match="official Kimi HTTPS API base"):
            KimiProvider(
                api_key=SecretStr("sk-kimi-secret"),
                client=client,
                base_url=base_url,
            )
    finally:
        asyncio.run(client.aclose())


@pytest.mark.parametrize(
    "base_url",
    ["https://api.moonshot.ai/v1", "https://api.moonshot.ai/v1/"],
)
def test_base_url_accepts_only_optional_trailing_slash(base_url: str) -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200))
    )
    try:
        provider = KimiProvider(
            api_key=SecretStr("sk-kimi-secret"),
            client=client,
            base_url=base_url,
        )
        assert "api.moonshot.ai" not in repr(provider)
    finally:
        asyncio.run(client.aclose())


@pytest.mark.asyncio
async def test_injected_proxy_client_is_rejected_before_any_request() -> None:
    async with httpx.AsyncClient(proxy="http://127.0.0.1:9876") as client:
        with pytest.raises(ValueError, match="isolated test transport"):
            KimiProvider(api_key=SecretStr("sk-kimi-secret"), client=client)


@pytest.mark.asyncio
async def test_transport_level_proxy_is_rejected_without_disclosure() -> None:
    proxy_url = "http://proxy-user:proxy-secret@127.0.0.1:9876"
    transport = httpx.AsyncHTTPTransport(proxy=proxy_url)
    async with httpx.AsyncClient(
        transport=transport,
        trust_env=False,
    ) as client:
        with pytest.raises(ValueError) as caught:
            KimiProvider(
                api_key=SecretStr("sk-kimi-secret"),
                client=client,
            )

    rendered = f"{caught.value!s} {caught.value!r}"
    assert str(caught.value) == (
        "injected client is allowed only with the isolated test transport"
    )
    assert "proxy-user" not in rendered
    assert "proxy-secret" not in rendered
    assert "127.0.0.1" not in rendered


@pytest.mark.parametrize(
    "transport_factory",
    [_uds_transport, _unknown_transport, _unknown_backend_transport],
    ids=["uds", "unknown-transport", "unknown-backend"],
)
@pytest.mark.asyncio
async def test_non_default_transport_or_backend_is_rejected_without_disclosure(
    transport_factory: Callable[[], httpx.AsyncBaseTransport],
) -> None:
    async with httpx.AsyncClient(
        transport=transport_factory(),
        trust_env=False,
    ) as client:
        with pytest.raises(ValueError) as caught:
            KimiProvider(
                api_key=SecretStr("sk-kimi-secret"),
                client=client,
            )

    rendered = f"{caught.value!s} {caught.value!r}"
    assert str(caught.value) == (
        "injected client is allowed only with the isolated test transport"
    )
    assert "transport-secret" not in rendered


@pytest.mark.parametrize(
    "client_factory",
    [
        _verify_false_client,
        _custom_ca_client,
        _event_hook_client,
        _custom_auth_client,
        _subclassed_mock_client,
    ],
    ids=[
        "verify-false",
        "custom-ca",
        "event-hook",
        "custom-auth",
        "client-subclass",
    ],
)
@pytest.mark.asyncio
async def test_injected_client_configuration_is_rejected(
    client_factory: Callable[[], httpx.AsyncClient],
) -> None:
    async with client_factory() as client:
        with pytest.raises(ValueError) as caught:
            KimiProvider(
                api_key=SecretStr("sk-kimi-secret"),
                client=client,
            )

    assert str(caught.value) == (
        "injected client is allowed only with the isolated test transport"
    )


@pytest.mark.asyncio
async def test_default_direct_client_must_not_be_injected() -> None:
    async with httpx.AsyncClient(
        trust_env=False,
        follow_redirects=False,
    ) as client:
        with pytest.raises(ValueError, match="isolated test transport"):
            KimiProvider(
                api_key=SecretStr("sk-kimi-secret"),
                client=client,
            )


@pytest.mark.asyncio
async def test_mock_transport_with_a_real_mount_is_rejected() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(500)
        ),
        mounts={"https://": httpx.AsyncHTTPTransport()},
        trust_env=False,
    ) as client:
        with pytest.raises(ValueError, match="isolated test transport"):
            KimiProvider(
                api_key=SecretStr("sk-kimi-secret"),
                client=client,
            )


@pytest.mark.asyncio
async def test_owned_client_uses_safe_defaults_and_closes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeAsyncClient:
        close_calls = 0

        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        async def aclose(self) -> None:
            self.close_calls += 1

    monkeypatch.setattr(kimi_module.httpx, "AsyncClient", FakeAsyncClient)
    provider = KimiProvider(api_key=SecretStr("sk-kimi-secret"))

    assert captured == {
        "trust_env": False,
        "follow_redirects": False,
    }
    await provider.aclose()
    await provider.aclose()
    assert provider._client.close_calls == 1


@pytest.mark.asyncio
async def test_injected_mock_client_remains_caller_owned() -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(500)
        )
    )
    try:
        provider = KimiProvider(
            api_key=SecretStr("sk-kimi-secret"),
            client=client,
        )
        await provider.aclose()
        assert client.is_closed is False
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_redirects_remain_disabled_for_redirect_following_client() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(
            307,
            headers={"location": "https://evil.example/steal"},
            content=b"raw redirect with sk-kimi-secret and private prompt",
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    ) as client:
        provider = KimiProvider(
            api_key=SecretStr("sk-kimi-secret"),
            client=client,
            max_retries=0,
        )
        with pytest.raises(ProviderError) as caught:
            _ = [event async for event in provider.stream(_request())]

    assert requested_urls == [
        "https://api.moonshot.ai/v1/chat/completions"
    ]
    assert caught.value.code == "provider_http_307"
    rendered = f"{caught.value!s} {caught.value!r}"
    assert "sk-kimi-secret" not in rendered
    assert "private prompt" not in rendered
    assert "evil.example" not in rendered


@pytest.mark.asyncio
async def test_sse_handles_every_utf8_boundary_nested_usage_cache_and_reasoning() -> None:
    wire = _sse(
        _chunk(reasoning="先分析"),
        _chunk(content="你好"),
        _chunk(content="！", finish_reason="stop", usage=_usage()),
        "[DONE]",
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([bytes([byte]) for byte in wire]))

    async with await _client_for(handler) as client:
        provider = KimiProvider(api_key=SecretStr("sk-kimi-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    assert [(event.kind, event.text) for event in events[:3]] == [
        ("reasoning_delta", "先分析"),
        ("text_delta", "你好"),
        ("text_delta", "！"),
    ]
    usage = next(event.usage for event in events if event.kind == "usage")
    assert usage.cache_hit_input_tokens == 4
    assert usage.cache_miss_input_tokens == 7
    assert usage.completion_tokens == 7
    assert usage.reasoning_tokens == 3
    assert usage.total_tokens == 18
    assert events[-1].kind == "done"
    assert events[-1].finish_reason == "stop"


@pytest.mark.asyncio
async def test_openai_terminal_usage_chunk_and_prompt_details_cache_are_supported() -> None:
    usage = {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "prompt_tokens_details": {"cached_tokens": 5},
        "completion_tokens_details": {"reasoning_tokens": 2},
    }
    terminal_usage = {
        "id": "kimi-chat-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "kimi-k3",
        "choices": [],
        "usage": usage,
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=ChunkStream(
                [_sse(_chunk(content="ok", finish_reason="stop"), terminal_usage, "[DONE]")]
            ),
        )

    async with await _client_for(handler) as client:
        provider = KimiProvider(api_key=SecretStr("sk-kimi-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    parsed = next(event.usage for event in events if event.kind == "usage")
    assert parsed.cache_hit_input_tokens == 5
    assert parsed.cache_miss_input_tokens == 6
    assert parsed.reasoning_tokens == 2


@pytest.mark.asyncio
async def test_official_terminal_choice_with_top_level_usage_is_supported() -> None:
    terminal = _chunk(content="完成", finish_reason="stop")
    terminal["usage"] = _usage()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([_sse(terminal, "[DONE]")]))

    async with await _client_for(handler) as client:
        provider = KimiProvider(api_key=SecretStr("sk-kimi-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    assert [event.kind for event in events] == ["text_delta", "usage", "done"]
    assert events[0].text == "完成"
    assert events[1].usage is not None
    assert events[1].usage.cache_hit_input_tokens == 4


@pytest.mark.asyncio
async def test_tool_call_fragments_are_validated_and_streamed_without_execution() -> None:
    first = _chunk(
        tool_calls=[
            {
                "index": 0,
                "id": "call-1",
                "type": "function",
                "function": {"name": "read_note", "arguments": '{"id":'},
            }
        ]
    )
    second = _chunk(
        tool_calls=[{"index": 0, "function": {"arguments": '"42"}'}}],
        finish_reason="tool_calls",
        usage=_usage(),
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, stream=ChunkStream([_sse(first, second, "[DONE]")])
        )

    async with await _client_for(handler) as client:
        provider = KimiProvider(api_key=SecretStr("sk-kimi-secret"), client=client)
        events = [event async for event in provider.stream(_request())]

    fragments = [event.tool_call for event in events if event.kind == "tool_call_delta"]
    assert [fragment.arguments_delta for fragment in fragments if fragment] == [
        '{"id":',
        '"42"}',
    ]
    assert fragments[0].id == "call-1"  # type: ignore[union-attr]
    assert fragments[0].name == "read_note"  # type: ignore[union-attr]
    assert events[-1].finish_reason == "tool_calls"


@pytest.mark.parametrize(
    "wire",
    [
        _sse(_chunk(content="no done", finish_reason="stop", usage=_usage())),
        _sse(_chunk(content="no usage", finish_reason="stop"), "[DONE]"),
        _sse(_chunk(content="late", finish_reason="stop", usage=_usage()), _chunk(content="leak"), "[DONE]"),
        b"data: \xff\n\n",
    ],
)
@pytest.mark.asyncio
async def test_malformed_or_incomplete_streams_raise_only_safe_protocol_errors(
    wire: bytes,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([wire]))

    async with await _client_for(handler) as client:
        provider = KimiProvider(api_key=SecretStr("sk-kimi-secret"), client=client)
        with pytest.raises(ProviderError) as caught:
            _ = [event async for event in provider.stream(_request())]

    assert caught.value.category == ProviderErrorCategory.PROTOCOL
    rendered = f"{caught.value!s} {caught.value!r}"
    assert "sk-kimi-secret" not in rendered
    assert "api.moonshot.ai" not in rendered
    assert "leak" not in rendered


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
async def test_http_failures_are_retried_only_when_safe_and_fully_sanitized(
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
            headers={"x-secret": "sk-kimi-secret"},
            content=b"raw Kimi body with sk-kimi-secret and private prompt",
        )

    async with await _client_for(handler) as client:
        provider = KimiProvider(
            api_key=SecretStr("sk-kimi-secret"), client=client, max_retries=1
        )
        with pytest.raises(ProviderError) as caught:
            _ = [event async for event in provider.stream(_request())]

    assert attempts == expected_attempts
    assert caught.value.category == category
    assert caught.value.retryable is retryable
    rendered = f"{caught.value!s} {caught.value!r}"
    assert "sk-kimi-secret" not in rendered
    assert "private prompt" not in rendered
    assert "raw Kimi body" not in rendered
    assert "api.moonshot.ai" not in rendered


@pytest.mark.asyncio
async def test_transport_timeout_retries_only_before_first_provider_event() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(200, stream=ChunkStream([], error_after=0))
        return httpx.Response(
            200,
            stream=ChunkStream(
                [_sse(_chunk(content="once", finish_reason="stop", usage=_usage()), "[DONE]")]
            ),
        )

    async with await _client_for(handler) as client:
        provider = KimiProvider(
            api_key=SecretStr("sk-kimi-secret"), client=client, max_retries=1
        )
        events = [event async for event in provider.stream(_request())]

    assert attempts == 2
    assert "".join(event.text or "" for event in events) == "once"


@pytest.mark.asyncio
async def test_transport_timeout_after_visible_delta_is_not_retried_or_leaked() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            200,
            stream=ChunkStream([_sse(_chunk(content="visible"))], error_after=1),
        )

    async with await _client_for(handler) as client:
        provider = KimiProvider(
            api_key=SecretStr("sk-kimi-secret"), client=client, max_retries=3
        )
        received = []
        with pytest.raises(ProviderError) as caught:
            async for event in provider.stream(_request()):
                received.append(event)

    assert attempts == 1
    assert received[0].text == "visible"
    assert caught.value.category == ProviderErrorCategory.TIMEOUT
    rendered = f"{caught.value!s} {caught.value!r}"
    assert "sk-kimi-secret" not in rendered
    assert "private prompt" not in rendered


@pytest.mark.asyncio
async def test_closing_consumer_generator_closes_upstream_response_promptly() -> None:
    stream = ChunkStream([_sse(_chunk(content="first")), _sse(_chunk(content="second"))])

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    async with await _client_for(handler) as client:
        provider = KimiProvider(api_key=SecretStr("sk-kimi-secret"), client=client)
        generator = provider.stream(_request())
        first = await anext(generator)
        assert first.text == "first"
        await generator.aclose()

    assert stream.closed is True

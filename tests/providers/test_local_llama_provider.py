from __future__ import annotations

import asyncio
import json
import ssl
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import httpx
import pytest

import mychat.providers.local_llama as local_llama_module
from mychat.providers.local_llama import LocalLlamaProvider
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
                    "raw timeout private-upstream-alias secret prompt"
                )
            yield chunk
        if self.error_after == len(self.chunks):
            raise httpx.ReadTimeout(
                "raw timeout private-upstream-alias secret prompt"
            )

    async def aclose(self) -> None:
        self.closed = True


def _sse(*payloads: object) -> bytes:
    parts: list[bytes] = []
    for payload in payloads:
        value = (
            payload
            if isinstance(payload, str)
            else json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
        parts.append(f"data: {value}\n\n".encode())
    return b"".join(parts)


def _text_payload(
    text: str, *, finish_reason: str | None = None
) -> dict[str, object]:
    return {
        "id": "chatcmpl-local",
        "model": "private-upstream-alias",
        "choices": [
            {
                "index": 0,
                "delta": {"content": text},
                "finish_reason": finish_reason,
            }
        ],
    }


def _usage_payload() -> dict[str, object]:
    return {
        "id": "chatcmpl-local",
        "model": "private-upstream-alias",
        "choices": [],
        "usage": {
            "prompt_tokens": 7,
            "completion_tokens": 5,
            "total_tokens": 12,
            "completion_tokens_details": {"reasoning_tokens": 2},
        },
    }


def _request(
    *,
    model: str = "local-qwen3-8b",
    tools: tuple[ProviderToolDefinition, ...] = (),
) -> ProviderRequest:
    return ProviderRequest(
        request_id="req-local",
        model=model,
        messages=(
            ProviderMessage(role="system", content="Keep the reply short."),
            ProviderMessage(role="user", content="你好"),
        ),
        max_output_tokens=321,
        temperature=0.2,
        top_p=0.9,
        tools=tools,
    )


def _unused_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _request: (_ for _ in ()).throw(
                AssertionError("network should not be attempted")
            )
        )
    )


class UnknownAsyncTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(
        self, _request: httpx.Request
    ) -> httpx.Response:
        raise AssertionError("unsafe transport must be rejected before use")


def _uds_transport() -> httpx.AsyncBaseTransport:
    return httpx.AsyncHTTPTransport(uds=r"\\.\pipe\local-transport-secret")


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


def test_provider_binds_exactly_one_supported_stable_model() -> None:
    client = _unused_client()
    try:
        provider = LocalLlamaProvider(
            stable_model="local-qwen3-8b",
            upstream_model="private-upstream-alias",
            client=client,
        )

        assert provider.name == "local_llama"
        with pytest.raises(ValueError, match="supported stable local model"):
            LocalLlamaProvider(
                stable_model="local-unknown",
                upstream_model="private-upstream-alias",
                client=client,
            )
    finally:
        asyncio.run(client.aclose())


@pytest.mark.parametrize(
    ("endpoint", "allowed_private_hosts"),
    [
        ("http://user:password@127.0.0.1:8080/v1", ()),
        ("http://127.0.0.1:8080/v1?target=evil", ()),
        ("http://127.0.0.1:8080/v1#fragment", ()),
        ("ftp://127.0.0.1:8080/v1", ()),
        ("http://localhost:8080/v1", ()),
        ("http://127.0.0.1.evil.example:8080/v1", ()),
        ("http://llama-server:8080/v1", ("llama-server",)),
        ("http://169.254.169.254:8080/v1", ("169.254.169.254",)),
        ("http://0.0.0.0:8080/v1", ("0.0.0.0",)),
        ("http://8.8.8.8:8080/v1", ("8.8.8.8",)),
        ("http://127.0.0.1:8080/not-v1", ()),
    ],
)
def test_endpoint_rejects_ssrf_and_ambiguous_targets(
    endpoint: str, allowed_private_hosts: tuple[str, ...]
) -> None:
    client = _unused_client()
    try:
        with pytest.raises(ValueError, match="trusted local llama endpoint"):
            LocalLlamaProvider(
                stable_model="local-qwen3-8b",
                upstream_model="private-upstream-alias",
                endpoint=endpoint,
                allowed_private_hosts=allowed_private_hosts,
                client=client,
            )
    finally:
        asyncio.run(client.aclose())


@pytest.mark.parametrize(
    ("endpoint", "allowed_private_hosts"),
    [
        ("http://127.0.0.1:8080/v1", ()),
        ("https://[::1]:8080/v1/", ()),
        ("http://172.20.0.2:8080/v1", ("172.20.0.2",)),
        ("http://[fd00::2]:8080/v1", ("fd00::2",)),
    ],
)
def test_endpoint_accepts_literal_loopback_or_explicit_private_ip_target(
    endpoint: str, allowed_private_hosts: tuple[str, ...]
) -> None:
    client = _unused_client()
    try:
        LocalLlamaProvider(
            stable_model="local-qwen3-4b",
            upstream_model="private-upstream-alias",
            endpoint=endpoint,
            allowed_private_hosts=allowed_private_hosts,
            client=client,
        )
    finally:
        asyncio.run(client.aclose())


def test_upstream_model_is_nonempty_and_never_exposed_by_repr() -> None:
    client = _unused_client()
    try:
        provider = LocalLlamaProvider(
            stable_model="local-qwen3-8b",
            upstream_model="private-upstream-alias",
            client=client,
        )
        assert "private-upstream-alias" not in repr(provider)

        with pytest.raises(ValueError, match="upstream model must be non-empty"):
            LocalLlamaProvider(
                stable_model="local-qwen3-8b",
                upstream_model=" ",
                client=client,
            )
    finally:
        asyncio.run(client.aclose())


def test_custom_endpoint_is_redacted_in_repr() -> None:
    client = _unused_client()
    try:
        provider = LocalLlamaProvider(
            stable_model="local-qwen3-8b",
            upstream_model="private-upstream-alias",
            endpoint="http://172.20.0.2:8080/v1",
            allowed_private_hosts=("172.20.0.2",),
            client=client,
        )
        representation = repr(provider)
    finally:
        asyncio.run(client.aclose())

    assert "endpoint='<redacted>'" in representation
    assert "172.20.0.2" not in representation
    assert "http://127.0.0.1:8080/v1" not in representation


def test_injected_client_with_ambient_proxy_is_rejected_without_disclosure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:8080")
    client = httpx.AsyncClient()
    try:
        with pytest.raises(ValueError) as caught:
            LocalLlamaProvider(
                stable_model="local-qwen3-8b",
                upstream_model="private-upstream-alias",
                client=client,
            )
    finally:
        asyncio.run(client.aclose())

    assert str(caught.value) == (
        "injected client is allowed only with the isolated test transport"
    )
    assert "proxy.invalid" not in str(caught.value)


def test_transport_level_proxy_is_rejected_without_disclosure() -> None:
    proxy_url = "http://proxy-user:proxy-secret@127.0.0.1:9876"
    transport = httpx.AsyncHTTPTransport(proxy=proxy_url)
    client = httpx.AsyncClient(transport=transport, trust_env=False)
    try:
        with pytest.raises(ValueError) as caught:
            LocalLlamaProvider(
                stable_model="local-qwen3-8b",
                upstream_model="private-upstream-alias",
                client=client,
            )
    finally:
        asyncio.run(client.aclose())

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
def test_non_default_transport_or_backend_is_rejected_without_disclosure(
    transport_factory: Callable[[], httpx.AsyncBaseTransport],
) -> None:
    client = httpx.AsyncClient(
        transport=transport_factory(),
        trust_env=False,
    )
    try:
        with pytest.raises(ValueError) as caught:
            LocalLlamaProvider(
                stable_model="local-qwen3-8b",
                upstream_model="private-upstream-alias",
                client=client,
            )
    finally:
        asyncio.run(client.aclose())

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
def test_injected_client_configuration_is_rejected(
    client_factory: Callable[[], httpx.AsyncClient],
) -> None:
    client = client_factory()
    try:
        with pytest.raises(ValueError) as caught:
            LocalLlamaProvider(
                stable_model="local-qwen3-8b",
                upstream_model="private-upstream-alias",
                client=client,
            )
    finally:
        asyncio.run(client.aclose())

    assert str(caught.value) == (
        "injected client is allowed only with the isolated test transport"
    )


def test_default_direct_client_must_not_be_injected() -> None:
    client = httpx.AsyncClient(
        trust_env=False,
        follow_redirects=False,
    )
    try:
        with pytest.raises(ValueError, match="isolated test transport"):
            LocalLlamaProvider(
                stable_model="local-qwen3-8b",
                upstream_model="private-upstream-alias",
                client=client,
            )
    finally:
        asyncio.run(client.aclose())


def test_mock_transport_with_a_real_mount_is_rejected() -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(500)
        ),
        mounts={"http://": httpx.AsyncHTTPTransport()},
        trust_env=False,
    )
    try:
        with pytest.raises(ValueError, match="isolated test transport"):
            LocalLlamaProvider(
                stable_model="local-qwen3-8b",
                upstream_model="private-upstream-alias",
                client=client,
            )
    finally:
        asyncio.run(client.aclose())


@pytest.mark.asyncio
async def test_internally_created_client_ignores_ambient_proxy_and_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeAsyncClient:
        closed = False

        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        async def aclose(self) -> None:
            self.closed = True

    monkeypatch.setattr(local_llama_module.httpx, "AsyncClient", FakeAsyncClient)

    provider = LocalLlamaProvider(
        stable_model="local-qwen3-8b",
        upstream_model="private-upstream-alias",
    )

    assert captured["trust_env"] is False
    assert captured["follow_redirects"] is False
    await provider.aclose()
    assert provider._client.closed is True


@pytest.mark.asyncio
async def test_payload_maps_private_upstream_model_and_streams_utf8_usage() -> None:
    captured: dict[str, Any] = {}
    wire = _sse(
        _text_payload("你"),
        _text_payload("好", finish_reason="stop"),
        _usage_payload(),
        "[DONE]",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            stream=ChunkStream([bytes([byte]) for byte in wire]),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        provider = LocalLlamaProvider(
            stable_model="local-qwen3-8b",
            upstream_model="private-upstream-alias",
            client=client,
        )
        events = [event async for event in provider.stream(_request())]
    finally:
        await client.aclose()

    request = captured["request"]
    payload = captured["payload"]
    assert request.url == httpx.URL(
        "http://127.0.0.1:8080/v1/chat/completions"
    )
    assert "authorization" not in request.headers
    assert payload["model"] == "private-upstream-alias"
    assert payload["messages"] == [
        {"role": "system", "content": "Keep the reply short."},
        {"role": "user", "content": "你好"},
    ]
    assert payload["max_tokens"] == 321
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}
    assert payload["temperature"] == 0.2
    assert payload["top_p"] == 0.9
    assert "".join(event.text or "" for event in events) == "你好"
    assert all(
        event.resolved_model == "local-qwen3-8b" for event in events
    )
    usage = next(event.usage for event in events if event.kind == "usage")
    assert usage is not None
    assert usage.cache_hit_input_tokens == 0
    assert usage.cache_miss_input_tokens == 7
    assert usage.completion_tokens == 5
    assert usage.reasoning_tokens == 2
    assert usage.total_tokens == 12
    assert events[-1].kind == "done"
    assert events[-1].finish_reason == "stop"


@pytest.mark.asyncio
async def test_tool_definitions_and_fragments_remain_provider_neutral() -> None:
    captured_payload: dict[str, Any] = {}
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
                            "function": {
                                "name": "read_note",
                                "arguments": '{"id":',
                            },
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
                        {
                            "index": 0,
                            "function": {"arguments": '"42"}'},
                        }
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))
        return httpx.Response(
            200,
            stream=ChunkStream(
                [_sse(first, second, _usage_payload(), "[DONE]")]
            ),
        )

    tool = ProviderToolDefinition(
        name="read_note",
        description="Read a note",
        parameters={
            "type": "object",
            "properties": {"id": {"type": "string"}},
        },
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        provider = LocalLlamaProvider(
            stable_model="local-qwen3-8b",
            upstream_model="private-upstream-alias",
            client=client,
        )
        events = [
            event
            async for event in provider.stream(_request(tools=(tool,)))
        ]
    finally:
        await client.aclose()

    assert captured_payload["tools"] == [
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
    fragments = [
        event.tool_call for event in events if event.kind == "tool_call_delta"
    ]
    assert [fragment.arguments_delta for fragment in fragments if fragment] == [
        '{"id":',
        '"42"}',
    ]
    assert fragments[0] is not None
    assert fragments[0].id == "call-1"
    assert fragments[0].name == "read_note"
    assert fragments[1] is not None
    assert fragments[1].id is None
    assert events[-1].finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_request_model_must_match_the_bound_stable_model() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("wrong model must fail before network access")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        provider = LocalLlamaProvider(
            stable_model="local-qwen3-8b",
            upstream_model="private-upstream-alias",
            client=client,
        )
        with pytest.raises(ProviderError) as caught:
            _ = [
                event
                async for event in provider.stream(
                    _request(model="local-qwen3-4b")
                )
            ]
    finally:
        await client.aclose()

    assert caught.value.category == ProviderErrorCategory.INVALID_REQUEST
    assert caught.value.code == "unsupported_provider_model"
    assert caught.value.retryable is False
    assert "local-qwen3-4b" not in str(caught.value)
    assert "private-upstream-alias" not in repr(caught.value)


@pytest.mark.asyncio
async def test_injected_client_cannot_follow_an_upstream_redirect() -> None:
    requested_urls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(request.url)
        if len(requested_urls) == 1:
            return httpx.Response(
                307,
                headers={
                    "location": "https://evil.example/steal-private-prompt"
                },
            )
        raise AssertionError("redirect target must never be requested")

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    )
    try:
        provider = LocalLlamaProvider(
            stable_model="local-qwen3-8b",
            upstream_model="private-upstream-alias",
            client=client,
        )
        with pytest.raises(ProviderError) as caught:
            _ = [event async for event in provider.stream(_request())]
    finally:
        await client.aclose()

    assert requested_urls == [
        httpx.URL("http://127.0.0.1:8080/v1/chat/completions")
    ]
    assert caught.value.category == ProviderErrorCategory.INVALID_REQUEST
    assert caught.value.code == "provider_http_307"

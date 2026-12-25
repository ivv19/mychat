"""Local llama.cpp provider."""

from __future__ import annotations

import ipaddress
import json
from collections.abc import AsyncIterator, Collection
from typing import Any

import httpx
from pydantic import SecretStr

from .deepseek import (
    DeepSeekProvider,
    _iter_sse_data,
    _parse_usage,
    _protocol_error,
    _safe_http_error,
    _safe_transport_error,
    _thaw_json,
)
from .types import (
    ProviderError,
    ProviderErrorCategory,
    ProviderEvent,
    ProviderRequest,
    _ToolAssembly,
)


_DEFAULT_ENDPOINT = "http://127.0.0.1:8080/v1"
_RFC1918_NETWORKS = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)
_ULA_NETWORK = ipaddress.IPv6Network("fc00::/7")
_UNSAFE_INJECTED_CLIENT_ERROR = (
    "injected client is allowed only with the isolated test transport"
)


def _is_rfc1918_or_ula(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    if isinstance(address, ipaddress.IPv4Address):
        return any(address in network for network in _RFC1918_NETWORKS)
    return address in _ULA_NETWORK


def _trusted_endpoint(
    endpoint: str, allowed_private_hosts: Collection[str]
) -> str:
    if not isinstance(endpoint, str):
        raise ValueError("endpoint must be a trusted local llama endpoint")
    if isinstance(allowed_private_hosts, (str, bytes)):
        raise ValueError("endpoint must be a trusted local llama endpoint")
    normalized_allowlist: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = (
        set()
    )
    for entry in allowed_private_hosts:
        if (
            not isinstance(entry, str)
            or not entry
            or entry != entry.strip()
        ):
            raise ValueError("endpoint must be a trusted local llama endpoint")
        try:
            address = ipaddress.ip_address(entry)
        except ValueError:
            raise ValueError(
                "endpoint must be a trusted local llama endpoint"
            ) from None
        if not _is_rfc1918_or_ula(address):
            raise ValueError("endpoint must be a trusted local llama endpoint")
        normalized_allowlist.add(address)

    try:
        parsed = httpx.URL(endpoint)
    except (TypeError, ValueError):
        raise ValueError("endpoint must be a trusted local llama endpoint") from None
    host = parsed.host
    if (
        parsed.scheme not in {"http", "https"}
        or not host
        or bool(parsed.username)
        or bool(parsed.password)
        or bool(parsed.query)
        or bool(parsed.fragment)
        or parsed.path not in {"/v1", "/v1/"}
    ):
        raise ValueError("endpoint must be a trusted local llama endpoint")

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError("endpoint must be a trusted local llama endpoint") from None
    trusted = address.is_loopback or (
        _is_rfc1918_or_ula(address) and address in normalized_allowlist
    )
    if not trusted:
        raise ValueError("endpoint must be a trusted local llama endpoint")
    return str(parsed.copy_with(path="/v1/chat/completions"))


class LocalLlamaProvider:
    name = "local_llama"
    _SUPPORTED_MODELS = frozenset({"local-qwen3-8b", "local-qwen3-4b"})

    def __init__(
        self,
        *,
        stable_model: str,
        upstream_model: str,
        endpoint: str = _DEFAULT_ENDPOINT,
        allowed_private_hosts: Collection[str] = (),
        client: httpx.AsyncClient | None = None,
        max_retries: int = 1,
        timeout_seconds: float = 60.0,
    ) -> None:
        if stable_model not in self._SUPPORTED_MODELS:
            raise ValueError("stable_model must be a supported stable local model")
        if not isinstance(upstream_model, str) or not upstream_model.strip():
            raise ValueError("upstream model must be non-empty text")
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or not 0 <= max_retries <= 3
        ):
            raise ValueError("max_retries must be between 0 and 3")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
            or timeout_seconds > 300
        ):
            raise ValueError("timeout_seconds must be between 0 and 300")
        if client is not None:
            self._validate_injected_client(client)
        self._stable_model = stable_model
        self._upstream_model = SecretStr(upstream_model)
        self._endpoint = _trusted_endpoint(endpoint, allowed_private_hosts)
        self._endpoint_is_default = endpoint == _DEFAULT_ENDPOINT
        self._max_retries = max_retries
        self._timeout = httpx.Timeout(timeout_seconds)
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            trust_env=False,
            follow_redirects=False,
        )

    def __repr__(self) -> str:
        endpoint = (
            _DEFAULT_ENDPOINT if self._endpoint_is_default else "<redacted>"
        )
        return (
            "LocalLlamaProvider("
            f"stable_model={self._stable_model!r}, endpoint={endpoint!r}"
            ")"
        )

    @staticmethod
    def _validate_injected_client(client: httpx.AsyncClient) -> None:
        mounts = getattr(client, "_mounts", None)
        transport = getattr(client, "_transport", None)
        if (
            type(client) is not httpx.AsyncClient
            or type(mounts) is not dict
            or bool(mounts)
            or type(transport) is not httpx.MockTransport
        ):
            raise ValueError(_UNSAFE_INJECTED_CLIENT_ERROR)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        attempts = 0
        while True:
            emitted_event = False
            upstream = self._stream_once(request)
            try:
                async for event in upstream:
                    emitted_event = True
                    yield event
                return
            except ProviderError as error:
                if (
                    error.retryable
                    and not emitted_event
                    and attempts < self._max_retries
                ):
                    attempts += 1
                    continue
                raise
            except httpx.RequestError as error:
                safe_error = _safe_transport_error(error)
                if not emitted_event and attempts < self._max_retries:
                    attempts += 1
                    continue
                raise safe_error from None
            finally:
                await upstream.aclose()

    async def _stream_once(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        if request.model != self._stable_model:
            raise ProviderError(
                ProviderErrorCategory.INVALID_REQUEST,
                code="unsupported_provider_model",
                retryable=False,
            )
        payload = self._request_payload(request)
        headers = {
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
        }
        async with self._client.stream(
            "POST",
            self._endpoint,
            headers=headers,
            json=payload,
            timeout=self._timeout,
            follow_redirects=False,
        ) as response:
            if response.status_code < 200 or response.status_code >= 300:
                raise _safe_http_error(response.status_code)
            finish_reason: str | None = None
            got_usage = False
            tool_assemblies: dict[int, _ToolAssembly] = {}
            try:
                async for data in _iter_sse_data(response.aiter_bytes()):
                    if data.strip() == "[DONE]":
                        if not got_usage:
                            raise _protocol_error()
                        yield ProviderEvent(
                            kind="done",
                            finish_reason=finish_reason or "stop",
                            resolved_model=self._stable_model,
                        )
                        return
                    try:
                        chunk = json.loads(data)
                    except (json.JSONDecodeError, TypeError):
                        raise _protocol_error() from None
                    if not isinstance(chunk, dict) or got_usage:
                        raise _protocol_error()
                    choices = chunk.get("choices")
                    if not isinstance(choices, list) or len(choices) > 1:
                        raise _protocol_error()
                    usage_payload = chunk.get("usage")
                    chunk_finished = False
                    for choice in choices:
                        events, current_finish = DeepSeekProvider._parse_choice(
                            choice,
                            canonical_model=self._stable_model,
                            tool_assemblies=tool_assemblies,
                        )
                        if current_finish is not None:
                            finish_reason = current_finish
                            chunk_finished = True
                        for event in events:
                            yield event
                    if usage_payload is not None and choices and not chunk_finished:
                        raise _protocol_error()
                    if usage_payload is not None:
                        got_usage = True
                        yield ProviderEvent(
                            kind="usage",
                            usage=_parse_usage(usage_payload),
                            resolved_model=self._stable_model,
                        )
            except ProviderError:
                raise
            except (TypeError, ValueError):
                raise _protocol_error() from None
            raise _protocol_error()

    def _request_payload(self, request: ProviderRequest) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        for message in request.messages:
            entry: dict[str, Any] = {"role": message.role}
            if message.content is not None:
                entry["content"] = message.content
            if message.name is not None:
                entry["name"] = message.name
            if message.tool_call_id is not None:
                entry["tool_call_id"] = message.tool_call_id
            if message.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments,
                        },
                    }
                    for call in message.tool_calls
                ]
            messages.append(entry)
        payload: dict[str, Any] = {
            "model": self._upstream_model.get_secret_value(),
            "messages": messages,
            "max_tokens": request.max_output_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": request.thinking},
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": _thaw_json(tool.parameters),
                    },
                }
                for tool in request.tools
            ]
        return payload

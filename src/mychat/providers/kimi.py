"""Kimi K3 streaming adapter with a sanitized provider-neutral boundary."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx
from pydantic import SecretStr

from .deepseek import (
    DeepSeekProvider,
    _iter_sse_data,
    _protocol_error,
    _safe_http_error,
    _safe_transport_error,
    _strict_token,
    _thaw_json,
)
from .types import (
    ProviderError,
    ProviderErrorCategory,
    ProviderEvent,
    ProviderRequest,
    ProviderUsage,
    _ToolAssembly,
)


_OFFICIAL_API_BASE = "https://api.moonshot.ai/v1"
_MODEL = "kimi-k3"
_UNSAFE_INJECTED_CLIENT_ERROR = (
    "injected client is allowed only with the isolated test transport"
)
KimiReasoningEffort = Literal["low", "high", "max"]


def _parse_usage(payload: object) -> ProviderUsage:
    if not isinstance(payload, dict):
        raise _protocol_error()

    prompt_tokens = _strict_token(payload, "prompt_tokens")
    completion_tokens = _strict_token(payload, "completion_tokens")
    total_tokens = _strict_token(payload, "total_tokens")

    cached_tokens_value = payload.get("cached_tokens")
    prompt_details = payload.get("prompt_tokens_details")
    if prompt_details is not None and not isinstance(prompt_details, dict):
        raise _protocol_error()
    detailed_cached_value = (
        prompt_details.get("cached_tokens")
        if isinstance(prompt_details, dict)
        else None
    )
    if (
        cached_tokens_value is not None
        and detailed_cached_value is not None
        and cached_tokens_value != detailed_cached_value
    ):
        raise _protocol_error()
    if cached_tokens_value is not None:
        cache_hit_tokens = _strict_token(payload, "cached_tokens")
    elif detailed_cached_value is not None:
        cache_hit_tokens = _strict_token(prompt_details, "cached_tokens")
    else:
        cache_hit_tokens = 0
    cache_miss_tokens = prompt_tokens - cache_hit_tokens
    if cache_miss_tokens < 0:
        raise _protocol_error()

    completion_details = payload.get("completion_tokens_details")
    if completion_details is None:
        reasoning_tokens = 0
    elif isinstance(completion_details, dict):
        reasoning_tokens = _strict_token(
            completion_details, "reasoning_tokens", default=0
        )
    else:
        raise _protocol_error()

    try:
        return ProviderUsage(
            cache_hit_input_tokens=cache_hit_tokens,
            cache_miss_input_tokens=cache_miss_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
        )
    except ValueError:
        raise _protocol_error() from None


class KimiProvider:
    """OpenAI-compatible Kimi K3 provider restricted to Moonshot's API."""

    name = "kimi"

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        client: httpx.AsyncClient | None = None,
        base_url: str = _OFFICIAL_API_BASE,
        default_reasoning_effort: KimiReasoningEffort = "max",
        max_retries: int = 1,
        timeout_seconds: float = 300.0,
    ) -> None:
        if base_url not in {_OFFICIAL_API_BASE, f"{_OFFICIAL_API_BASE}/"}:
            raise ValueError("base_url must be the official Kimi HTTPS API base")
        if api_key is not None and not isinstance(api_key, SecretStr):
            raise ValueError("api_key must be a SecretStr")
        if client is not None:
            self._validate_injected_client(client)
        if default_reasoning_effort not in {"low", "high", "max"}:
            raise ValueError("default_reasoning_effort must be low, high, or max")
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
            or timeout_seconds > 7_200
        ):
            raise ValueError("timeout_seconds must be between 0 and 7200")

        self._api_key = api_key
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.AsyncClient(
                trust_env=False,
                follow_redirects=False,
            )
        )
        self._client_closed = False
        self._endpoint = f"{_OFFICIAL_API_BASE}/chat/completions"
        self._default_reasoning_effort = default_reasoning_effort
        self._max_retries = max_retries
        self._timeout = httpx.Timeout(timeout_seconds)

    def __repr__(self) -> str:
        return (
            "KimiProvider("
            f"default_reasoning_effort={self._default_reasoning_effort!r}, "
            f"max_retries={self._max_retries!r}"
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
        if not self._owns_client or self._client_closed:
            return
        await self._client.aclose()
        self._client_closed = True

    async def stream(self, request: ProviderRequest) -> AsyncIterator[ProviderEvent]:
        if self._api_key is None or not self._api_key.get_secret_value():
            raise ProviderError(
                ProviderErrorCategory.AUTHENTICATION,
                code="provider_key_missing",
                retryable=False,
            )
        if request.model != _MODEL:
            raise ProviderError(
                ProviderErrorCategory.INVALID_REQUEST,
                code="unsupported_provider_model",
                retryable=False,
            )
        if not request.thinking:
            raise ProviderError(
                ProviderErrorCategory.INVALID_REQUEST,
                code="provider_thinking_required",
                retryable=False,
            )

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
        payload = self._request_payload(request)
        secret = self._api_key
        if secret is None:
            raise AssertionError("stream validates provider key before request")
        headers = {
            "Authorization": f"Bearer {secret.get_secret_value()}",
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
                            resolved_model=_MODEL,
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
                    top_level_usage = chunk.get("usage")

                    nested_usage: object | None = None
                    chunk_finished = False
                    for choice in choices:
                        events, current_finish = DeepSeekProvider._parse_choice(
                            choice,
                            canonical_model=_MODEL,
                            tool_assemblies=tool_assemblies,
                        )
                        if current_finish is not None:
                            finish_reason = current_finish
                            chunk_finished = True
                        if isinstance(choice, dict):
                            nested_usage = choice.get("usage")
                        if nested_usage is not None and current_finish is None:
                            raise _protocol_error()
                        for event in events:
                            yield event

                    if (
                        top_level_usage is not None
                        and choices
                        and not chunk_finished
                    ):
                        raise _protocol_error()
                    if top_level_usage is not None and nested_usage is not None:
                        raise _protocol_error()
                    usage_payload = (
                        nested_usage
                        if nested_usage is not None
                        else top_level_usage
                    )
                    if usage_payload is not None:
                        got_usage = True
                        yield ProviderEvent(
                            kind="usage",
                            usage=_parse_usage(usage_payload),
                            resolved_model=_MODEL,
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
            "model": _MODEL,
            "messages": messages,
            "max_completion_tokens": request.max_output_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": (
                request.reasoning_effort or self._default_reasoning_effort
            ),
        }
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

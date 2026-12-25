"""DeepSeek streaming adapter with a sanitized provider-neutral boundary."""

from __future__ import annotations

import codecs
import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx
from pydantic import SecretStr

from .router import normalize_model
from .types import (
    ProviderError,
    ProviderErrorCategory,
    ProviderEvent,
    ProviderRequest,
    ProviderToolCallFragment,
    ProviderUsage,
    _ToolAssembly,
)


_OFFICIAL_ORIGIN = "https://api.deepseek.com"
_MAX_TOOL_ARGUMENT_CHARACTERS = 1_000_000


def _protocol_error() -> ProviderError:
    return ProviderError(
        ProviderErrorCategory.PROTOCOL,
        code="provider_stream_protocol_error",
        retryable=False,
    )


def _safe_http_error(status_code: int) -> ProviderError:
    if status_code in {401, 403}:
        category = ProviderErrorCategory.AUTHENTICATION
        retryable = False
    elif status_code == 402:
        category = ProviderErrorCategory.PAYMENT_REQUIRED
        retryable = True
    elif status_code == 429:
        category = ProviderErrorCategory.RATE_LIMIT
        retryable = True
    elif status_code in {408, 504}:
        category = ProviderErrorCategory.TIMEOUT
        retryable = True
    elif status_code >= 500:
        category = ProviderErrorCategory.UNAVAILABLE
        retryable = True
    else:
        category = ProviderErrorCategory.INVALID_REQUEST
        retryable = False
    return ProviderError(
        category,
        code=f"provider_http_{status_code}",
        retryable=retryable,
        status_code=status_code,
    )


def _safe_transport_error(error: httpx.RequestError) -> ProviderError:
    if isinstance(error, httpx.TimeoutException):
        return ProviderError(
            ProviderErrorCategory.TIMEOUT,
            code="provider_timeout",
            retryable=True,
        )
    return ProviderError(
        ProviderErrorCategory.UNAVAILABLE,
        code="provider_transport_unavailable",
        retryable=True,
    )


def _extract_line(buffer: str, *, final: bool) -> tuple[str, str] | None:
    positions = [position for position in (buffer.find("\n"), buffer.find("\r")) if position >= 0]
    if not positions:
        if final and buffer:
            return buffer, ""
        return None
    position = min(positions)
    delimiter_length = 1
    if buffer[position] == "\r":
        if position + 1 == len(buffer) and not final:
            return None
        if position + 1 < len(buffer) and buffer[position + 1] == "\n":
            delimiter_length = 2
    return buffer[:position], buffer[position + delimiter_length :]


async def _iter_sse_data(chunks: AsyncIterator[bytes]) -> AsyncIterator[str]:
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    buffer = ""
    data_lines: list[str] = []

    def consume_line(line: str) -> str | None:
        if line == "":
            if not data_lines:
                return None
            value = "\n".join(data_lines)
            data_lines.clear()
            return value
        if line.startswith(":"):
            return None
        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field == "data":
            data_lines.append(value)
        return None

    try:
        async for chunk in chunks:
            if not isinstance(chunk, bytes):
                raise _protocol_error()
            buffer += decoder.decode(chunk, final=False)
            while (extracted := _extract_line(buffer, final=False)) is not None:
                line, buffer = extracted
                if (event_data := consume_line(line)) is not None:
                    yield event_data
        buffer += decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        raise _protocol_error() from None

    while (extracted := _extract_line(buffer, final=True)) is not None:
        line, buffer = extracted
        if (event_data := consume_line(line)) is not None:
            yield event_data
    if data_lines:
        yield "\n".join(data_lines)


def _strict_token(payload: dict[str, Any], field: str, *, default: int | None = None) -> int:
    value = payload.get(field, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _protocol_error()
    return value


def _parse_usage(payload: object) -> ProviderUsage:
    if not isinstance(payload, dict):
        raise _protocol_error()
    prompt_tokens = _strict_token(payload, "prompt_tokens")
    hit = _strict_token(payload, "prompt_cache_hit_tokens", default=0)
    miss_value = payload.get("prompt_cache_miss_tokens")
    if miss_value is None:
        miss = prompt_tokens - hit
        if miss < 0:
            raise _protocol_error()
    else:
        miss = _strict_token(payload, "prompt_cache_miss_tokens")
    if hit + miss != prompt_tokens:
        raise _protocol_error()
    completion = _strict_token(payload, "completion_tokens")
    total = _strict_token(payload, "total_tokens")
    details = payload.get("completion_tokens_details")
    if details is None:
        reasoning = 0
    elif isinstance(details, dict):
        reasoning = _strict_token(details, "reasoning_tokens", default=0)
    else:
        raise _protocol_error()
    try:
        return ProviderUsage(
            cache_hit_input_tokens=hit,
            cache_miss_input_tokens=miss,
            completion_tokens=completion,
            reasoning_tokens=reasoning,
            total_tokens=total,
        )
    except ValueError:
        raise _protocol_error() from None


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


class DeepSeekProvider:
    name = "deepseek"

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        client: httpx.AsyncClient,
        base_url: str = _OFFICIAL_ORIGIN,
        max_retries: int = 1,
        timeout_seconds: float = 60.0,
    ) -> None:
        if base_url.rstrip("/") != _OFFICIAL_ORIGIN:
            raise ValueError("base_url must be the official DeepSeek HTTPS origin")
        parsed = httpx.URL(base_url)
        if (
            parsed.scheme != "https"
            or parsed.host != "api.deepseek.com"
            or bool(parsed.username)
            or bool(parsed.password)
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise ValueError("base_url must be the official DeepSeek HTTPS origin")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or not 0 <= max_retries <= 3:
            raise ValueError("max_retries must be between 0 and 3")
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0 or timeout_seconds > 300:
            raise ValueError("timeout_seconds must be between 0 and 300")
        self._api_key = api_key
        self._client = client
        self._endpoint = f"{_OFFICIAL_ORIGIN}/chat/completions"
        self._max_retries = max_retries
        self._timeout = httpx.Timeout(timeout_seconds)

    def __repr__(self) -> str:
        return (
            "DeepSeekProvider("
            f"base_url={_OFFICIAL_ORIGIN!r}, max_retries={self._max_retries!r}"
            ")"
        )

    async def stream(self, request: ProviderRequest) -> AsyncIterator[ProviderEvent]:
        if self._api_key is None or not self._api_key.get_secret_value():
            raise ProviderError(
                ProviderErrorCategory.AUTHENTICATION,
                code="provider_key_missing",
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
        try:
            canonical_model = normalize_model(request.model).model
        except ValueError:
            raise ProviderError(
                ProviderErrorCategory.INVALID_REQUEST,
                code="unsupported_provider_model",
                retryable=False,
            ) from None
        payload = self._request_payload(request, canonical_model)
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
                            resolved_model=canonical_model,
                        )
                        return
                    try:
                        chunk = json.loads(data)
                    except (json.JSONDecodeError, TypeError):
                        raise _protocol_error() from None
                    if not isinstance(chunk, dict):
                        raise _protocol_error()
                    if got_usage:
                        raise _protocol_error()
                    choices = chunk.get("choices")
                    if not isinstance(choices, list) or len(choices) > 1:
                        raise _protocol_error()
                    usage_payload = chunk.get("usage")
                    # The real DeepSeek wire sends the terminal usage together
                    # with the final choice (empty delta + finish_reason) in one
                    # chunk; chunks after a usage chunk are still rejected by
                    # the got_usage guard above.
                    for choice in choices:
                        events, current_finish = self._parse_choice(
                            choice,
                            canonical_model=canonical_model,
                            tool_assemblies=tool_assemblies,
                        )
                        if current_finish is not None:
                            finish_reason = current_finish
                        for event in events:
                            yield event
                    if usage_payload is not None:
                        if got_usage:
                            raise _protocol_error()
                        got_usage = True
                        yield ProviderEvent(
                            kind="usage",
                            usage=_parse_usage(usage_payload),
                            resolved_model=canonical_model,
                        )
            except ProviderError:
                raise
            except (TypeError, ValueError):
                raise _protocol_error() from None
            raise _protocol_error()

    @staticmethod
    def _request_payload(request: ProviderRequest, canonical_model: str) -> dict[str, Any]:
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
            "model": canonical_model,
            "messages": messages,
            "max_tokens": request.max_output_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "thinking": {"type": "enabled" if request.thinking else "disabled"},
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort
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

    @staticmethod
    def _parse_choice(
        choice: object,
        *,
        canonical_model: str,
        tool_assemblies: dict[int, _ToolAssembly],
    ) -> tuple[list[ProviderEvent], str | None]:
        if not isinstance(choice, dict) or choice.get("index") != 0:
            raise _protocol_error()
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            raise _protocol_error()
        events: list[ProviderEvent] = []
        content = delta.get("content")
        if content is not None:
            if not isinstance(content, str):
                raise _protocol_error()
            if content:
                events.append(
                    ProviderEvent(
                        kind="text_delta", text=content, resolved_model=canonical_model
                    )
                )
        reasoning = delta.get("reasoning_content")
        if reasoning is not None:
            if not isinstance(reasoning, str):
                raise _protocol_error()
            if reasoning:
                events.append(
                    ProviderEvent(
                        kind="reasoning_delta",
                        text=reasoning,
                        resolved_model=canonical_model,
                    )
                )
        tool_calls = delta.get("tool_calls")
        if tool_calls is not None:
            if not isinstance(tool_calls, list):
                raise _protocol_error()
            for raw_fragment in tool_calls:
                fragment = DeepSeekProvider._parse_tool_fragment(
                    raw_fragment, tool_assemblies
                )
                events.append(
                    ProviderEvent(
                        kind="tool_call_delta",
                        tool_call=fragment,
                        resolved_model=canonical_model,
                    )
                )
        finish_reason = choice.get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            raise _protocol_error()
        if finish_reason == "tool_calls" and not tool_assemblies:
            raise _protocol_error()
        return events, finish_reason

    @staticmethod
    def _parse_tool_fragment(
        fragment: object, tool_assemblies: dict[int, _ToolAssembly]
    ) -> ProviderToolCallFragment:
        if not isinstance(fragment, dict):
            raise _protocol_error()
        index = fragment.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise _protocol_error()
        call_id = fragment.get("id")
        if call_id is not None and (not isinstance(call_id, str) or not call_id):
            raise _protocol_error()
        function = fragment.get("function")
        if function is not None and not isinstance(function, dict):
            raise _protocol_error()
        function = function or {}
        name = function.get("name")
        if name is not None and (not isinstance(name, str) or not name):
            raise _protocol_error()
        arguments = function.get("arguments", "")
        if not isinstance(arguments, str):
            raise _protocol_error()

        assembly = tool_assemblies.get(index)
        if assembly is None:
            if index != len(tool_assemblies) or call_id is None or name is None:
                raise _protocol_error()
            assembly = _ToolAssembly(id=call_id, name=name)
            tool_assemblies[index] = assembly
        else:
            if call_id is not None and call_id != assembly.id:
                raise _protocol_error()
            if name is not None and name != assembly.name:
                raise _protocol_error()
        if sum(len(part) for part in assembly.arguments) + len(arguments) > _MAX_TOOL_ARGUMENT_CHARACTERS:
            raise _protocol_error()
        assembly.arguments.append(arguments)
        return ProviderToolCallFragment(
            index=index,
            id=call_id,
            name=name,
            arguments_delta=arguments,
        )

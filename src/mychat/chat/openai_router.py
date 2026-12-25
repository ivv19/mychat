"""Small OpenAI-compatible edge adapter for optional clients such as Big-AGI."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from mychat.chat.router import (
    _close_upstream,
    _route_payload,
    _settle_cancelled,
    _settle_failed,
    _settle_success,
    stream_provider_events,
)
from mychat.chat.schemas import OpenAIChatCompletionInput
from mychat.chat.service import (
    BudgetLimitExceeded,
    ChatTurnService,
    PreparedTurn,
)
from mychat.providers.types import (
    ProviderError,
    ProviderErrorCategory,
    ProviderMessage,
    ProviderToolCall,
    ProviderToolCallFragment,
    ProviderUsage,
)

router = APIRouter(prefix="/v1", tags=["openai-compatible"])


@dataclass(slots=True)
class _ToolBuffer:
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)


def _append_tool(
    buffers: dict[int, _ToolBuffer], fragment: ProviderToolCallFragment
) -> None:
    buffer = buffers.setdefault(fragment.index, _ToolBuffer())
    if fragment.id is not None:
        buffer.id = fragment.id
    if fragment.name is not None:
        buffer.name = fragment.name
    buffer.arguments.append(fragment.arguments_delta)


def _tool_calls(buffers: dict[int, _ToolBuffer]) -> list[dict[str, object]]:
    return [
        {
            "id": buffer.id,
            "type": "function",
            "function": {
                "name": buffer.name,
                "arguments": "".join(buffer.arguments),
            },
        }
        for _, buffer in sorted(buffers.items())
    ]


def _assembled_tool_calls(
    buffers: dict[int, _ToolBuffer],
) -> tuple[ProviderToolCall, ...]:
    """Complete provider fragments into durable local-history tool calls."""
    calls: list[ProviderToolCall] = []
    for _, buffer in sorted(buffers.items()):
        if not buffer.id or not buffer.name:
            raise _protocol_error("incomplete_tool_call")
        calls.append(
            ProviderToolCall(
                id=buffer.id,
                name=buffer.name,
                arguments="".join(buffer.arguments),
            )
        )
    return tuple(calls)


def _openai_usage(usage: ProviderUsage) -> dict[str, object]:
    return {
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "prompt_tokens_details": {
            "cached_tokens": usage.cache_hit_input_tokens,
        },
        "completion_tokens_details": {
            "reasoning_tokens": usage.reasoning_tokens,
        },
    }


def _data(payload: dict[str, object]) -> bytes:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"data: {encoded}\n\n".encode("utf-8")


def _chunk(
    *,
    completion_id: str,
    created: int,
    model: str,
    choices: list[dict[str, object]],
    usage: dict[str, object] | None = None,
    route: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": choices,
    }
    if usage is not None:
        payload["usage"] = usage
    if route is not None:
        payload["mychat_route"] = route
    return payload


async def _prepare_turn(
    app: Any,
    data: OpenAIChatCompletionInput,
    *,
    completion_id: str,
) -> PreparedTurn:
    provider_messages = tuple(
        ProviderMessage(
            role=item.role,
            content=item.content,
            name=item.name,
            tool_call_id=item.tool_call_id,
            tool_calls=tuple(
                ProviderToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=call.function.arguments,
                )
                for call in item.tool_calls
            ),
        )
        for item in data.messages
    )
    async with app.state.database.session() as session:
        try:
            seed = await ChatTurnService(
                session, user_timezone=app.state.settings.user_timezone
            ).persist_provider_messages(
                messages=provider_messages,
                timezone=app.state.settings.user_timezone,
            )
            await session.commit()
        except Exception:
            await session.rollback()
            raise
    async with app.state.database.session() as session:
        try:
            turn = await ChatTurnService(
                session,
                user_timezone=app.state.settings.user_timezone,
                provider_registry=app.state.provider_registry,
                model_router=app.state.model_router,
            ).prepare(
                seed,
                request_id=completion_id,
                complexity=None,
                model=data.model,
                cloud_allowed=data.cloud_allowed,
                thinking=data.thinking,
                reasoning_effort=data.reasoning_effort,
                max_output_tokens=data.max_tokens,
                temperature=data.temperature,
                top_p=data.top_p,
                tools=data.provider_tools(),
            )
            await session.commit()
            return turn
        except BudgetLimitExceeded:
            await session.commit()
            raise
        except Exception:
            await session.rollback()
            raise


def _protocol_error(code: str) -> ProviderError:
    return ProviderError(
        ProviderErrorCategory.PROTOCOL,
        code=code,
        retryable=False,
    )


def _terminal_order(usage: ProviderUsage | None, kind: str) -> None:
    if usage is not None and kind != "done":
        raise _protocol_error(
            "duplicate_terminal_usage"
            if kind == "usage"
            else "invalid_terminal_event_order"
        )


async def _collect_completion(
    app: Any,
    turn: PreparedTurn,
    *,
    completion_id: str,
    created: int,
) -> dict[str, object]:
    upstream = stream_provider_events(app, turn)
    text_parts: list[str] = []
    tools: dict[int, _ToolBuffer] = {}
    usage: ProviderUsage | None = None
    try:
        async for event in upstream:
            _terminal_order(usage, event.kind)
            if event.kind == "text_delta":
                text_parts.append(event.text or "")
            elif event.kind == "tool_call_delta":
                assert event.tool_call is not None
                _append_tool(tools, event.tool_call)
            elif event.kind == "usage":
                usage = event.usage
            elif event.kind == "done":
                if usage is None:
                    raise _protocol_error("missing_terminal_usage")
                content = "".join(text_parts)
                await _settle_success(
                    app,
                    turn,
                    assistant_text=content,
                    usage=usage,
                    tool_calls=_assembled_tool_calls(tools),
                )
                message: dict[str, object] = {
                    "role": "assistant",
                    "content": content if not tools else (content or None),
                }
                if tools:
                    message["tool_calls"] = _tool_calls(tools)
                return {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": turn.route.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": event.finish_reason or "stop",
                        }
                    ],
                    "usage": _openai_usage(usage),
                    "mychat_route": _route_payload(turn),
                }
        raise _protocol_error("incomplete_provider_stream")
    except asyncio.CancelledError:
        await _settle_cancelled(app, turn, usage=usage)
        raise
    except ProviderError as exc:
        if exc.category == ProviderErrorCategory.CANCELLED:
            await _settle_cancelled(app, turn, usage=usage)
        else:
            await _settle_failed(app, turn, usage=usage)
        raise
    except Exception:
        await _settle_failed(app, turn, usage=usage)
        raise
    finally:
        await _close_upstream(upstream)


async def _stream_completion(
    app: Any,
    turn: PreparedTurn,
    *,
    completion_id: str,
    created: int,
    include_usage: bool,
) -> AsyncIterator[bytes]:
    upstream = stream_provider_events(app, turn)
    text_parts: list[str] = []
    tools: dict[int, _ToolBuffer] = {}
    usage: ProviderUsage | None = None
    settled = False
    try:
        route = _route_payload(turn)
        yield _data(
            _chunk(
                completion_id=completion_id,
                created=created,
                model=turn.route.model,
                choices=[
                    {
                        "index": 0,
                        "delta": {"role": "assistant"},
                        "finish_reason": None,
                    }
                ],
                route=route,
            )
        )
        async for event in upstream:
            _terminal_order(usage, event.kind)
            delta: dict[str, object] | None = None
            if event.kind == "text_delta":
                content = event.text or ""
                text_parts.append(content)
                delta = {"content": content}
            elif event.kind == "reasoning_delta":
                delta = {"reasoning_content": event.text or ""}
            elif event.kind == "tool_call_delta":
                fragment = event.tool_call
                assert fragment is not None
                _append_tool(tools, fragment)
                function: dict[str, object] = {
                    "arguments": fragment.arguments_delta
                }
                if fragment.name is not None:
                    function["name"] = fragment.name
                tool_delta: dict[str, object] = {
                    "index": fragment.index,
                    "type": "function",
                    "function": function,
                }
                if fragment.id is not None:
                    tool_delta["id"] = fragment.id
                delta = {"tool_calls": [tool_delta]}
            elif event.kind == "usage":
                usage = event.usage
            elif event.kind == "done":
                if usage is None:
                    raise _protocol_error("missing_terminal_usage")
                await _settle_success(
                    app,
                    turn,
                    assistant_text="".join(text_parts),
                    usage=usage,
                    tool_calls=_assembled_tool_calls(tools),
                )
                settled = True
                yield _data(
                    _chunk(
                        completion_id=completion_id,
                        created=created,
                        model=turn.route.model,
                        choices=[
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": event.finish_reason or "stop",
                            }
                        ],
                        route=route,
                    )
                )
                if include_usage:
                    yield _data(
                        _chunk(
                            completion_id=completion_id,
                            created=created,
                            model=turn.route.model,
                            choices=[],
                            usage=_openai_usage(usage),
                            route=route,
                        )
                    )
                yield b"data: [DONE]\n\n"
                return
            if delta is not None:
                yield _data(
                    _chunk(
                        completion_id=completion_id,
                        created=created,
                        model=turn.route.model,
                        choices=[
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": None,
                            }
                        ],
                    )
                )
        raise _protocol_error("incomplete_provider_stream")
    except (asyncio.CancelledError, GeneratorExit):
        await _close_upstream(upstream)
        if not settled:
            await _settle_cancelled(app, turn, usage=usage)
            settled = True
        raise
    except Exception:
        if not settled:
            await _settle_failed(app, turn, usage=usage)
            settled = True
        yield _data(
            {
                "error": {
                    "message": "Chat completion failed",
                    "type": "server_error",
                    "code": "chat_completion_failed",
                }
            }
        )
        yield b"data: [DONE]\n\n"
    finally:
        await _close_upstream(upstream)


@router.post("/chat/completions")
async def chat_completions(data: OpenAIChatCompletionInput, request: Request):
    completion_id = f"chatcmpl-{uuid4().hex}"
    created = int(time.time())
    turn = await _prepare_turn(
        request.app,
        data,
        completion_id=completion_id,
    )
    if data.stream:
        include_usage = bool(
            data.stream_options and data.stream_options.include_usage
        )
        return StreamingResponse(
            _stream_completion(
                request.app,
                turn,
                completion_id=completion_id,
                created=created,
                include_usage=include_usage,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
    try:
        return await _collect_completion(
            request.app,
            turn,
            completion_id=completion_id,
            created=created,
        )
    except Exception:
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "message": "Chat completion failed",
                    "type": "server_error",
                    "code": "chat_completion_failed",
                }
            },
        )

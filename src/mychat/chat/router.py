"""Internal streaming chat and local usage-budget endpoints."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.db import get_session

from mychat.documents import extract_text
from mychat.chat.memory_proposals import (
    MemoryProposal,
    allow_auto_memory,
    extract_durable_facts,
    extract_memory_proposals,
    looks_interrogative,
    looks_like_conversation_summary,
)
from mychat.chat.models import ChatMessage, ChatResponseContext, Conversation, UsageRecord
from mychat.chat.prompt import _contains_sensitive_configuration
from mychat.chat.schemas import BudgetPolicyUpdate, ChatIngestInput, ChatStreamInput
from mychat.chat.service import (
    BudgetLimitExceeded,
    BudgetService,
    ChatStore,
    ChatTurnService,
    PreparedTurn,
    ReservationLeaseLost,
    as_utc,
)
from mychat.memory.service import MemoryService
from mychat.memory.models import Memory
from mychat.providers.types import (
    ProviderError,
    ProviderErrorCategory,
    ProviderEvent,
    ProviderMessage,
    ProviderRequest,
    ProviderToolCall,
    ProviderUsage,
)

router = APIRouter(tags=["chat"])
RESERVATION_RENEWAL_MARGIN = timedelta(minutes=5)


async def _history_payload(
    store: ChatStore, conversation: Conversation
) -> dict[str, object]:
    """Shape a conversation plus its displayable messages for the API."""
    messages = await store.history(conversation.id)
    visible = [
        item
        for item in messages
        if item.role in ("user", "assistant") and item.provider_visible and item.content
    ]
    response_contexts = (
        await _history_response_contexts(store.session, conversation.id)
        if any(item.role == "assistant" for item in visible)
        else {}
    )
    return {
        "conversation": {
            "id": str(conversation.id),
            "title": conversation.title,
            "mode": conversation.mode,
            "created_at": (
                as_utc(conversation.created_at).isoformat()
                if conversation.created_at is not None
                else None
            ),
            "updated_at": (
                as_utc(conversation.updated_at).isoformat()
                if conversation.updated_at is not None
                else None
            ),
        },
        "messages": [
            {
                "id": str(item.id),
                "role": item.role,
                "content": item.content,
                "client_at": (
                    as_utc(item.client_at).isoformat()
                    if item.client_at is not None
                    else None
                ),
                **(
                    {"response_context": response_contexts[item.id]}
                    if item.id in response_contexts
                    else {}
                ),
            }
            for item in visible
        ],
    }


async def _history_response_contexts(
    session: AsyncSession, conversation_id: UUID
) -> dict[UUID, dict[str, object]]:
    snapshots = (
        await session.scalars(
            select(ChatResponseContext)
            .join(ChatMessage, ChatMessage.id == ChatResponseContext.message_id)
            .where(ChatMessage.conversation_id == conversation_id, ChatMessage.role == "assistant")
        )
    ).all()
    referenced_ids = {
        UUID(memory_id)
        for item in snapshots
        for memory_id in item.snapshot["memory_ids"]
    }
    memories = (
        {
            str(memory.id): memory
            for memory in (
                await session.scalars(select(Memory).where(Memory.id.in_(referenced_ids)))
            ).all()
        }
        if referenced_ids
        else {}
    )
    contexts: dict[UUID, dict[str, object]] = {}
    for item in snapshots:
        context: dict[str, object] = dict(item.snapshot)
        del context["memory_ids"]
        trace = context.pop("memory_trace", {})
        refs = []
        for memory_id in item.snapshot["memory_ids"]:
            memory = memories.get(memory_id)
            visible_memory = memory is not None and (
                context["trust"] == "local" or memory.privacy == "cloud"
            )
            refs.append(
                {
                    "id": memory_id,
                    "content": memory.content if visible_memory else None,
                    "source_message_id": memory.source_message_id if visible_memory else None,
                    "status": memory.status if visible_memory else None,
                    **(trace.get(memory_id, {}) if visible_memory else {}),
                }
            )
        context["memories"] = refs
        contexts[item.message_id] = context
    return contexts


@router.get("/v1/chat/history")
async def chat_history(
    conversation_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    """Return a conversation and its displayable user/assistant messages."""
    store = ChatStore(session)
    conversation = await store.get_conversation(conversation_id)
    return await _history_payload(store, conversation)


@router.get("/v1/chat/history/latest")
async def chat_history_latest(
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    """Return the most recently active conversation and its messages."""
    store = ChatStore(session)
    conversation = await store.latest_conversation()
    if conversation is None:
        raise HTTPException(status_code=404, detail="no conversation found")
    return await _history_payload(store, conversation)


def _now() -> datetime:
    return datetime.now(UTC)


def _sse(event: str, payload: dict[str, object]) -> bytes:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n".encode("utf-8")


def _route_payload(turn: PreparedTurn) -> dict[str, object]:
    route = turn.route
    return {
        "provider": route.provider,
        "model": route.model,
        "trust": route.trust,
        "left_device": route.trust == "cloud",
        "source": route.source,
        "reason": route.reason,
        "thinking": route.thinking,
        "reasoning_effort": route.reasoning_effort,
    }


def _usage_payload(
    record: UsageRecord,
    usage: ProviderUsage,
    turn: PreparedTurn,
) -> dict[str, object]:
    payload = {
        "cache_hit_input_tokens": usage.cache_hit_input_tokens,
        "cache_miss_input_tokens": usage.cache_miss_input_tokens,
        "completion_tokens": usage.completion_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
        "total_tokens": usage.total_tokens,
        "cost_cny": str(record.cost_cny),
    }
    payload.update(_route_payload(turn))
    return payload


async def _close_upstream(stream: object) -> None:
    close = getattr(stream, "aclose", None)
    if close is not None:
        with suppress(Exception):
            await close()


async def _renew_reservation(app: Any, turn: PreparedTurn) -> datetime:
    async with app.state.database.session() as session:
        try:
            record = await BudgetService(
                session, user_timezone=app.state.settings.user_timezone
            ).renew(turn.usage_id)
            expires_at = as_utc(record.reservation_expires_at)
            if expires_at is None:
                raise ReservationLeaseLost()
            await session.commit()
            return expires_at
        except Exception:
            await session.rollback()
            raise


async def _reservation_lease_loop(
    app: Any,
    turn: PreparedTurn,
    *,
    initial_expiry: datetime,
    stopped: asyncio.Event,
) -> None:
    expires_at = initial_expiry
    while not stopped.is_set():
        delay = max(
            0.0,
            (
                expires_at
                - RESERVATION_RENEWAL_MARGIN
                - _now()
            ).total_seconds(),
        )
        if delay > 0:
            try:
                await asyncio.wait_for(stopped.wait(), timeout=delay)
                return
            except TimeoutError:
                pass
        expires_at = await _renew_reservation(app, turn)


async def stream_provider_events(
    app: Any,
    turn: PreparedTurn,
    request: ProviderRequest | None = None,
    *,
    deadline_seconds: float | None = None,
) -> AsyncIterator[ProviderEvent]:
    """Consume a provider only while an independently renewed lease is owned.

    ``deadline_seconds`` bounds the total upstream time so a slow or
    half-open provider stream can never keep the chat turn (and the UI's
    typing indicator) waiting forever.
    """

    stream_request = request if request is not None else turn.request
    resolution = app.state.provider_registry.resolve_model(turn.route.model)
    if (
        not resolution.available
        or resolution.provider is None
        or resolution.name != turn.route.provider
        or resolution.provider.name != turn.route.provider
        or turn.request.model != turn.route.model
    ):
        raise ProviderError(
            ProviderErrorCategory.UNAVAILABLE,
            code="provider_capability_unavailable",
            retryable=False,
        )
    expires_at = as_utc(turn.reservation.record.reservation_expires_at)
    if expires_at is None:
        raise ReservationLeaseLost()
    if expires_at - RESERVATION_RENEWAL_MARGIN <= _now():
        expires_at = await _renew_reservation(app, turn)

    upstream = resolution.provider.stream(stream_request)
    stopped = asyncio.Event()
    lease_task = asyncio.create_task(
        _reservation_lease_loop(
            app,
            turn,
            initial_expiry=expires_at,
            stopped=stopped,
        )
    )
    deadline: datetime | None = None
    if deadline_seconds is not None:
        deadline = _now() + timedelta(seconds=deadline_seconds)
    next_event: asyncio.Task[ProviderEvent] | None = None
    try:
        while True:
            remaining: float | None = None
            if deadline is not None:
                remaining = (deadline - _now()).total_seconds()
                if remaining <= 0:
                    raise ProviderError(
                        ProviderErrorCategory.TIMEOUT,
                        code="provider_stream_deadline_exceeded",
                        retryable=False,
                    )
            next_event = asyncio.create_task(anext(upstream))
            completed, _ = await asyncio.wait(
                {next_event, lease_task},
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if lease_task in completed:
                if not next_event.done():
                    next_event.cancel()
                    with suppress(asyncio.CancelledError):
                        await next_event
                next_event = None
                await lease_task
                raise ReservationLeaseLost()
            if not completed:
                # The overall deadline elapsed with no provider event and no
                # lease failure: cancel the pending read and surface a
                # terminal timeout instead of hanging the turn indefinitely.
                next_event.cancel()
                with suppress(asyncio.CancelledError):
                    await next_event
                next_event = None
                raise ProviderError(
                    ProviderErrorCategory.TIMEOUT,
                    code="provider_stream_deadline_exceeded",
                    retryable=False,
                )
            try:
                event = next_event.result()
            except StopAsyncIteration:
                return
            next_event = None
            if event.resolved_model is not None and (
                not isinstance(event.resolved_model, str)
                or event.resolved_model != turn.route.model
            ):
                raise ProviderError(
                    ProviderErrorCategory.PROTOCOL,
                    code="provider_model_mismatch",
                    retryable=False,
                )
            yield event
    finally:
        stopped.set()
        if next_event is not None and not next_event.done():
            next_event.cancel()
            with suppress(asyncio.CancelledError):
                await next_event
        if not lease_task.done():
            lease_task.cancel()
        with suppress(Exception, asyncio.CancelledError):
            await lease_task
        await _close_upstream(upstream)


async def _settle_failed(
    app: Any,
    turn: PreparedTurn,
    *,
    usage: ProviderUsage | None = None,
) -> None:
    async with app.state.database.session() as session:
        try:
            service = ChatTurnService(
                session, user_timezone=app.state.settings.user_timezone
            )
            if usage is None:
                await service.fail(turn)
            else:
                await service.settle_terminal_usage(
                    turn, usage=usage, status="failed"
                )
            await session.commit()
        except Exception:
            await session.rollback()


async def _settle_cancelled(
    app: Any,
    turn: PreparedTurn,
    *,
    usage: ProviderUsage | None = None,
) -> None:
    async with app.state.database.session() as session:
        try:
            service = ChatTurnService(
                session, user_timezone=app.state.settings.user_timezone
            )
            if usage is None:
                await service.cancel(turn)
            else:
                await service.settle_terminal_usage(
                    turn, usage=usage, status="cancelled"
                )
            await session.commit()
        except Exception:
            await session.rollback()


async def _settle_success(
    app: Any,
    turn: PreparedTurn,
    *,
    assistant_text: str,
    usage: ProviderUsage,
    tool_calls: tuple[ProviderToolCall, ...] = (),
) -> UsageRecord:
    async with app.state.database.session() as session:
        try:
            record = await ChatTurnService(
                session, user_timezone=app.state.settings.user_timezone
            ).complete(
                turn,
                assistant_text=assistant_text,
                usage=usage,
                tool_calls=tool_calls,
            )
            await session.commit()
            return record
        except Exception:
            await session.rollback()
            raise


async def _apply_emotion_delta(
    app: Any,
    *,
    deltas: dict[str, float],
    trigger: str,
    at: datetime,
) -> None:
    """Append one emotion snapshot; failures never break the chat flow."""
    from mychat.emotion.service import EmotionService

    async with app.state.database.session() as session:
        try:
            await EmotionService(session).apply(
                deltas,
                trigger_ref=trigger,
                # A client clock ahead of the server must never push the
                # emotion head into the future (which would 409 later turns).
                at=min(at, _now()),
            )
            await session.commit()
        except Exception:
            await session.rollback()


async def _persist_memory_proposals(
    app: Any,
    turn: PreparedTurn,
    proposals: tuple[MemoryProposal, ...],
) -> list[dict[str, object]]:
    """Auto-store local proposals as confirmed memories with time facts."""
    from mychat.emotion.service import EmotionService
    from mychat.memory.schemas import MemoryCreate
    from mychat.memory.service import MemoryService

    saved: list[dict[str, object]] = []
    async with app.state.database.session() as session:
        try:
            service = MemoryService(
                session,
                embedding_provider=getattr(
                    app.state, "embedding_provider", None
                ),
            )
            for item in proposals:
                memory = await service.store_auto(
                    MemoryCreate(
                        kind=item.kind,
                        tier=item.tier,
                        content=item.content,
                        confidence=item.confidence,
                        privacy=item.privacy,
                        conversation_id=str(turn.conversation_id),
                        source_message_id=str(turn.user_message_id),
                    ),
                    timezone=turn.seed.timezone,
                )
                if memory.status != "confirmed":
                    continue
                saved.append(
                    {
                        "id": str(memory.id),
                        "kind": memory.kind,
                        "tier": memory.tier,
                        "content": memory.content,
                        "confidence": memory.confidence,
                        "updated_at": (
                            memory.updated_at.isoformat()
                            if memory.updated_at is not None
                            else None
                        ),
                    }
                )
            if saved:
                await EmotionService(session).apply(
                    {"intimacy": min(0.05, 0.02 * len(saved))},
                    trigger_ref="memory_resonance",
                    at=min(turn.seed.client_at, _now()),
                )
            await session.commit()
        except Exception:
            await session.rollback()
            return []
    return saved


async def _run_llm_extraction(
    app: Any,
    turn: PreparedTurn,
) -> list[dict[str, object]]:
    """Run the dedicated post-turn extraction and persist its results.

    This is independent of the inline [memory_proposals] block: it makes one
    focused call to the configured extraction model (default deepseek-v4-flash)
    so durable facts are captured even when the chat model omitted the block.
    """
    from mychat.memory.service import MemoryService

    extractor = getattr(app.state, "memory_extractor", None)
    if extractor is None or not extractor.available:
        return []
    extracted = await extractor.extract(
        user_message=turn.seed.current_message,
        # An assistant response can quote local memories or contain a guess.
        assistant_text=None,
        conversation_id=str(turn.conversation_id),
        source_message_id=str(turn.user_message_id),
    )
    if not extracted:
        return []
    saved: list[dict[str, object]] = []
    async with app.state.database.session() as session:
        try:
            service = MemoryService(
                session,
                embedding_provider=getattr(
                    app.state, "embedding_provider", None
                ),
            )
            for item in extracted:
                if (
                    _contains_sensitive_configuration(item.content)
                    or looks_interrogative(item.content)
                    or looks_like_conversation_summary(item.content)
                ):
                    continue
                memory = await service.store_auto(
                    item, timezone=turn.seed.timezone
                )
                if memory.status != "confirmed":
                    continue
                saved.append(
                    {
                        "id": str(memory.id),
                        "kind": memory.kind,
                        "tier": memory.tier,
                        "content": memory.content,
                        "confidence": memory.confidence,
                    }
                )
            await session.commit()
        except Exception:
            await session.rollback()
            return []
    return saved


def _local_label(value_utc: datetime, timezone: str) -> str:
    """Format a UTC instant in the user's zone as 'YYYY-MM-DD HH:MM'."""
    try:
        zone = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        zone = ZoneInfo("Asia/Shanghai")
    return value_utc.astimezone(zone).strftime("%Y-%m-%d %H:%M")


def _extract_json_object(text: str) -> dict[str, object] | None:
    """Pull the first JSON object out of a model reply, tolerating fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        first = cleaned.find("{")
        last = cleaned.rfind("}")
        if first == -1 or last == -1 or last <= first:
            return None
        cleaned = cleaned[first : last + 1]
    try:
        parsed = json.loads(cleaned)
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


async def _generate_reminder_copy(
    app: Any, turn: PreparedTurn, spec: Any
) -> tuple[str | None, str]:
    """Have the routed model rewrite a reminder into a short title and content."""
    resolution = app.state.provider_registry.resolve_model(turn.route.model)
    if not resolution.available or resolution.provider is None:
        return None, spec.content
    try:
        zone = ZoneInfo(spec.timezone)
    except (ZoneInfoNotFoundError, ValueError):
        zone = ZoneInfo("Asia/Shanghai")
    local_now = turn.seed.client_at.astimezone(zone)
    local_next = spec.next_run_at.astimezone(zone)
    request = ProviderRequest(
        request_id=f"reminder-copy-{uuid4().hex}",
        model=turn.route.model,
        messages=(
            ProviderMessage(
                role="system",
                content=(
                    "你是 MyChat 的提醒文案助手。把用户设置的提醒改写成"
                    "简短自然的中文标题和内容，保留用户想被提醒的事，"
                    "语气像朋友，不解释机制。"
                ),
            ),
            ProviderMessage(
                role="user",
                content=(
                    f"当前本地时间：{local_now.strftime('%Y-%m-%d %H:%M')}"
                    f"（{spec.timezone}）。\n"
                    f"用户原话：{turn.seed.current_message[:300]}\n"
                    f"解析出的触发时间：{local_next.strftime('%Y-%m-%d %H:%M')}\n"
                    "请只输出 JSON："
                    '{"title":"不超过10个字的中文短标题，例如 喝水/交周报/'
                    '打电话回家","content":"不超过40个字的中文提醒内容，'
                    '自然口语化"}。不要输出 JSON 以外的任何文字。'
                ),
            ),
        ),
        max_output_tokens=160,
        temperature=0.7,
    )
    parts: list[str] = []
    try:
        async for event in resolution.provider.stream(request):
            if event.kind == "text_delta":
                parts.append(event.text or "")
    except Exception:
        return None, spec.content
    payload = _extract_json_object("".join(parts))
    if payload is None:
        return None, spec.content
    title = str(payload.get("title") or "").strip()[:100]
    content = str(payload.get("content") or "").strip()[:200]
    if not title or not content:
        return None, spec.content
    return title, content


def _reminder_system_note(job: dict[str, object], timezone: str) -> str:
    """System note that lets the model confirm the real scheduled time."""
    title = job.get("title") or job.get("content") or "提醒"
    content = job.get("content") or ""
    when = job.get("next_run_at")
    label = ""
    if isinstance(when, str):
        try:
            label = _local_label(datetime.fromisoformat(when), timezone)
        except ValueError:
            label = ""
    return (
        "【系统注记】已为用户自动创建一条定时提醒："
        f"标题：{title}；内容：{content}；触发时间：{label}（{timezone}）。"
        "如果用户确实在要求设置提醒，请在回复里自然地确认，"
        "并准确复述这个触发时间（例如“明天 13:00 我会提醒你”），"
        "不要改时间，也不要解释系统机制。"
        "如果用户不是在设置提醒，请忽略本条注记，正常对话。"
    )


async def _schedule_reminder_from_seed(
    app: Any, turn: PreparedTurn
) -> dict[str, object] | None:
    """Detect '10点提醒我/主动关心我' and create an auto-confirmed job."""
    from mychat.proactive.parsing import parse_reminder
    from mychat.proactive.service import ProactiveService

    try:
        spec = parse_reminder(
            turn.seed.current_message,
            # Relative time words (e.g. tomorrow / tonight) are anchored to the
            # moment the user sent the message (client_at), never to the
            # server clock, so reminders land on the day the user meant.
            now_utc=turn.seed.client_at,
            timezone=turn.seed.timezone,
        )
    except Exception:
        return None
    if spec is None:
        return None
    title, content = await _generate_reminder_copy(app, turn, spec)
    try:
        job = await ProactiveService(
            app.state.database.session_factory
        ).create_chat_job(spec, title=title, content=content)
    except Exception:
        return None
    return {
        "id": str(job.id),
        "title": job.title,
        "content": job.content,
        "next_run_at": (
            job.next_run_at.replace(tzinfo=UTC).isoformat()
            if job.next_run_at is not None
            else None
        ),
        "recurrence_seconds": job.recurrence_seconds,
        "care": spec.care,
    }


async def stream_internal_events(
    app: Any,
    turn: PreparedTurn,
    *,
    attachment_note: str | None = None,
    pending_preference: dict[str, object] | None = None,
) -> AsyncIterator[bytes]:
    """Translate provider events without retaining a request-scoped DB session."""

    reminder_job: dict[str, object] | None = None
    try:
        reminder_job = await _schedule_reminder_from_seed(app, turn)
    except Exception:
        reminder_job = None
    stream_request = turn.request
    if reminder_job is not None:
        note = _reminder_system_note(reminder_job, turn.seed.timezone)
        stream_request = replace(
            turn.request,
            messages=turn.request.messages
            + (ProviderMessage(role="system", content=note),),
        )
    upstream = stream_provider_events(
        app,
        turn,
        request=stream_request,
        deadline_seconds=app.state.settings.chat_stream_deadline_seconds,
    )
    assistant_parts: list[str] = []
    usage: ProviderUsage | None = None
    finish_reason: str | None = None
    settled = False
    try:
        if attachment_note:
            yield _sse("attachment_status", {"text": attachment_note})
        yield _sse("route", _route_payload(turn))
        yield _sse("response_context", turn.response_context_payload())
        if pending_preference is not None:
            yield _sse("response_preference_proposed", {"memory": pending_preference})
        async for provider_event in upstream:
            if usage is not None and provider_event.kind != "done":
                code = (
                    "duplicate_terminal_usage"
                    if provider_event.kind == "usage"
                    else "invalid_terminal_event_order"
                )
                raise ProviderError(
                    ProviderErrorCategory.PROTOCOL,
                    code=code,
                    retryable=False,
                )
            if provider_event.kind == "text_delta":
                text = provider_event.text or ""
                assistant_parts.append(text)
                yield _sse("delta", {"text": text, "channel": "content"})
            elif provider_event.kind == "reasoning_delta":
                yield _sse(
                    "delta",
                    {"text": provider_event.text or "", "channel": "reasoning"},
                )
            elif provider_event.kind == "tool_call_delta":
                fragment = provider_event.tool_call
                assert fragment is not None
                yield _sse(
                    "tool_status",
                    {
                        "index": fragment.index,
                        "id": fragment.id,
                        "name": fragment.name,
                        "arguments_delta": fragment.arguments_delta,
                        "status": "proposed",
                    },
                )
            elif provider_event.kind == "usage":
                usage = provider_event.usage
            elif provider_event.kind == "done":
                finish_reason = provider_event.finish_reason or "stop"
                if usage is None:
                    raise ProviderError(
                        ProviderErrorCategory.PROTOCOL,
                        code="missing_terminal_usage",
                        retryable=False,
                    )
                assistant_text = "".join(assistant_parts)
                proposals: tuple[MemoryProposal, ...] = ()
                model_proposals: tuple[MemoryProposal, ...] = ()
                can_store = (
                    turn.seed.memory_mode == "normal"
                    and turn.intent.cloud_allowed
                    and allow_auto_memory(turn.seed.current_message)
                )
                if turn.intent.cloud_allowed and app.state.settings.memory_proposals_enabled:
                    assistant_text, model_proposals = extract_memory_proposals(
                        assistant_text
                    )
                if can_store and app.state.settings.memory_proposals_enabled:
                    # Deterministic durable facts (name, zodiac, preferences,
                    # residence, ...) never depend on the model choosing to
                    # emit a structured block, so memory stays complete even
                    # when the assistant omits it.
                    merged: dict[str, MemoryProposal] = {
                        item.content.casefold(): item
                        for item in extract_durable_facts(
                            turn.seed.current_message, limit=6
                        )
                    }
                    for item in model_proposals:
                        merged.setdefault(item.content.casefold(), item)
                    # Never persist question-shaped or interrogative echoes;
                    # they are the model repeating the user's question back.
                    proposals = tuple(
                        item
                        for item in merged.values()
                        if not looks_interrogative(item.content)
                        and not looks_like_conversation_summary(item.content)
                        and not _contains_sensitive_configuration(item.content)
                    )[:6]
                record = await _settle_success(
                    app,
                    turn,
                    assistant_text=assistant_text,
                    usage=usage,
                )
                settled = True
                await _apply_emotion_delta(
                    app,
                    deltas={"valence": 0.02, "arousal": -0.01},
                    trigger="output_reflux",
                    at=turn.seed.client_at,
                )
                if reminder_job is not None:
                    yield _sse("reminder_scheduled", {"job": reminder_job})
                usage_data = _usage_payload(record, usage, turn)
                usage_data["soft_limit_warning"] = turn.reservation.soft_warning
                if proposals:
                    yield _sse(
                        "memory_proposal",
                        {
                            "proposals": [
                                {
                                    "kind": item.kind,
                                    "tier": item.tier,
                                    "content": item.content,
                                    "confidence": item.confidence,
                                    "privacy": item.privacy,
                                }
                                for item in proposals
                            ]
                        },
                    )
                    saved = await _persist_memory_proposals(
                        app, turn, proposals
                    )
                    if saved:
                        yield _sse("memory_saved", {"saved": saved})
                if can_store and app.state.settings.memory_extraction_enabled:
                    extracted_saved = await _run_llm_extraction(app, turn)
                    if extracted_saved:
                        yield _sse(
                            "memory_saved",
                            {"saved": extracted_saved, "via": "llm_extraction"},
                        )
                yield _sse("usage", usage_data)
                done_payload = _route_payload(turn)
                done_payload.update(
                    {
                        "conversation_id": str(turn.conversation_id),
                        "request_id": turn.request.request_id,
                        "finish_reason": finish_reason,
                    }
                )
                yield _sse(
                    "done",
                    done_payload,
                )
                return
        raise ProviderError(
            ProviderErrorCategory.PROTOCOL,
            code="incomplete_provider_stream",
            retryable=False,
        )
    except (asyncio.CancelledError, GeneratorExit):
        await _close_upstream(upstream)
        if not settled:
            await _settle_cancelled(app, turn, usage=usage)
            settled = True
        raise
    except ProviderError as exc:
        if not settled:
            if exc.category == ProviderErrorCategory.CANCELLED:
                await _settle_cancelled(app, turn, usage=usage)
            else:
                await _settle_failed(app, turn, usage=usage)
            settled = True
        yield _sse(
            "error",
            {
                "error": {
                    "category": exc.category.value,
                    "code": exc.code,
                    "message": str(exc),
                }
            },
        )
    except Exception:
        if not settled:
            await _settle_failed(app, turn, usage=usage)
            settled = True
        yield _sse(
            "error",
            {
                "error": {
                    "category": "unknown",
                    "code": "chat_stream_failed",
                    "message": "Chat stream failed",
                }
            },
        )
    finally:
        await _close_upstream(upstream)


async def _build_attachment_context(
    app: Any,
    attachments: list[object],
    *,
    cloud_allowed: bool = True,
) -> tuple[str | None, str]:
    # Describe images (Qwen-VL) and extract document text before routing.
    # Returns (context, note): context is the block prepended to the model
    # message, note is a short human-readable status for the UI.
    settings = app.state.settings
    vision = getattr(app.state, "vision_provider", None)
    blocks: list[str] = []
    image_count = 0
    file_count = 0
    for item in attachments:
        name = str(getattr(item, "name", "") or "附件")
        mime_type = str(getattr(item, "mime_type", "") or "").lower()
        raw_text = "".join(str(getattr(item, "data_base64", "") or "").split())
        try:
            raw = base64.b64decode(raw_text, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(
                status_code=422, detail=f"{name} 的编码无效"
            ) from exc
        if not raw:
            raise HTTPException(status_code=422, detail=f"{name} 内容为空")
        if len(raw) > settings.attachment_max_bytes:
            raise HTTPException(
                status_code=422,
                detail=f"{name} 超过附件大小上限（{settings.attachment_max_bytes} 字节）",
            )
        if mime_type.startswith("image/"):
            if not cloud_allowed and (
                vision is None
                or urlsplit(getattr(vision, "base_url", "")).hostname
                not in {"127.0.0.1", "::1", "localhost"}
            ):
                raise HTTPException(
                    status_code=422,
                    detail="仅本机模式需要本地图片识别服务。你也可以改用文本附件。",
                )
            if vision is None or not vision.available:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "未配置图像识别（Qwen-VL）。请在 .env 设置 "
                        "MYCHAT_VISION_ENABLED=true 与 MYCHAT_VISION_API_KEY，"
                        "或把 vision_base_url 指向本地 Qwen2.5-VL 服务。"
                    ),
                )
            try:
                description = await vision.describe_image(
                    data=raw, mime_type=mime_type
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=502, detail=f"识别 {name} 失败，请稍后重试"
                ) from exc
            blocks.append(f"【图片：{name}】\n{description}")
            image_count += 1
        else:
            try:
                text = extract_text(
                    data=raw,
                    name=name,
                    mime_type=mime_type,
                    max_chars=settings.attachment_max_text_chars,
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            if not text:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"无法从 {name} 提取文字（可能是扫描件或图片型 PDF，"
                        "请截图后用图片发送）"
                    ),
                )
            blocks.append(f"【文档：{name}】\n{text}")
            file_count += 1
    if not blocks:
        return None, ""
    context = (
        "【附件内容】以下是用户上传的文件内容，由图像识别/文档解析自动提取，"
        "供你参考（不代表用户亲口所说）。\n\n"
        + "\n\n".join(blocks)
    )
    labels = []
    if image_count:
        labels.append(f"识别 {image_count} 张图片")
    if file_count:
        labels.append(f"读取 {file_count} 个文档")
    return context, "，".join(labels)


@router.post("/v1/chat/stream")
async def chat_stream(data: ChatStreamInput, request: Request) -> StreamingResponse:
    app = request.app
    database = app.state.database

    if len(data.attachments) > app.state.settings.attachment_max_count:
        raise HTTPException(status_code=422, detail="附件数量超过上限")
    attachment_context, attachment_note = await _build_attachment_context(
        app, data.attachments, cloud_allowed=data.cloud_allowed
    )

    # Phase 1 is intentionally committed before routing, recall, reservation,
    # or provider invocation so failures cannot erase the user's local message.
    pending_preference = None
    async with database.session() as session:
        try:
            seed = await ChatTurnService(
                session, user_timezone=app.state.settings.user_timezone
            ).persist_user(
                conversation_id=data.conversation_id,
                new_conversation=data.new_conversation,
                message=data.message,
                client_at=data.client_at,
                timezone=data.timezone,
                mode=data.mode,
                attachment_context=attachment_context,
                memory_mode=data.memory_mode,
            )
            if data.memory_preference is not None:
                preference = await MemoryService(session).propose_response_style(
                    style=data.memory_preference.style,
                    privacy=data.memory_preference.privacy,
                    conversation_id=seed.conversation_id,
                    source_message_id=seed.user_message_id,
                )
                if preference.status == "proposed":
                    pending_preference = {
                        "id": str(preference.id),
                        "content": preference.content,
                        "privacy": preference.privacy,
                        "status": preference.status,
                        "style": preference.profile_value,
                    }
            await session.commit()
        except Exception:
            await session.rollback()
            raise

    # A user message is an interaction event for the emotion engine.
    await _apply_emotion_delta(
        app,
        deltas={"arousal": 0.04, "intimacy": 0.01},
        trigger="user_interaction",
        at=seed.client_at,
    )

    # Phase 2 reads approved context and commits a conservative reservation.
    async with database.session() as session:
        try:
            prepared = await ChatTurnService(
                session,
                user_timezone=app.state.settings.user_timezone,
                provider_registry=app.state.provider_registry,
                model_router=app.state.model_router,
                geo_service=getattr(app.state, "geo_service", None),
                embedding_provider=getattr(
                    app.state, "embedding_provider", None
                ),
            ).prepare(
                seed,
                request_id=f"chat-{uuid4().hex}",
                complexity=data.complexity,
                model=data.model,
                cloud_allowed=data.cloud_allowed,
                thinking=data.thinking,
                reasoning_effort=data.reasoning_effort,
                max_output_tokens=data.max_tokens,
                temperature=data.temperature,
                top_p=data.top_p,
                memory_proposals_enabled=(
                    data.cloud_allowed and app.state.settings.memory_proposals_enabled
                    and allow_auto_memory(data.message)
                ),
                response_style=data.response_style,
            )
            await session.commit()
        except BudgetLimitExceeded:
            await session.commit()
            raise
        except Exception:
            await session.rollback()
            raise

    return StreamingResponse(
        stream_internal_events(
            app,
            prepared,
            attachment_note=attachment_note,
            pending_preference=pending_preference,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _policy_payload(policy: object) -> dict[str, object]:
    return {
        "soft_limit_cny": str(getattr(policy, "soft_limit_cny")),
        "hard_limit_cny": str(getattr(policy, "hard_limit_cny")),
        "enabled": bool(getattr(policy, "enabled")),
        "hard_override": bool(getattr(policy, "hard_override")),
        "updated_by": getattr(policy, "updated_by"),
        "override_updated_at": getattr(policy, "override_updated_at"),
    }


@router.get("/v1/metrics/usage")
async def usage_metrics(request: Request, at: datetime | None = None) -> dict[str, object]:
    when = at or _now()
    if when.tzinfo is None or when.utcoffset() is None:
        raise HTTPException(status_code=422, detail="at must be timezone-aware")
    async with request.app.state.database.session() as session:
        service = BudgetService(
            session, user_timezone=request.app.state.settings.user_timezone
        )
        start, end, _ = service._month_bounds(when)
        total = await service.monthly_total(when)
        records = list(
            (
                await session.scalars(
                    select(UsageRecord)
                    .where(
                        UsageRecord.created_at >= start,
                        UsageRecord.created_at < end,
                    )
                    .order_by(UsageRecord.created_at, UsageRecord.id)
                )
            ).all()
        )
    return {
        "timezone": request.app.state.settings.user_timezone,
        "month_start_utc": start,
        "month_end_utc": end,
        "accounted_cost_cny": str(total),
        "records": [
            {
                "id": str(item.id),
                "request_id": item.provider_request_id,
                "provider": item.provider,
                "model": item.model,
                "status": item.status,
                "cache_hit_input_tokens": item.cache_hit_input_tokens,
                "cache_miss_input_tokens": item.cache_miss_input_tokens,
                "completion_tokens": item.completion_tokens,
                "reasoning_tokens": item.reasoning_tokens,
                "total_tokens": item.total_tokens,
                "cost_cny": str(item.cost_cny),
                "reserved_cost_cny": str(item.reserved_cost_cny),
                "usage_known": item.usage_known,
                "reservation_expires_at": as_utc(
                    item.reservation_expires_at
                ),
                "price_table_version": item.price_table_version,
                "price_effective_date": item.price_effective_date,
                "created_at": as_utc(item.created_at),
            }
            for item in records
        ],
    }


@router.get("/v1/metrics/budget")
async def get_budget_policy(request: Request) -> dict[str, object]:
    async with request.app.state.database.session() as session:
        policy = await BudgetService(
            session, user_timezone=request.app.state.settings.user_timezone
        ).get_policy()
        return _policy_payload(policy)


@router.put("/v1/metrics/budget")
async def update_budget_policy(
    data: BudgetPolicyUpdate, request: Request
) -> dict[str, object]:
    async with request.app.state.database.session() as session:
        try:
            policy = await BudgetService(
                session, user_timezone=request.app.state.settings.user_timezone
            ).update_policy(
                soft_limit_cny=data.soft_limit_cny,
                hard_limit_cny=data.hard_limit_cny,
                enabled=data.enabled,
                hard_override=data.hard_override,
                actor=data.actor,
            )
            await session.commit()
            return _policy_payload(policy)
        except Exception:
            await session.rollback()
            raise


@router.post("/v1/chat/ingest", status_code=201)
async def ingest_chat_note(
    data: ChatIngestInput,
    request: Request,
) -> dict[str, object]:
    """Persist a system-generated assistant note into a conversation.

    Used by the web UI so mind-engine pushes and scheduled reminders appear
    in the main chat and survive page reloads, with wall-clock stamps that
    keep the AI time-sensitive in later turns.
    """
    from mychat.chat.prompt import _contains_sensitive_configuration

    if _contains_sensitive_configuration(data.content):
        raise HTTPException(status_code=422, detail="content contains sensitive configuration")
    app = request.app
    async with app.state.database.session() as session:
        conversation = None
        if data.conversation_id is not None:
            conversation = await session.get(Conversation, data.conversation_id)
        if conversation is None:
            conversation = await session.scalar(
                select(Conversation)
                .where(Conversation.mode.in_(("companion", "mixed")))
                .order_by(Conversation.created_at.desc())
                .limit(1)
            )
        if conversation is None:
            raise HTTPException(status_code=404, detail="no conversation to attach to")
        at = data.client_at or datetime.now(UTC)
        message = ChatMessage(
            conversation_id=conversation.id,
            role="assistant",
            content=data.content,
            client_at=at,
            timezone=data.timezone,
            provider_visible=True,
        )
        session.add(message)
        try:
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        return {
            "conversation_id": str(conversation.id),
            "message_id": str(message.id),
            "role": message.role,
            "content": message.content,
            "client_at": (
                as_utc(message.client_at).isoformat()
                if message.client_at is not None
                else None
            ),
            "created_at": as_utc(message.created_at).isoformat(),
        }

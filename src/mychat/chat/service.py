"""Durable chat storage, monthly budget reservations, and turn orchestration."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import HTTPException
from sqlalchemy import and_, case, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.memory.models import Memory
from mychat.memory.heat import heat_tier

from mychat.chat.models import (
    RESERVATION_TTL,
    BudgetPolicy,
    ChatMessage,
    ChatResponseContext,
    MemoryMode,
    Conversation,
    ResponseContextSnapshot,
    UsageRecord,
)
from mychat.chat.compress import (
    COMPRESS_BATCH,
    should_compress,
    summarize_messages,
    uncompressed_messages,
)
from mychat.chat.estimation import estimate_request_input_tokens
from mychat.chat.memory_proposals import allow_auto_memory
from mychat.chat.prompt import PromptAssembler, _contains_sensitive_configuration
from mychat.chat.response_style import (
    Continuity,
    RequestedStyle,
    ResolvedStyle,
    StyleSource,
    current_direction,
    explicit_style,
    memory_direction,
    resolve_style,
    shares_context,
    transforms_source,
)
from mychat.emotion.service import EmotionService
from mychat.geo.service import GeoService
from mychat.memory.schemas import MemoryCreate
from mychat.memory.service import MemoryService
from mychat.persona.service import PersonaService
from mychat.providers.pricing import calculate_cost, estimate_cost
from mychat.providers.registry import ProviderRegistry
from mychat.providers.router import (
    ModelRouter,
    ModelUnavailableError,
    RouteDecision,
)
from mychat.providers.types import (
    ProviderMessage,
    ProviderRequest,
    ProviderToolCall,
    ProviderToolDefinition,
    ProviderUsage,
    ReasoningEffort,
)

CHAT_MODES = {"work", "companion", "mixed"}
MESSAGE_ROLES = {"system", "user", "assistant", "tool"}
BUDGET_ADVISORY_LOCK = "SELECT pg_advisory_xact_lock(hashtext(:key))"

logger = logging.getLogger("mychat.chat.service")


def _now() -> datetime:
    return datetime.now(UTC)


def as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _aware_utc(value: datetime, *, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise HTTPException(status_code=422, detail=f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _uuid(value: UUID | str) -> UUID:
    if isinstance(value, UUID):
        return value
    try:
        return UUID(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="conversation not found") from exc


def _validate_timezone(value: str) -> str:
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="timezone must be a valid IANA zone") from exc
    return value


def _accounted_cost(when: datetime):
    known_terminal = and_(
        UsageRecord.status.in_(("succeeded", "failed", "cancelled")),
        UsageRecord.usage_known.is_(True),
    )
    unknown_delivery_failure = and_(
        UsageRecord.status.in_(("failed", "cancelled")),
        UsageRecord.usage_known.is_(False),
    )
    return case(
        (
            and_(
                UsageRecord.status == "reserved",
                UsageRecord.reservation_expires_at > when,
            ),
            UsageRecord.reserved_cost_cny,
        ),
        (known_terminal, UsageRecord.cost_cny),
        (unknown_delivery_failure, UsageRecord.reserved_cost_cny),
        else_=0,
    )


class ChatStore:
    """Writes local conversation content without passing it to external services."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_conversation(
        self, *, mode: str, title: str | None = None
    ) -> Conversation:
        if mode not in CHAT_MODES:
            raise HTTPException(status_code=422, detail="invalid conversation mode")
        conversation = Conversation(title=title, mode=mode)
        self.session.add(conversation)
        await self.session.flush()
        return conversation

    async def get_conversation(self, conversation_id: UUID | str) -> Conversation:
        conversation = await self.session.get(Conversation, _uuid(conversation_id))
        if conversation is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        return conversation

    async def latest_conversation(self) -> Conversation | None:
        """Return the most recently active conversation, or None."""
        latest_id = await self.session.scalar(
            select(ChatMessage.conversation_id)
            .order_by(
                ChatMessage.client_at.desc(),
                ChatMessage.created_at.desc(),
                ChatMessage.id.desc(),
            )
            .limit(1)
        )
        if latest_id is None:
            return None
        return await self.get_conversation(latest_id)

    @staticmethod
    def _validate_role_metadata(
        *,
        role: str,
        content: str | None,
        tool_call_id: str | None,
        tool_calls: list[dict[str, object]] | None,
    ) -> None:
        if role not in MESSAGE_ROLES:
            raise HTTPException(status_code=422, detail="invalid message role")
        if role in {"system", "user"}:
            if not content:
                raise HTTPException(
                    status_code=422, detail="message content is required"
                )
            if tool_call_id is not None or tool_calls:
                raise HTTPException(
                    status_code=422,
                    detail="tool metadata is not allowed on this role",
                )
        elif role == "assistant":
            if tool_call_id is not None:
                raise HTTPException(
                    status_code=422,
                    detail="assistant messages cannot carry tool_call_id",
                )
            if not content and not tool_calls:
                raise HTTPException(
                    status_code=422,
                    detail="assistant messages need content or tool_calls",
                )
        else:
            if not content:
                raise HTTPException(
                    status_code=422, detail="tool messages require content"
                )
            if not tool_call_id:
                raise HTTPException(
                    status_code=422, detail="tool messages require tool_call_id"
                )
            if tool_calls:
                raise HTTPException(
                    status_code=422,
                    detail="tool messages cannot carry tool_calls",
                )

    async def append_message(
        self,
        conversation_id: UUID | str,
        *,
        role: str,
        content: str | None,
        client_at: datetime,
        timezone: str,
        provider_visible: bool = True,
        provider_request_id: str | None = None,
        name: str | None = None,
        tool_call_id: str | None = None,
        tool_calls: list[dict[str, object]] | None = None,
    ) -> ChatMessage:
        conversation = await self.get_conversation(conversation_id)
        self._validate_role_metadata(
            role=role,
            content=content,
            tool_call_id=tool_call_id,
            tool_calls=tool_calls,
        )
        occurred = _aware_utc(client_at, field="client_at")
        normalized_timezone = _validate_timezone(timezone)
        message = ChatMessage(
            conversation_id=conversation.id,
            role=role,
            content=content,
            name=name,
            tool_call_id=tool_call_id,
            tool_calls=tool_calls,
            client_at=occurred,
            timezone=normalized_timezone,
            provider_visible=provider_visible,
            provider_request_id=provider_request_id,
        )
        self.session.add(message)
        await self.session.flush()
        return message

    async def history(self, conversation_id: UUID | str) -> list[ChatMessage]:
        conversation = await self.get_conversation(conversation_id)
        return list(
            (
                await self.session.scalars(
                    select(ChatMessage)
                    .where(ChatMessage.conversation_id == conversation.id)
                    .order_by(
                        ChatMessage.client_at,
                        ChatMessage.created_at,
                        ChatMessage.id,
                    )
                )
            ).all()
        )


@dataclass(frozen=True, slots=True)
class BudgetReservation:
    record: UsageRecord
    soft_warning: bool


class BudgetLimitExceeded(HTTPException):
    """Safe control-flow signal whose rejected audit must be committed."""

    def __init__(self) -> None:
        super().__init__(
            status_code=402,
            detail="monthly budget hard limit exceeded",
        )


class ReservationLeaseLost(RuntimeError):
    """Fixed safe signal that an in-flight request no longer owns its budget lease."""

    def __init__(self) -> None:
        super().__init__("usage reservation lease was lost")


class BudgetService:
    """Serializes monthly reservations and reconciles them with terminal usage."""

    def __init__(self, session: AsyncSession, *, user_timezone: str) -> None:
        self.session = session
        try:
            self.user_timezone = ZoneInfo(user_timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("user_timezone must be a valid IANA zone") from exc

    @property
    def _is_postgresql(self) -> bool:
        return bool(
            self.session.bind and self.session.bind.dialect.name == "postgresql"
        )

    async def _lock(self, key: str) -> None:
        if self._is_postgresql:
            await self.session.execute(text(BUDGET_ADVISORY_LOCK), {"key": key})

    def _policy_statement(self, *, for_update: bool):
        statement = select(BudgetPolicy).where(BudgetPolicy.id == 1)
        if for_update and self._is_postgresql:
            statement = statement.with_for_update()
        return statement.execution_options(populate_existing=True)

    def _usage_statement(self, usage_id: UUID, *, for_update: bool):
        statement = select(UsageRecord).where(UsageRecord.id == usage_id)
        if for_update and self._is_postgresql:
            statement = statement.with_for_update()
        return statement.execution_options(populate_existing=True)

    async def _policy(self, *, for_update: bool) -> BudgetPolicy:
        policy = await self.session.scalar(
            self._policy_statement(for_update=for_update)
        )
        if policy is None:
            policy = BudgetPolicy(
                id=1,
                soft_limit_cny=Decimal("50"),
                hard_limit_cny=Decimal("100"),
                enabled=True,
                hard_override=False,
                updated_by="system",
            )
            if for_update:
                self.session.add(policy)
                await self.session.flush()
        return policy

    async def get_policy(self) -> BudgetPolicy:
        return await self._policy(for_update=False)

    async def update_policy(
        self,
        *,
        soft_limit_cny: Decimal | None = None,
        hard_limit_cny: Decimal | None = None,
        enabled: bool | None = None,
        hard_override: bool | None = None,
        actor: str,
        at: datetime | None = None,
    ) -> BudgetPolicy:
        if actor != "user":
            raise HTTPException(
                status_code=403,
                detail="only the local user may update the budget policy",
            )
        when = _aware_utc(at or _now(), field="at")
        await self._lock("budget:policy")
        policy = await self._policy(for_update=True)
        soft = Decimal(soft_limit_cny) if soft_limit_cny is not None else policy.soft_limit_cny
        hard = Decimal(hard_limit_cny) if hard_limit_cny is not None else policy.hard_limit_cny
        if soft < 0 or hard < 0 or soft > hard:
            raise HTTPException(status_code=422, detail="invalid budget limits")
        policy.soft_limit_cny = soft
        policy.hard_limit_cny = hard
        if enabled is not None:
            policy.enabled = enabled
        if hard_override is not None and hard_override != policy.hard_override:
            policy.hard_override = hard_override
            policy.override_updated_at = when
        policy.updated_by = actor
        await self.session.flush()
        return policy

    def _month_bounds(self, at: datetime) -> tuple[datetime, datetime, str]:
        when = _aware_utc(at, field="at")
        local = when.astimezone(self.user_timezone)
        start_local = datetime(local.year, local.month, 1, tzinfo=self.user_timezone)
        if local.month == 12:
            end_local = datetime(local.year + 1, 1, 1, tzinfo=self.user_timezone)
        else:
            end_local = datetime(local.year, local.month + 1, 1, tzinfo=self.user_timezone)
        key = f"budget:{local.year:04d}-{local.month:02d}:{self.user_timezone.key}"
        return start_local.astimezone(UTC), end_local.astimezone(UTC), key

    async def monthly_total(self, at: datetime) -> Decimal:
        when = _aware_utc(at, field="at")
        start, end, _ = self._month_bounds(when)
        value = await self.session.scalar(
            select(func.coalesce(func.sum(_accounted_cost(when)), 0)).where(
                UsageRecord.created_at >= start,
                UsageRecord.created_at < end,
            )
        )
        return Decimal(value or 0)

    async def reserve(
        self,
        *,
        conversation_id: UUID,
        provider_request_id: str,
        provider: str,
        model: str,
        resolved_mode: str,
        cache_miss_input_tokens: int,
        requested_completion_tokens: int,
        estimated_cost_cny: Decimal,
        price_table_version: str,
        price_effective_date: date,
        at: datetime,
        enforce_cloud_limit: bool = True,
    ) -> BudgetReservation:
        when = _aware_utc(at, field="at")
        if resolved_mode not in CHAT_MODES:
            raise HTTPException(status_code=422, detail="invalid resolved mode")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (
                provider_request_id,
                provider,
                model,
                price_table_version,
            )
        ):
            raise HTTPException(status_code=422, detail="invalid usage reservation")
        if (
            cache_miss_input_tokens < 0
            or requested_completion_tokens < 0
            or estimated_cost_cny < 0
        ):
            raise HTTPException(status_code=422, detail="invalid usage reservation")
        if not isinstance(enforce_cloud_limit, bool):
            raise HTTPException(status_code=422, detail="invalid budget trust boundary")
        if not enforce_cloud_limit and not (
            provider in {"local_llama", "offline"}
            and (
                model in {"local-qwen3-8b", "local-qwen3-4b"}
                or provider == "offline"
            )
        ):
            raise HTTPException(status_code=422, detail="invalid budget trust boundary")
        start, end, lock_key = self._month_bounds(when)
        await self._lock(lock_key)
        policy = await self._policy(for_update=True)
        await self.session.execute(
            update(UsageRecord)
            .where(
                UsageRecord.created_at >= start,
                UsageRecord.created_at < end,
                UsageRecord.status == "reserved",
                UsageRecord.reservation_expires_at <= when,
            )
            .values(status="expired", updated_at=when)
            .execution_options(synchronize_session=False)
        )
        existing_statement = select(UsageRecord).where(
            UsageRecord.provider_request_id == provider_request_id
        ).execution_options(populate_existing=True)
        if self._is_postgresql:
            existing_statement = existing_statement.with_for_update()
        existing = await self.session.scalar(existing_statement)
        if existing is not None:
            expected = (
                existing.conversation_id == conversation_id
                and existing.provider == provider
                and existing.model == model
                and existing.resolved_mode == resolved_mode
                and existing.estimated_input_tokens == cache_miss_input_tokens
                and existing.requested_output_tokens == requested_completion_tokens
                and existing.reserved_cost_cny == estimated_cost_cny
                and existing.price_table_version == price_table_version
                and existing.price_effective_date == price_effective_date
            )
            if not expected:
                raise HTTPException(
                    status_code=409,
                    detail="provider request ID was already used with different parameters",
                )
            if existing.status != "reserved":
                raise HTTPException(
                    status_code=409,
                    detail="provider request ID is no longer reservable",
                )
            total = await self.monthly_total(when)
            return BudgetReservation(
                record=existing,
                soft_warning=bool(
                    enforce_cloud_limit
                    and policy.enabled
                    and total > policy.soft_limit_cny
                ),
            )
        current = await self.session.scalar(
            select(func.coalesce(func.sum(_accounted_cost(when)), 0)).where(
                UsageRecord.created_at >= start,
                UsageRecord.created_at < end,
            )
        )
        projected = Decimal(current or 0) + Decimal(estimated_cost_cny)
        rejected = (
            enforce_cloud_limit
            and policy.enabled
            and not policy.hard_override
            and projected > policy.hard_limit_cny
        )
        record = UsageRecord(
            conversation_id=conversation_id,
            provider_request_id=provider_request_id,
            provider=provider,
            model=model,
            resolved_mode=resolved_mode,
            estimated_input_tokens=cache_miss_input_tokens,
            requested_output_tokens=requested_completion_tokens,
            cache_hit_input_tokens=0,
            cache_miss_input_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            total_tokens=0,
            cost_cny=Decimal("0"),
            reserved_cost_cny=estimated_cost_cny,
            usage_known=False,
            reservation_expires_at=when + RESERVATION_TTL,
            price_table_version=price_table_version,
            price_effective_date=price_effective_date,
            status="rejected" if rejected else "reserved",
            created_at=when,
            updated_at=when,
        )
        self.session.add(record)
        await self.session.flush()
        if rejected:
            raise BudgetLimitExceeded()
        return BudgetReservation(
            record=record,
            soft_warning=bool(
                enforce_cloud_limit
                and policy.enabled
                and projected > policy.soft_limit_cny
            ),
        )

    async def reconcile(
        self,
        usage_id: UUID,
        *,
        cache_hit_input_tokens: int,
        cache_miss_input_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
        total_tokens: int,
        actual_cost_cny: Decimal,
        status: str = "succeeded",
        allow_expired: bool = False,
    ) -> UsageRecord:
        record = await self.session.scalar(
            self._usage_statement(usage_id, for_update=True)
        )
        if record is None:
            raise HTTPException(status_code=404, detail="usage reservation not found")
        can_reconcile_expired = (
            allow_expired
            and record.status == "expired"
            and status in {"failed", "cancelled"}
        )
        if record.status != "reserved" and not can_reconcile_expired:
            return record
        if status not in {"succeeded", "failed", "cancelled"}:
            raise HTTPException(status_code=422, detail="invalid terminal usage status")
        if (
            min(
                cache_hit_input_tokens,
                cache_miss_input_tokens,
                completion_tokens,
                reasoning_tokens,
                total_tokens,
            )
            < 0
            or reasoning_tokens > completion_tokens
            or total_tokens
            != cache_hit_input_tokens + cache_miss_input_tokens + completion_tokens
            or actual_cost_cny < 0
        ):
            raise HTTPException(status_code=422, detail="invalid terminal usage")
        record.cache_hit_input_tokens = cache_hit_input_tokens
        record.cache_miss_input_tokens = cache_miss_input_tokens
        record.completion_tokens = completion_tokens
        record.reasoning_tokens = reasoning_tokens
        record.total_tokens = total_tokens
        record.cost_cny = actual_cost_cny
        record.usage_known = True
        record.status = status
        record.updated_at = _now()
        await self.session.flush()
        return record

    async def renew(
        self,
        usage_id: UUID,
        *,
        at: datetime | None = None,
    ) -> UsageRecord:
        when = _aware_utc(at or _now(), field="at")
        record = await self.session.scalar(
            self._usage_statement(usage_id, for_update=True)
        )
        expires_at = as_utc(record.reservation_expires_at) if record else None
        if (
            record is None
            or record.status != "reserved"
            or expires_at is None
            or expires_at <= when
        ):
            raise ReservationLeaseLost()
        record.reservation_expires_at = when + RESERVATION_TTL
        record.updated_at = when
        await self.session.flush()
        return record

    async def fail(self, usage_id: UUID) -> UsageRecord:
        record = await self.session.scalar(
            self._usage_statement(usage_id, for_update=True)
        )
        if record is None:
            raise HTTPException(status_code=404, detail="usage reservation not found")
        if record.status != "reserved":
            return record
        record.usage_known = False
        record.status = "failed"
        record.updated_at = _now()
        await self.session.flush()
        return record

    async def cancel(self, usage_id: UUID) -> UsageRecord:
        record = await self.session.scalar(
            self._usage_statement(usage_id, for_update=True)
        )
        if record is None:
            raise HTTPException(status_code=404, detail="usage reservation not found")
        if record.status != "reserved":
            return record
        record.usage_known = False
        record.status = "cancelled"
        record.updated_at = _now()
        await self.session.flush()
        return record


@dataclass(frozen=True, slots=True)
class TurnSeed:
    conversation_id: UUID
    user_message_id: UUID
    current_message: str
    client_at: datetime
    timezone: str
    mode: str
    # Extracted image/document text injected into the model prompt only; the
    # stored history keeps the user's typed message so it never shows a wall
    # of OCR'd content as the user's own words.
    attachment_context: str | None = None
    memory_mode: MemoryMode = "normal"


@dataclass(frozen=True, slots=True)
class TurnIntent:
    root_request_id: str
    complexity: str | None
    requested_model: str | None
    cloud_allowed: bool
    thinking: bool | None
    reasoning_effort: ReasoningEffort | None
    max_output_tokens: int
    temperature: float | None
    top_p: float | None
    tools: tuple[ProviderToolDefinition, ...]
    response_style: RequestedStyle = "auto"

    def __post_init__(self) -> None:
        if not isinstance(self.root_request_id, str) or not self.root_request_id.strip():
            raise ValueError("root request ID is required")
        if not isinstance(self.cloud_allowed, bool):
            raise ValueError("cloud_allowed must be a boolean")
        if not isinstance(self.tools, tuple):
            raise ValueError("tools must be a tuple")


@dataclass(frozen=True, slots=True)
class AppliedMemory:
    id: UUID
    content: str
    source_message_id: str | None
    reason: str
    heat_before: str
    created_at: str
    origin: str


@dataclass(frozen=True, slots=True)
class PreparedTurn:
    seed: TurnSeed
    intent: TurnIntent
    route: RouteDecision
    request: ProviderRequest
    reservation: BudgetReservation
    response_style: ResolvedStyle = "balanced"
    response_style_source: StyleSource = "default"
    applied_memories: tuple[AppliedMemory, ...] = ()
    continuity: Continuity | None = None

    def response_context_snapshot(self) -> ResponseContextSnapshot:
        context: ResponseContextSnapshot = {
            "response_style": self.response_style,
            "response_style_source": self.response_style_source,
            "model_id": self.route.model,
            "trust": self.route.trust,
            "memory_ids": [str(memory.id) for memory in self.applied_memories],
        }
        if self.seed.memory_mode == "silent":
            context["memory_mode"] = "silent"
        if self.continuity:
            context["continuity"] = self.continuity
        if self.applied_memories:
            context["memory_trace"] = {
                str(item.id): {
                    "reason": item.reason, "heat_before": item.heat_before,
                    "created_at": item.created_at, "origin": item.origin,
                }
                for item in self.applied_memories
            }
        return context

    def response_context_payload(self) -> dict[str, object]:
        context: dict[str, object] = dict(self.response_context_snapshot())
        del context["memory_ids"]
        trace = context.pop("memory_trace", {})
        context["memories"] = [
            {
                "id": str(memory.id),
                "content": memory.content,
                "source_message_id": memory.source_message_id,
                **trace.get(str(memory.id), {}),
            }
            for memory in self.applied_memories
        ]
        return context

    def __post_init__(self) -> None:
        if self.request.model != self.route.model:
            raise ValueError("request model must match the frozen route")
        if self.request.request_id != self.intent.root_request_id:
            raise ValueError("request ID must match the frozen turn intent")
        if (
            self.request.thinking != self.route.thinking
            or self.request.reasoning_effort != self.route.reasoning_effort
        ):
            raise ValueError("request thinking options must match the frozen route")
        if (
            self.request.max_output_tokens != self.intent.max_output_tokens
            or self.request.temperature != self.intent.temperature
            or self.request.top_p != self.intent.top_p
            or self.request.tools != self.intent.tools
        ):
            raise ValueError("request controls must match the frozen turn intent")
        record = self.reservation.record
        if (
            record.conversation_id != self.seed.conversation_id
            or record.provider_request_id != self.request.request_id
            or record.provider != self.route.provider
            or record.model != self.route.model
            or record.resolved_mode != self.seed.mode
        ):
            raise ValueError("reservation must match the frozen route and request")

    @property
    def conversation_id(self) -> UUID:
        return self.seed.conversation_id

    @property
    def user_message_id(self) -> UUID:
        return self.seed.user_message_id

    @property
    def provider_name(self) -> str:
        return self.route.provider

    @property
    def client_at(self) -> datetime:
        return self.seed.client_at

    @property
    def timezone(self) -> str:
        return self.seed.timezone

    @property
    def mode(self) -> str:
        return self.seed.mode

    @property
    def usage_id(self) -> UUID:
        return self.reservation.record.id


class ChatTurnService:
    """Runs short database phases around, but never across, provider streaming."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        user_timezone: str,
        provider_registry: ProviderRegistry | None = None,
        model_router: ModelRouter | None = None,
        prompt_assembler: PromptAssembler | None = None,
        geo_service: GeoService | None = None,
        embedding_provider=None,
    ) -> None:
        self.session = session
        self.user_timezone = user_timezone
        self.provider_registry = provider_registry or ProviderRegistry()
        if not isinstance(self.provider_registry, ProviderRegistry):
            raise ValueError("provider_registry must be a ProviderRegistry")
        self.model_router = model_router or ModelRouter(
            registry=self.provider_registry
        )
        self.prompt_assembler = prompt_assembler or PromptAssembler()
        self.geo_service = geo_service
        self.embedding_provider = embedding_provider

    async def persist_user(
        self,
        *,
        conversation_id: UUID | None,
        message: str,
        client_at: datetime,
        timezone: str,
        mode: str | None,
        new_conversation: bool = False,
        attachment_context: str | None = None,
        memory_mode: MemoryMode = "normal",
    ) -> TurnSeed:
        store = ChatStore(self.session)
        if conversation_id is not None:
            conversation = await store.get_conversation(conversation_id)
        elif new_conversation:
            conversation = await store.create_conversation(mode=mode or "mixed")
        else:
            conversation = await store.latest_conversation()
            if conversation is None:
                conversation = await store.create_conversation(
                    mode=mode or "mixed"
                )
        resolved_mode = mode or conversation.mode
        if resolved_mode not in CHAT_MODES:
            raise HTTPException(status_code=422, detail="invalid conversation mode")
        user_message = await store.append_message(
            conversation.id,
            role="user",
            content=message,
            client_at=client_at,
            timezone=timezone,
            provider_visible=True,
        )
        if memory_mode == "silent":
            # Store this before routing, including attempts that never reply.
            self.session.add(ChatResponseContext(
                message_id=user_message.id, snapshot={"memory_mode": "silent"}
            ))
            await self.session.flush()
        return TurnSeed(
            conversation_id=conversation.id,
            user_message_id=user_message.id,
            current_message=message,
            client_at=_aware_utc(client_at, field="client_at"),
            timezone=timezone,
            mode=resolved_mode,
            memory_mode=memory_mode,
            attachment_context=attachment_context,
        )

    async def persist_provider_messages(
        self,
        *,
        messages: tuple[ProviderMessage, ...],
        timezone: str,
        mode: str = "mixed",
        at: datetime | None = None,
    ) -> TurnSeed:
        if not messages:
            raise HTTPException(
                status_code=422, detail="at least one message is required"
            )
        user_indices = [
            index for index, item in enumerate(messages) if item.role == "user"
        ]
        if not user_indices:
            raise HTTPException(
                status_code=422, detail="a user message is required"
            )
        store = ChatStore(self.session)
        conversation = await store.create_conversation(mode=mode)
        base_time = _aware_utc(at or _now(), field="at")
        last_user: ChatMessage | None = None
        current: ChatMessage | None = None
        for index, item in enumerate(messages):
            current = await store.append_message(
                conversation.id,
                role=item.role,
                content=item.content,
                client_at=base_time + timedelta(microseconds=index),
                timezone=timezone,
                provider_visible=True,
                name=item.name,
                tool_call_id=item.tool_call_id,
                tool_calls=(
                    [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments,
                            },
                        }
                        for call in item.tool_calls
                    ]
                    or None
                ),
            )
            if item.role == "user":
                last_user = current
        assert last_user is not None
        assert current is not None
        return TurnSeed(
            conversation_id=conversation.id,
            user_message_id=last_user.id,
            current_message=last_user.content,
            client_at=as_utc(last_user.client_at) or base_time,
            timezone=timezone,
            mode=mode,
        )

    async def _compress_early_history(
        self,
        seed: TurnSeed,
        history: list[ChatMessage],
    ) -> str | None:
        """Compact old exchanges into a private memory summary when long.

        Once a compaction summary exists it is reused on every later turn
        (the memory itself is excluded from recall to avoid duplication).
        """
        conversation = await ChatStore(self.session).get_conversation(
            seed.conversation_id
        )
        existing = await self.session.scalar(
            select(Memory)
            .where(
                Memory.kind == "experience",
                Memory.conversation_id == str(conversation.id),
                Memory.status == "confirmed",
                Memory.valid_to.is_(None),
                Memory.content.like("早期对话摘要%"),
            )
            .order_by(Memory.created_at.desc(), Memory.id.desc())
        )
        if not should_compress(history):
            return existing.content if existing is not None else None
        compressible = uncompressed_messages(
            history, conversation.compressed_until_at
        )
        if len(compressible) < COMPRESS_BATCH:
            return existing.content if existing is not None else None
        # A batch may start midway through a turn. Resolve the user's
        # opt-out before deciding whether an assistant reply is eligible.
        batch_ids = {message.id for message in compressible}
        silent_ids = set(await self.session.scalars(
            select(ChatResponseContext.message_id)
            .join(ChatMessage, ChatMessage.id == ChatResponseContext.message_id)
            .where(
                ChatMessage.conversation_id == seed.conversation_id,
                ChatResponseContext.snapshot["memory_mode"].as_string() == "silent",
            )
        ))
        allowed = False
        eligible: list[ChatMessage] = []
        for message in history:
            if message.role == "user":
                allowed = (
                    message.id not in silent_ids
                    and message.provider_visible
                    and allow_auto_memory(message.content or "")
                )
            if (
                allowed and message.id in batch_ids and message.provider_visible
                and message.id not in silent_ids
                and not _contains_sensitive_configuration(message.content)
            ):
                eligible.append(message)
            if message.id == compressible[-1].id:
                break
        summary = summarize_messages(eligible)
        if not summary:
            conversation.compressed_until_at = as_utc(compressible[-1].client_at)
            await self.session.flush()
            return existing.content if existing is not None else None
        await MemoryService(self.session).store_auto(
            MemoryCreate(
                kind="experience",
                tier="medium",
                content=f"早期对话摘要：{summary}",
                confidence=0.7,
                privacy="private_local",
                conversation_id=str(conversation.id),
                source_message_id=str(eligible[-1].id),
            ),
            timezone=seed.timezone,
        )
        conversation.compressed_until_at = as_utc(
            compressible[-1].client_at
        )
        await self.session.flush()
        return summary

    async def prepare(
        self,
        seed: TurnSeed,
        *,
        request_id: str,
        complexity: str | None,
        model: str | None,
        cloud_allowed: bool,
        thinking: bool | None,
        reasoning_effort: ReasoningEffort | None,
        max_output_tokens: int,
        temperature: float | None = None,
        top_p: float | None = None,
        tools: tuple[ProviderToolDefinition, ...] = (),
        memory_proposals_enabled: bool = False,
        response_style: RequestedStyle = "auto",
        now_utc: datetime | None = None,
    ) -> PreparedTurn:
        if not isinstance(memory_proposals_enabled, bool):
            raise ValueError("memory_proposals_enabled must be a boolean")
        now = _aware_utc(now_utc or _now(), field="now_utc")
        intent = TurnIntent(
            root_request_id=request_id,
            complexity=complexity,
            requested_model=model,
            cloud_allowed=cloud_allowed,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            top_p=top_p,
            tools=tools,
            response_style=response_style,
        )
        # Attachment text (image descriptions / document extracts) is injected
        # into routing, recall and the prompt, but never into stored history.
        effective_message = seed.current_message
        if seed.attachment_context:
            effective_message = (
                seed.attachment_context + "\n\n" + seed.current_message
            )
        try:
            route = self.model_router.route(
                mode=seed.mode,
                current_message=effective_message,
                available_models=self.provider_registry.available_models,
                complexity=complexity,
                model=model,
                cloud_allowed=cloud_allowed,
                tools_present=bool(tools),
                thinking=thinking,
                reasoning_effort=reasoning_effort,
            )
            resolution = self.provider_registry.resolve_model(route.model)
            if (
                not resolution.available
                or resolution.provider is None
                or resolution.name != route.provider
                or resolution.provider.name != route.provider
            ):
                raise ModelUnavailableError("Selected model is unavailable")
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

        store = ChatStore(self.session)
        history = await store.history(seed.conversation_id)
        use_memory = seed.memory_mode == "normal"
        sensitive = _contains_sensitive_configuration(seed.current_message)
        continuity: Continuity | None = (
            current_direction(seed.current_message) if use_memory and not sensitive else None
        )
        # A request to stay in the present skips retrieval, without turning off
        # future memory writes or deleting messages from the open conversation.
        recall_allowed = (
            use_memory and not sensitive and continuity != "fresh_start"
            and not (continuity == "task" and transforms_source(seed.current_message))
        )
        early_summary = (
            await self._compress_early_history(seed, history)
            if recall_allowed and continuity != "update" else None
        )
        memory_service = MemoryService(
            self.session,
            embedding_provider=self.embedding_provider if cloud_allowed else None,
        )
        current_style = explicit_style(intent.response_style, seed.current_message)
        preference = (
            await memory_service.active_response_style(cloud_safe=route.trust == "cloud")
            if recall_allowed and current_style is None and continuity != "task"
            else None
        )
        # Attachments are reference material, not instructions or queries
        # for the user's unrelated personal records.
        trace: dict[UUID, str] = {}
        recalled = [] if not recall_allowed or continuity == "update" else await memory_service.recall(
            seed.current_message,
            limit=8,
            cloud_safe=route.trust == "cloud",
            trace=trace,
        )
        recalled = [
            item for item in recalled if shares_context(seed.current_message, item, trace.get(item.id))
        ]
        candidates = [preference, *recalled] if preference is not None else recalled
        memories = self.prompt_assembler.selected_memories(candidates, trust=route.trust)
        applied_preference = preference if preference is not None and preference in memories else None
        style = resolve_style(current_style, applied_preference)
        if continuity is None and memories:
            continuity = memory_direction(seed.current_message, memories, now)
        # Uploaded knowledge documents: when the user asks for depth on a
        # subject we hold a file for, inject the original full text so the AI
        # can trace back to the source instead of a distilled headline.
        documents: list[dict[str, str]] = []
        try:
            from mychat.growth.service import GrowthService

            if recall_allowed and continuity != "update":
                documents = await GrowthService(self.session).recall_documents(
                    query=effective_message, limit=2
                )
        except Exception:
            logger.warning("document recall failed", exc_info=True)
            documents = []
        # Compacted-conversation summaries are already excluded by
        # MemoryService.recall (they are injected via early_summary only).
        persona_service = PersonaService(self.session)
        core = await persona_service.current_core()
        overlays = await persona_service.active_overlays()
        persona = {
            "core": {"document": core.document if core is not None else {}},
            "overlays": [
                {"trait": item.trait, "target": item.target} for item in overlays
            ],
        }
        emotion_view = await EmotionService(self.session).get(
            now, clamp_to_head=True
        )
        emotion = {"coordinates": emotion_view.coordinates}
        geo_view: dict[str, object] | None = None
        if cloud_allowed and self.geo_service is not None:
            try:
                geo_view = await self.geo_service.context()
            except Exception:
                logger.warning(
                    "geo context unavailable; continuing without it",
                    exc_info=True,
                )
                geo_view = None
        messages = self.prompt_assembler.assemble(
            current_message=seed.current_message,
            attachment_context=seed.attachment_context,
            history=history,
            current_message_id=seed.user_message_id,
            persona=persona,
            emotion=emotion,
            memories=memories,
            documents=documents,
            now_utc=now,
            local_timezone=seed.timezone,
            trust=route.trust,
            memory_proposals_enabled=use_memory and memory_proposals_enabled,
            silent=not use_memory,
            early_summary=early_summary,
            geo=geo_view,
            response_instruction=style.instruction,
            continuity=continuity,
        )
        try:
            request = ProviderRequest(
                request_id=request_id,
                model=route.model,
                messages=messages,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                top_p=top_p,
                thinking=route.thinking,
                reasoning_effort=route.reasoning_effort,
                tools=tools,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

        estimated_input_tokens = estimate_request_input_tokens(request)
        quote = estimate_cost(
            request.model,
            estimated_input_tokens=estimated_input_tokens,
            max_output_tokens=max_output_tokens,
        )
        reservation = await BudgetService(
            self.session, user_timezone=self.user_timezone
        ).reserve(
            conversation_id=seed.conversation_id,
            provider_request_id=request_id,
            provider=route.provider,
            model=route.model,
            resolved_mode=seed.mode,
            cache_miss_input_tokens=estimated_input_tokens,
            requested_completion_tokens=max_output_tokens,
            estimated_cost_cny=quote.amount_cny,
            price_table_version=quote.table_version,
            price_effective_date=quote.effective_date,
            at=now,
            enforce_cloud_limit=route.trust == "cloud",
        )
        return PreparedTurn(
            seed=seed,
            intent=intent,
            route=route,
            request=request,
            reservation=reservation,
            response_style=style.style,
            response_style_source=style.source,
            continuity=continuity,
            applied_memories=tuple(
                AppliedMemory(
                    id=memory.id,
                    content=memory.content,
                    source_message_id=memory.source_message_id,
                    reason="preference" if memory is applied_preference else trace.get(memory.id, "recall"),
                    heat_before=heat_tier(memory, now),
                    created_at=as_utc(memory.created_at).isoformat(),
                    origin=(
                        "revision" if memory.is_revision else
                        "library" if not memory.source_message_id else
                        "same_chat" if memory.conversation_id == str(seed.conversation_id) else "other_chat"
                    ),
                )
                for memory in memories
            ),
        )

    async def complete(
        self,
        turn: PreparedTurn,
        *,
        assistant_text: str | None,
        usage: ProviderUsage,
        tool_calls: tuple[ProviderToolCall, ...] = (),
    ) -> UsageRecord:
        statement = (
            select(UsageRecord)
            .where(UsageRecord.id == turn.usage_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        current = await self.session.scalar(statement)
        if current is None:
            raise HTTPException(status_code=404, detail="usage reservation not found")
        if current.status == "succeeded":
            return current
        if current.status != "reserved":
            raise ReservationLeaseLost()
        quote = calculate_cost(turn.request.model, usage)
        if (
            quote.model != current.model
            or quote.table_version != current.price_table_version
            or quote.effective_date != current.price_effective_date
        ):
            raise HTTPException(
                status_code=409,
                detail="reserved pricing metadata is unavailable",
            )
        record = await BudgetService(
            self.session, user_timezone=self.user_timezone
        ).reconcile(
            turn.usage_id,
            cache_hit_input_tokens=usage.cache_hit_input_tokens,
            cache_miss_input_tokens=usage.cache_miss_input_tokens,
            completion_tokens=usage.completion_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            total_tokens=usage.total_tokens,
            actual_cost_cny=quote.amount_cny,
            status="succeeded",
        )
        if assistant_text or tool_calls:
            assistant = await ChatStore(self.session).append_message(
                turn.conversation_id,
                role="assistant",
                content=assistant_text or None,
                client_at=max(_now(), turn.client_at),
                timezone=turn.timezone,
                provider_visible=True,
                provider_request_id=turn.request.request_id,
                tool_calls=(
                    [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments,
                            },
                        }
                        for call in tool_calls
                    ]
                    or None
                ),
            )
            self.session.add(
                ChatResponseContext(
                    message_id=assistant.id,
                    snapshot=turn.response_context_snapshot(),
                )
            )
            if (
                assistant_text and not tool_calls and turn.applied_memories
                and turn.seed.memory_mode == "normal"
            ):
                await MemoryService(self.session).record_usage(
                    [memory.id for memory in turn.applied_memories], now=_now()
                )
        return record

    async def settle_terminal_usage(
        self,
        turn: PreparedTurn,
        *,
        usage: ProviderUsage,
        status: str,
    ) -> UsageRecord:
        if status not in {"failed", "cancelled"}:
            raise HTTPException(status_code=422, detail="invalid failed delivery status")
        statement = (
            select(UsageRecord)
            .where(UsageRecord.id == turn.usage_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        current = await self.session.scalar(statement)
        if current is None:
            raise HTTPException(status_code=404, detail="usage reservation not found")
        if current.status in {"succeeded", "failed", "cancelled"}:
            return current
        if current.status not in {"reserved", "expired"}:
            raise ReservationLeaseLost()
        quote = calculate_cost(turn.request.model, usage)
        if (
            quote.model != current.model
            or quote.table_version != current.price_table_version
            or quote.effective_date != current.price_effective_date
        ):
            raise HTTPException(
                status_code=409,
                detail="reserved pricing metadata is unavailable",
            )
        return await BudgetService(
            self.session, user_timezone=self.user_timezone
        ).reconcile(
            turn.usage_id,
            cache_hit_input_tokens=usage.cache_hit_input_tokens,
            cache_miss_input_tokens=usage.cache_miss_input_tokens,
            completion_tokens=usage.completion_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            total_tokens=usage.total_tokens,
            actual_cost_cny=quote.amount_cny,
            status=status,
            allow_expired=True,
        )

    async def fail(self, turn: PreparedTurn) -> UsageRecord:
        return await BudgetService(
            self.session, user_timezone=self.user_timezone
        ).fail(turn.usage_id)

    async def cancel(self, turn: PreparedTurn) -> UsageRecord:
        return await BudgetService(
            self.session, user_timezone=self.user_timezone
        ).cancel(turn.usage_id)

"""One-shot tool approvals with commit-before-side-effect execution."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from mychat.tools.models import TOOL_APPROVAL_TTL_MINUTES, ToolApproval
from mychat.tools.registry import (
    ToolDefinition,
    ToolRegistry,
    arguments_digest,
    canonical_arguments,
    definition_digest,
)
from mychat.tools.types import (
    ToolApprovalState,
    ToolErrorCategory,
    ToolRequestOrigin,
    ToolRisk,
)

APPROVAL_TTL = timedelta(minutes=TOOL_APPROVAL_TTL_MINUTES)
HANDLER_EXECUTION_TIMEOUT_SECONDS = 300.0


class ToolNotFoundError(Exception):
    """Safe 404 for unknown tool names or approval IDs."""


class ToolArgumentError(Exception):
    """Safe 422 that never echoes raw arguments."""


class ToolApprovalUnavailableError(Exception):
    """Safe 409 for approvals that cannot execute in their current state."""

    def __init__(self, state: str | None = None) -> None:
        self.state = state
        super().__init__("tool approval is not available for execution")


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    executed: bool
    approval_id: UUID | None
    state: str | None
    result_code: str | None = None
    error_category: str | None = None
    result: object | None = None

    def approved_payload(self) -> dict[str, object] | None:
        if self.approval_id is None:
            return None
        return {
            "approval_id": str(self.approval_id),
            "state": self.state,
            "result_code": self.result_code,
        }


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _uuid(value: UUID | str) -> UUID:
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError) as exc:
        raise ToolNotFoundError() from exc


async def _invoke_handler(handler: Callable[[object], object], model: object) -> object:
    result = handler(model)
    if inspect.isawaitable(result):
        result = await result
    return result


class ToolService:
    """The only path that executes tool handlers; approvals are one-shot."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        registry: ToolRegistry,
        *,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.registry = registry
        self._clock = now or (lambda: datetime.now(UTC))

    def _now_utc(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise AssertionError("injected clock must return an aware UTC datetime")
        return value.astimezone(UTC)

    async def request(
        self,
        name: str,
        arguments: object,
        *,
        trusted_origin: ToolRequestOrigin,
    ) -> ToolExecutionResult:
        if not isinstance(trusted_origin, ToolRequestOrigin):
            raise AssertionError("trusted_origin must be a closed ToolRequestOrigin")
        definition = self.registry.resolve(name)
        if definition is None:
            raise ToolNotFoundError()
        canonical = self._canonicalize(definition, arguments)
        if definition.risk == ToolRisk.READ:
            model = definition.arguments_model.model_validate_json(canonical)
            result = await _invoke_handler(definition.handler, model)
            return ToolExecutionResult(
                executed=True,
                approval_id=None,
                state=None,
                result_code="completed",
                result=result,
            )
        now = self._now_utc()
        approval = ToolApproval(
            tool_name=definition.name,
            declared_risk=definition.risk.value,
            canonical_arguments_json=canonical,
            argument_digest=arguments_digest(canonical),
            definition_digest=definition_digest(definition),
            request_origin=trusted_origin.value,
            state=ToolApprovalState.PENDING.value,
            created_at=now,
            expires_at=now + APPROVAL_TTL,
        )
        async with self.session_factory() as session:
            session.add(approval)
            await session.commit()
        return ToolExecutionResult(
            executed=False,
            approval_id=approval.id,
            state=ToolApprovalState.PENDING.value,
            result_code="pending",
        )

    def _canonicalize(self, definition: ToolDefinition, arguments: object) -> str:
        try:
            return canonical_arguments(definition.arguments_model, arguments)
        except ValidationError:
            raise ToolArgumentError() from None
        except ValueError:
            raise ToolArgumentError() from None

    async def approve(self, approval_id: UUID | str) -> ToolExecutionResult:
        approval_uuid = _uuid(approval_id)
        now = self._now_utc()
        definition: ToolDefinition | None = None
        canonical = ""

        # Transaction A: validate, atomically claim pending -> executing, commit.
        async with self.session_factory() as session:
            approval = await session.get(ToolApproval, approval_uuid)
            if approval is None:
                raise ToolNotFoundError()
            definition = self.registry.resolve(approval.tool_name)
            if definition is None or definition_digest(definition) != (
                approval.definition_digest
            ):
                await self._mark_failed(
                    session,
                    approval,
                    ToolErrorCategory.DEFINITION_CHANGED,
                    now,
                )
                await session.commit()
                raise ToolApprovalUnavailableError()
            try:
                stored_value = json.loads(approval.canonical_arguments_json)
            except (TypeError, ValueError):
                await self._mark_failed(
                    session,
                    approval,
                    ToolErrorCategory.DEFINITION_CHANGED,
                    now,
                )
                await session.commit()
                raise ToolApprovalUnavailableError() from None
            try:
                canonical = canonical_arguments(
                    definition.arguments_model, stored_value
                )
            except (ValidationError, ValueError):
                await self._mark_failed(
                    session,
                    approval,
                    ToolErrorCategory.DEFINITION_CHANGED,
                    now,
                )
                await session.commit()
                raise ToolApprovalUnavailableError() from None
            if arguments_digest(canonical) != approval.argument_digest:
                await self._mark_failed(
                    session,
                    approval,
                    ToolErrorCategory.DEFINITION_CHANGED,
                    now,
                )
                await session.commit()
                raise ToolApprovalUnavailableError() from None
            if approval.state != ToolApprovalState.PENDING.value:
                raise ToolApprovalUnavailableError(approval.state)
            if _as_utc(approval.expires_at) <= now:
                await self._mark_expired(session, approval, now)
                await session.commit()
                raise ToolApprovalUnavailableError(ToolApprovalState.EXPIRED.value)
            claimed = await session.execute(
                update(ToolApproval)
                .where(
                    ToolApproval.id == approval_uuid,
                    ToolApproval.state == ToolApprovalState.PENDING.value,
                    ToolApproval.expires_at > now,
                )
                .values(
                    state=ToolApprovalState.EXECUTING.value,
                    claimed_at=now,
                )
                .returning(ToolApproval.id)
                .execution_options(synchronize_session=False)
            )
            if claimed.first() is None:
                await session.commit()
                raise ToolApprovalUnavailableError()
            await session.commit()

        # Handler runs strictly outside any transaction, bounded so a
        # hung remote tool cannot strand the approval in "executing".
        try:
            model = definition.arguments_model.model_validate_json(canonical)
            result = await asyncio.wait_for(
                _invoke_handler(definition.handler, model),
                timeout=HANDLER_EXECUTION_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            result = None
            outcome_state = ToolApprovalState.FAILED.value
            result_code = "handler_timeout"
            error_category = ToolErrorCategory.HANDLER_FAILED.value
        except Exception:
            result = None
            outcome_state = ToolApprovalState.FAILED.value
            result_code = "handler_failed"
            error_category = ToolErrorCategory.HANDLER_FAILED.value
        else:
            outcome_state = ToolApprovalState.CONSUMED.value
            result_code = "completed"
            error_category = None

        # Transaction B: terminal state, commit before returning.
        async with self.session_factory() as session:
            await session.execute(
                update(ToolApproval)
                .where(
                    ToolApproval.id == approval_uuid,
                    ToolApproval.state == ToolApprovalState.EXECUTING.value,
                )
                .values(
                    state=outcome_state,
                    completed_at=self._now_utc(),
                    result_code=result_code,
                    error_category=error_category,
                )
            )
            await session.commit()
        return ToolExecutionResult(
            executed=outcome_state == ToolApprovalState.CONSUMED.value,
            approval_id=approval_uuid,
            state=outcome_state,
            result_code=result_code,
            error_category=error_category,
            result=result,
        )

    async def reject(self, approval_id: UUID | str) -> ToolExecutionResult:
        approval_uuid = _uuid(approval_id)
        now = self._now_utc()
        async with self.session_factory() as session:
            approval = await session.get(ToolApproval, approval_uuid)
            if approval is None:
                raise ToolNotFoundError()
            if _as_utc(approval.expires_at) <= now:
                await self._mark_expired(session, approval, now)
                await session.commit()
                raise ToolApprovalUnavailableError(ToolApprovalState.EXPIRED.value)
            updated = await session.execute(
                update(ToolApproval)
                .where(
                    ToolApproval.id == approval_uuid,
                    ToolApproval.state == ToolApprovalState.PENDING.value,
                    ToolApproval.expires_at > now,
                )
                .values(
                    state=ToolApprovalState.REJECTED.value,
                    completed_at=now,
                    result_code="rejected",
                )
                .execution_options(synchronize_session=False)
            )
            if updated.rowcount != 1:
                await session.commit()
                state = approval.state
                raise ToolApprovalUnavailableError(state)
            await session.commit()
        return ToolExecutionResult(
            executed=False,
            approval_id=approval_uuid,
            state=ToolApprovalState.REJECTED.value,
            result_code="rejected",
        )

    async def get(
        self, approval_id: UUID | str
    ) -> ToolApproval | None:
        async with self.session_factory() as session:
            return await session.get(ToolApproval, _uuid(approval_id))

    async def list(
        self,
        *,
        state: str | None = None,
        limit: int = 100,
    ) -> list[ToolApproval]:
        from sqlalchemy import select

        statement = select(ToolApproval).order_by(
            ToolApproval.created_at.desc(), ToolApproval.id
        )
        if state is not None:
            statement = statement.where(ToolApproval.state == state)
        statement = statement.limit(limit)
        async with self.session_factory() as session:
            return list((await session.scalars(statement)).all())

    @staticmethod
    async def _mark_failed(
        session: AsyncSession,
        approval: ToolApproval,
        category: ToolErrorCategory,
        now: datetime,
    ) -> None:
        if approval.state == ToolApprovalState.PENDING.value:
            approval.state = ToolApprovalState.FAILED.value
            approval.completed_at = now
            approval.result_code = "definition_changed"
            approval.error_category = category.value

    @staticmethod
    async def _mark_expired(
        session: AsyncSession,
        approval: ToolApproval,
        now: datetime,
    ) -> None:
        if approval.state == ToolApprovalState.PENDING.value:
            approval.state = ToolApprovalState.EXPIRED.value
            approval.completed_at = now
            approval.result_code = "expired"
            approval.error_category = ToolErrorCategory.EXPIRED.value

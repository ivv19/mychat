"""Due-poll orchestration: claim deliveries, then route tool requests."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from mychat.proactive.service import ProactiveService
from mychat.tools.service import ToolExecutionResult, ToolService
from mychat.tools.types import ToolRequestOrigin


@dataclass(frozen=True, slots=True)
class ToolRequestView:
    name: str
    arguments: object


@dataclass(frozen=True, slots=True)
class DeliveryClaim:
    delivery_id: UUID
    job_id: UUID
    title: str | None
    content: str
    local_date: date
    scheduled_at: datetime | None = None
    tool_request: ToolRequestView | None = None
    tool_execution: ToolExecutionResult | None = None


def _now_utc() -> datetime:
    return datetime.now(UTC)


class ProactiveScheduler:
    """Claims due work and routes job tool requests through ToolService."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        tool_service: ToolService | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.tool_service = tool_service
        self.service = ProactiveService(session_factory, now=now)
        self._clock = now or _now_utc

    async def due(self, at: datetime | None = None) -> list[DeliveryClaim]:
        if at is not None and (at.tzinfo is None or at.utcoffset() is None):
            raise ValueError("at must be timezone-aware")
        now = at or self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise AssertionError("clock must return aware UTC")
        deliveries = await self.service.due(now)
        claims: list[DeliveryClaim] = []
        for delivery in deliveries:
            job = await self.service.get_job(delivery.job_id)
            tool_view: ToolRequestView | None = None
            tool_execution: ToolExecutionResult | None = None
            if job.tool_request_name is not None:
                try:
                    arguments = json.loads(
                        job.tool_request_arguments_json or "{}"
                    )
                except (TypeError, ValueError):
                    arguments = {}
                tool_view = ToolRequestView(
                    name=job.tool_request_name,
                    arguments=arguments,
                )
                if self.tool_service is None:
                    # Without a wired tool service the requested tool can
                    # never run; fail closed so the claim reaches a terminal
                    # state instead of staying "claimed" forever.
                    await self.service.fail(delivery.id)
                else:
                    try:
                        tool_execution = await self.tool_service.request(
                            job.tool_request_name,
                            arguments,
                            trusted_origin=ToolRequestOrigin.PROACTIVE,
                        )
                    except Exception:
                        # Any handoff failure (unknown tool, invalid
                        # arguments, or a failing read handler) marks the
                        # delivery failed with a closed category so the
                        # claim never stays non-terminal and no raw error
                        # text enters the audit.
                        await self.service.fail(delivery.id)
            scheduled_at: datetime | None = None
            try:
                scheduled_at = datetime.fromisoformat(
                    delivery.run_key.split(':', 1)[1]
                )
            except (IndexError, ValueError):
                scheduled_at = None
            claims.append(
                DeliveryClaim(
                    delivery_id=delivery.id,
                    job_id=job.id,
                    title=job.title,
                    content=job.content,
                    local_date=delivery.local_date,
                    scheduled_at=scheduled_at,
                    tool_request=tool_view,
                    tool_execution=tool_execution,
                )
            )
        return claims

    async def ack(self, delivery_id: UUID | str) -> None:
        await self.service.ack(delivery_id)

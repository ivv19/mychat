"""Conflict-aware temporal event service."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.temporal.models import TemporalEvent
from mychat.temporal.schemas import EventCreate

EVENT_LOCK = "SELECT pg_advisory_xact_lock(hashtext(:key))"
CURRENT_STATUSES = ("accepted", "revised")


def as_utc(value: datetime | None) -> datetime | None:
    """Normalize SQLite's naive reads and all aware values to UTC."""

    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class TemporalService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    @property
    def _is_postgresql(self) -> bool:
        return bool(self.session.bind and self.session.bind.dialect.name == "postgresql")

    def _current_statement(self, key: str):
        statement = select(TemporalEvent).where(
            TemporalEvent.canonical_key == key,
            TemporalEvent.valid_to.is_(None),
            TemporalEvent.status.in_(CURRENT_STATUSES),
        )
        return statement.with_for_update() if self._is_postgresql else statement

    async def _lock_key(self, key: str) -> None:
        if self._is_postgresql:
            await self.session.execute(text(EVENT_LOCK), {"key": key})

    async def record(self, data: EventCreate) -> TemporalEvent:
        await self._lock_key(data.canonical_key)
        current = await self.session.scalar(self._current_statement(data.canonical_key))
        occurred_at = as_utc(data.occurred_at)
        assert occurred_at is not None

        if current is None:
            status, conflict_id, supersedes_id, valid_from = "accepted", None, None, occurred_at
        elif current.value == data.value:
            return current
        elif data.confidence < 0.80 or occurred_at < (as_utc(current.valid_from) or occurred_at):
            status, conflict_id, supersedes_id, valid_from = (
                "needs_clarification",
                current.id,
                None,
                occurred_at,
            )
        else:
            current.valid_to = occurred_at
            status, conflict_id, supersedes_id, valid_from = "revised", None, current.id, occurred_at

        event = TemporalEvent(
            canonical_key=data.canonical_key,
            value=data.value,
            occurred_at=occurred_at,
            timezone=data.timezone,
            confidence=data.confidence,
            status=status,
            valid_from=valid_from,
            conflicts_with_id=conflict_id,
            supersedes_id=supersedes_id,
        )
        self.session.add(event)
        await self.session.flush()
        return event

    async def current(self, key: str) -> TemporalEvent | None:
        return await self.session.scalar(
            select(TemporalEvent).where(
                TemporalEvent.canonical_key == key,
                TemporalEvent.valid_to.is_(None),
                TemporalEvent.status.in_(CURRENT_STATUSES),
            )
        )

    async def history(self, key: str) -> list[TemporalEvent]:
        return list(
            (
                await self.session.scalars(
                    select(TemporalEvent)
                    .where(TemporalEvent.canonical_key == key)
                    .order_by(TemporalEvent.occurred_at, TemporalEvent.id)
                )
            ).all()
        )

    async def accept(self, event_id: UUID) -> TemporalEvent:
        candidate_hint = await self.session.get(TemporalEvent, event_id)
        if candidate_hint is None:
            raise HTTPException(status_code=404, detail="event not found")
        await self._lock_key(candidate_hint.canonical_key)
        candidate_statement = select(TemporalEvent).where(TemporalEvent.id == event_id)
        if self._is_postgresql:
            candidate_statement = candidate_statement.with_for_update()
        candidate = await self.session.scalar(
            candidate_statement.execution_options(populate_existing=True)
        )
        if candidate is None:
            raise HTTPException(status_code=404, detail="event not found")
        current = await self.session.scalar(self._current_statement(candidate.canonical_key))
        candidate_occurred = as_utc(candidate.occurred_at)
        current_start = as_utc(current.valid_from) if current is not None else None
        if (
            candidate.status != "needs_clarification"
            or current is None
            or candidate_occurred is None
            or current_start is None
            or candidate_occurred < current_start
        ):
            raise HTTPException(status_code=409, detail="cannot accept clarification")
        current.valid_to = candidate_occurred
        await self.session.flush()
        candidate.status = "revised"
        candidate.supersedes_id = current.id
        candidate.conflicts_with_id = None
        candidate.valid_from = candidate_occurred
        await self.session.flush()
        return candidate

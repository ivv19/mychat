"""Proactive settings/job management, due claiming, and delivery ack."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from mychat.proactive.models import (
    ProactiveDelivery,
    ProactiveJob,
    ProactiveSettings,
)
from mychat.proactive.parsing import ReminderSpec
from mychat.proactive.schemas import (
    ProactiveJobCreate,
    ProactiveJobUpdate,
    ProactiveSettingsUpdate,
)

DEFAULT_QUIET_START_MINUTES = 23 * 60
DEFAULT_QUIET_END_MINUTES = 8 * 60
DEFAULT_DAILY_MAX = 3


def _now_utc() -> datetime:
    return datetime.now(UTC)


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
        raise HTTPException(status_code=404, detail="not found") from exc


def _zone(value: str) -> ZoneInfo:
    try:
        return ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="invalid timezone") from exc


def _quiet_minutes(local_minutes: int, start: int, end: int) -> bool:
    if start == end:
        return False
    if start < end:
        return start <= local_minutes < end
    return local_minutes >= start or local_minutes < end


class ProactiveService:
    """Explicit user-managed settings/jobs plus deterministic due claiming."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.session_factory = session_factory
        self._clock = now or _now_utc

    def _now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise AssertionError("injected clock must return aware UTC")
        return value.astimezone(UTC)

    async def get_settings(self) -> ProactiveSettings:
        async with self.session_factory() as session:
            settings = await session.get(ProactiveSettings, 1)
            if settings is None:
                settings = ProactiveSettings(
                    id=1,
                    enabled=False,
                    timezone="Asia/Shanghai",
                    quiet_start_minutes=DEFAULT_QUIET_START_MINUTES,
                    quiet_end_minutes=DEFAULT_QUIET_END_MINUTES,
                    daily_max=DEFAULT_DAILY_MAX,
                )
                session.add(settings)
                await session.commit()
            return settings

    async def update_settings(
        self, data: ProactiveSettingsUpdate
    ) -> ProactiveSettings:
        async with self.session_factory() as session:
            settings = await session.get(ProactiveSettings, 1)
            if settings is None:
                settings = ProactiveSettings(
                    id=1,
                    enabled=False,
                    timezone="Asia/Shanghai",
                    quiet_start_minutes=DEFAULT_QUIET_START_MINUTES,
                    quiet_end_minutes=DEFAULT_QUIET_END_MINUTES,
                    daily_max=DEFAULT_DAILY_MAX,
                )
                session.add(settings)
                await session.flush()
            assert settings is not None
            settings.enabled = data.enabled
            settings.timezone = data.timezone
            settings.quiet_start_minutes = data.quiet_start_minutes
            settings.quiet_end_minutes = data.quiet_end_minutes
            settings.daily_max = data.daily_max
            await session.commit()
            return settings

    async def create_job(self, data: ProactiveJobCreate) -> ProactiveJob:
        async with self.session_factory() as session:
            job = ProactiveJob(
                type=data.type,
                title=data.title,
                content=data.content,
                enabled=data.enabled,
                user_confirmed=False,
                confirmed_at=None,
                timezone=data.timezone,
                next_run_at=data.next_run_at,
                recurrence_seconds=data.recurrence_seconds,
                tool_request_name=(
                    data.tool_request.name if data.tool_request else None
                ),
                tool_request_arguments_json=(
                    json.dumps(
                        data.tool_request.arguments,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    if data.tool_request
                    else None
                ),
            )
            session.add(job)
            await session.commit()
            return job

    async def list_jobs(self) -> list[ProactiveJob]:
        async with self.session_factory() as session:
            return list(
                (
                    await session.scalars(
                        select(ProactiveJob).order_by(
                            ProactiveJob.next_run_at, ProactiveJob.id
                        )
                    )
                ).all()
            )

    async def get_job(self, job_id: UUID | str) -> ProactiveJob:
        async with self.session_factory() as session:
            job = await session.get(ProactiveJob, _uuid(job_id))
            if job is None:
                raise HTTPException(status_code=404, detail="job not found")
            return job

    async def update_job(
        self,
        job_id: UUID | str,
        data: ProactiveJobUpdate,
    ) -> ProactiveJob:
        async with self.session_factory() as session:
            job = await session.get(ProactiveJob, _uuid(job_id))
            if job is None:
                raise HTTPException(status_code=404, detail="job not found")
            if data.title is not None:
                job.title = data.title
            if data.content is not None:
                job.content = data.content
            if data.timezone is not None:
                job.timezone = data.timezone
            if data.next_run_at is not None:
                job.next_run_at = data.next_run_at
            if data.recurrence_seconds is not None:
                job.recurrence_seconds = data.recurrence_seconds
            if data.enabled is not None:
                job.enabled = data.enabled
            await session.commit()
            return job

    async def delete_job(self, job_id: UUID | str) -> None:
        async with self.session_factory() as session:
            job = await session.get(ProactiveJob, _uuid(job_id))
            if job is None:
                raise HTTPException(status_code=404, detail="job not found")
            await session.delete(job)
            await session.commit()

    async def create_chat_job(
        self,
        spec: ReminderSpec,
        *,
        title: str | None = None,
        content: str | None = None,
    ) -> ProactiveJob:
        """Create an auto-confirmed, enabled reminder from a chat request."""
        content = (content or spec.content).strip() or spec.content
        now = self._now()
        async with self.session_factory() as session:
            settings = await session.get(ProactiveSettings, 1)
            if settings is None:
                settings = ProactiveSettings(
                    id=1,
                    enabled=True,
                    timezone="Asia/Shanghai",
                    quiet_start_minutes=DEFAULT_QUIET_START_MINUTES,
                    quiet_end_minutes=DEFAULT_QUIET_END_MINUTES,
                    daily_max=DEFAULT_DAILY_MAX,
                )
                session.add(settings)
                await session.flush()
            elif not settings.enabled:
                settings.enabled = True
            next_run = spec.next_run_at.astimezone(UTC)
            existing = await session.scalar(
                select(ProactiveJob).where(
                    ProactiveJob.enabled.is_(True),
                    ProactiveJob.content == content,
                    ProactiveJob.next_run_at == next_run,
                )
            )
            if existing is not None:
                await session.commit()
                return existing
            job = ProactiveJob(
                type="reminder",
                title=title,
                content=content,
                enabled=True,
                user_confirmed=True,
                confirmed_at=now,
                timezone=spec.timezone,
                next_run_at=next_run,
                recurrence_seconds=spec.recurrence_seconds,
                tool_request_name=(
                    "generate_care_message" if spec.care else None
                ),
                tool_request_arguments_json=(
                    json.dumps(
                        {"context": spec.content}, ensure_ascii=False
                    )
                    if spec.care
                    else None
                ),
            )
            session.add(job)
            await session.commit()
            return job

    async def confirm_job(self, job_id: UUID | str) -> ProactiveJob:
        async with self.session_factory() as session:
            job = await session.get(ProactiveJob, _uuid(job_id))
            if job is None:
                raise HTTPException(status_code=404, detail="job not found")
            job.user_confirmed = True
            job.confirmed_at = self._now()
            await session.commit()
            return job

    async def due(self, now: datetime) -> list[ProactiveDelivery]:
        """Claim at most daily_max deliveries across all jobs for one local day."""
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        now = now.astimezone(UTC)
        async with self.session_factory() as session:
            settings = await session.get(ProactiveSettings, 1)
            if settings is None or not settings.enabled:
                return []
            jobs_query = self._due_jobs_query(now)
            dialect_name = session.get_bind().dialect.name
            jobs = (
                await session.scalars(
                    self._apply_due_locking(jobs_query, dialect_name)
                )
            ).all()
            if not jobs:
                return []
            zone = _zone(settings.timezone)
            local_time = now.astimezone(zone)
            local_minutes = local_time.hour * 60 + local_time.minute
            local_date = local_time.date()
            if _quiet_minutes(
                local_minutes,
                settings.quiet_start_minutes,
                settings.quiet_end_minutes,
            ):
                return []
            claimed: list[ProactiveDelivery] = []
            used_slots = set(
                (
                    await session.scalars(
                        select(ProactiveDelivery.daily_slot).where(
                            ProactiveDelivery.local_date == local_date,
                        )
                    )
                ).all()
            )
            for job in jobs:
                if len(used_slots) >= settings.daily_max:
                    break
                job_zone = _zone(job.timezone)
                job_local = now.astimezone(job_zone)
                job_minutes = job_local.hour * 60 + job_local.minute
                if _quiet_minutes(
                    job_minutes,
                    settings.quiet_start_minutes,
                    settings.quiet_end_minutes,
                ):
                    continue
                slot = next(
                    (
                        candidate
                        for candidate in range(1, settings.daily_max + 1)
                        if candidate not in used_slots
                    ),
                    None,
                )
                if slot is None:
                    break
                scheduled_at = _as_utc(job.next_run_at)
                run_key = f"{job.id}:{scheduled_at.isoformat()}"
                delivery = ProactiveDelivery(
                    job_id=job.id,
                    run_key=run_key,
                    local_date=job_local.date(),
                    daily_slot=slot,
                    state="claimed",
                    claimed_at=now,
                )
                session.add(delivery)
                # Compare-and-set against the aware UTC value so the guard
                # matches how next_run_at is stored; disable in-memory sync
                # because SQLite reads datetimes back as naive while the
                # bound value is aware.
                old_next = scheduled_at
                try:
                    if job.recurrence_seconds is not None:
                        new_next = scheduled_at + timedelta(
                            seconds=job.recurrence_seconds
                        )
                        await session.execute(
                            update(ProactiveJob)
                            .where(
                                ProactiveJob.id == job.id,
                                ProactiveJob.next_run_at == old_next,
                            )
                            .values(next_run_at=new_next)
                            .execution_options(synchronize_session=False)
                        )
                    else:
                        await session.execute(
                            update(ProactiveJob)
                            .where(
                                ProactiveJob.id == job.id,
                                ProactiveJob.next_run_at == old_next,
                            )
                            .values(enabled=False)
                            .execution_options(synchronize_session=False)
                        )
                    await session.commit()
                except IntegrityError:
                    # Another poll claimed this run/slot; stop this poll.
                    # Rollback expires loaded ORM objects, so exit the loop
                    # instead of touching them again. Remaining due jobs stay
                    # claimable by the next poll.
                    await session.rollback()
                    break
                used_slots.add(slot)
                claimed.append(delivery)
            return claimed

    @staticmethod
    def _due_jobs_query(now: datetime):
        return (
            select(ProactiveJob)
            .where(
                ProactiveJob.enabled.is_(True),
                ProactiveJob.user_confirmed.is_(True),
                ProactiveJob.next_run_at <= now,
            )
            .order_by(ProactiveJob.next_run_at, ProactiveJob.id)
        )

    @staticmethod
    def _apply_due_locking(query, dialect_name: str):
        if dialect_name == "postgresql":
            return query.with_for_update(skip_locked=True)
        return query

    async def ack(self, delivery_id: UUID | str) -> ProactiveDelivery:
        delivery_uuid = _uuid(delivery_id)
        async with self.session_factory() as session:
            delivery = await session.get(ProactiveDelivery, delivery_uuid)
            if delivery is None:
                raise HTTPException(
                    status_code=404, detail="delivery not found"
                )
            if delivery.state == "claimed":
                delivery.state = "delivered"
                delivery.delivered_at = self._now()
                await session.commit()
            return delivery

    async def fail(self, delivery_id: UUID | str) -> ProactiveDelivery:
        delivery_uuid = _uuid(delivery_id)
        async with self.session_factory() as session:
            delivery = await session.get(ProactiveDelivery, delivery_uuid)
            if delivery is None:
                raise HTTPException(
                    status_code=404, detail="delivery not found"
                )
            if delivery.state == "claimed":
                delivery.state = "failed"
                delivery.error_category = "handoff_failed"
                await session.commit()
            return delivery

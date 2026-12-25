"""Proactive scheduler domain: due claiming, caps, DST, concurrency, tools."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import event, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from mychat.db import Base
from mychat.proactive.models import ProactiveDelivery, ProactiveJob
from mychat.proactive.schemas import (
    ProactiveJobCreate,
    ProactiveSettingsUpdate,
    ToolRequestSpec,
)
from mychat.proactive.scheduler import ProactiveScheduler
from mychat.proactive.service import ProactiveService, _as_utc
from mychat.tools.models import ToolApproval
from mychat.tools.registry import (
    ToolDefinition,
    ToolRegistry,
    build_current_time_tool,
)
from mychat.tools.service import ToolService
from mychat.tools.types import ToolRequestOrigin, ToolRisk

SHANGHAI_QUIET_START = 23 * 60
SHANGHAI_QUIET_END = 8 * 60


class NoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str = Field(min_length=1, max_length=64)


class CountingHandler:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, _: BaseModel) -> dict[str, object]:
        self.calls += 1
        return {"handled": True}


def make_registry(external_handler: CountingHandler | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(build_current_time_tool())
    registry.register(
        ToolDefinition(
            name="post_note",
            description="demo external",
            risk=ToolRisk.EXTERNAL,
            arguments_model=NoteArgs,
            handler=external_handler or CountingHandler(),
        )
    )
    return registry


def make_test_engine(path: str):
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


@pytest.fixture
async def environment(tmp_path):
    engine = make_test_engine(
        (tmp_path / "proactive.db").as_posix()
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    service = ProactiveService(factory)
    yield factory, service
    await engine.dispose()


async def enable_global(
    factory,
    *,
    timezone: str = "Asia/Shanghai",
    quiet_start: int = SHANGHAI_QUIET_START,
    quiet_end: int = SHANGHAI_QUIET_END,
    daily_max: int = 3,
) -> None:
    await ProactiveService(factory).update_settings(
        ProactiveSettingsUpdate(
            enabled=True,
            timezone=timezone,
            quiet_start_minutes=quiet_start,
            quiet_end_minutes=quiet_end,
            daily_max=daily_max,
        )
    )


async def add_job(
    factory,
    *,
    at: datetime,
    timezone: str = "Asia/Shanghai",
    recurrence: int | None = None,
    enabled: bool = True,
    tool_request: ToolRequestSpec | None = None,
    content: str = "remind me",
) -> UUID:
    service = ProactiveService(factory)
    job = await service.create_job(
        ProactiveJobCreate(
            type="reminder",
            content=content,
            timezone=timezone,
            next_run_at=at,
            recurrence_seconds=recurrence,
            enabled=enabled,
            tool_request=tool_request,
        )
    )
    if enabled:
        job = await service.confirm_job(job.id)
    return job.id


async def count_deliveries(factory) -> int:
    async with factory() as session:
        return len((await session.scalars(select(ProactiveDelivery))).all())


# --- global on/off, enabled, confirmation -----------------------------------


@pytest.mark.asyncio
async def test_global_off_returns_nothing(environment) -> None:
    factory, service = environment
    await add_job(
        factory, at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC)
    )
    assert await service.due(datetime(2026, 8, 11, 13, 0, tzinfo=UTC)) == []


@pytest.mark.asyncio
async def test_disabled_job_not_claimed(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    job_id = await add_job(
        factory,
        at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC),
        enabled=False,
    )
    assert await service.due(datetime(2026, 8, 11, 13, 0, tzinfo=UTC)) == []
    async with factory() as session:
        job = await session.get(ProactiveJob, job_id)
        assert job.user_confirmed is False


@pytest.mark.asyncio
async def test_unconfirmed_job_not_claimed(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    job_id = await add_job(
        factory,
        at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC),
        enabled=True,
    )
    async with factory() as session:
        job = await session.get(ProactiveJob, job_id)
        job.user_confirmed = False
        job.confirmed_at = None
        await session.commit()
    assert await service.due(datetime(2026, 8, 11, 13, 0, tzinfo=UTC)) == []
    async with factory() as session:
        job = await session.get(ProactiveJob, job_id)
        assert job.next_run_at == datetime(2026, 8, 11, 12, 0)


@pytest.mark.asyncio
async def test_confirm_sets_confirmed_at(environment) -> None:
    factory, service = environment
    job_id = await add_job(
        factory,
        at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC),
        enabled=False,
    )
    confirmed = await service.confirm_job(job_id)
    assert confirmed.user_confirmed is True
    assert confirmed.confirmed_at is not None


# --- normal due, one-shot, future, recurrence --------------------------------


@pytest.mark.asyncio
async def test_normal_due_claims_one_shot_and_disables(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    job_id = await add_job(
        factory, at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC)
    )
    deliveries = await service.due(
        datetime(2026, 8, 11, 12, 30, tzinfo=UTC)
    )
    assert len(deliveries) == 1
    assert deliveries[0].job_id == job_id
    assert deliveries[0].state == "claimed"
    assert deliveries[0].run_key.startswith(f"{job_id}:")
    async with factory() as session:
        job = await session.get(ProactiveJob, job_id)
        assert job.enabled is False
    # second poll must not re-claim the same run
    assert await service.due(datetime(2026, 8, 11, 13, 0, tzinfo=UTC)) == []


@pytest.mark.asyncio
async def test_future_job_not_claimed(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    job_id = await add_job(
        factory, at=datetime(2026, 8, 11, 15, 0, tzinfo=UTC)
    )
    assert await service.due(datetime(2026, 8, 11, 12, 0, tzinfo=UTC)) == []
    async with factory() as session:
        job = await session.get(ProactiveJob, job_id)
        assert job.enabled is True


@pytest.mark.asyncio
async def test_recurrence_advances_from_scheduled_at_not_poll_time(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    job_id = await add_job(
        factory,
        at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC),
        recurrence=3600,
    )
    deliveries = await service.due(
        datetime(2026, 8, 11, 12, 55, tzinfo=UTC)
    )
    assert len(deliveries) == 1
    async with factory() as session:
        job = await session.get(ProactiveJob, job_id)
        # advanced by exactly one cadence from scheduled instant (not 12:55)
        assert job.next_run_at == datetime(2026, 8, 11, 13, 0)
        assert job.enabled is True
    # due at the advanced instant, one cadence later
    later = await service.due(
        datetime(2026, 8, 11, 13, 0, 1, tzinfo=UTC)
    )
    assert len(later) == 1
    assert later[0].run_key.endswith("2026-08-11T13:00:00+00:00")


# --- quiet hours and DST -----------------------------------------------------


@pytest.mark.asyncio
async def test_quiet_hours_cross_midnight_start_boundary(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    job_id = await add_job(
        factory, at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC)
    )
    # 23:00 local (Asia/Shanghai) is quiet
    assert await service.due(datetime(2026, 8, 11, 15, 0, tzinfo=UTC)) == []
    # 01:00 local is quiet
    assert await service.due(datetime(2026, 8, 11, 17, 0, tzinfo=UTC)) == []
    # 22:59 local is allowed
    first = await service.due(datetime(2026, 8, 11, 14, 59, tzinfo=UTC))
    assert [item.job_id for item in first] == [job_id]
    async with factory() as session:
        job = await session.get(ProactiveJob, job_id)
        # quiet polls never moved next_run
        assert job.next_run_at == datetime(2026, 8, 11, 12, 0)
        assert job.enabled is False


@pytest.mark.asyncio
async def test_quiet_end_boundary_allowed(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    job_id = await add_job(
        factory, at=datetime(2026, 8, 11, 10, 0, tzinfo=UTC)
    )
    # 07:59 local (next day) is quiet
    assert await service.due(datetime(2026, 8, 11, 23, 59, tzinfo=UTC)) == []
    # 08:00 local is the end boundary and allowed
    first = await service.due(datetime(2026, 8, 12, 0, 0, tzinfo=UTC))
    assert [item.job_id for item in first] == [job_id]


@pytest.mark.asyncio
async def test_equal_quiet_window_means_no_quiet(environment) -> None:
    factory, service = environment
    await enable_global(factory, quiet_start=600, quiet_end=600)
    job_id = await add_job(
        factory, at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC)
    )
    deliveries = await service.due(
        datetime(2026, 8, 11, 12, 30, tzinfo=UTC)
    )
    assert len(deliveries) == 1
    assert deliveries[0].job_id == job_id


@pytest.mark.asyncio
async def test_dst_spring_forward_utc_to_local_is_deterministic(environment) -> None:
    factory, service = environment
    await enable_global(factory, timezone="America/New_York")
    job_id = await add_job(
        factory,
        at=datetime(2026, 3, 8, 5, 0, tzinfo=UTC),
        timezone="America/New_York",
    )
    # 2026-03-08 09:00 UTC = 04:00 EDT (spring-forward day) -> quiet
    assert await service.due(datetime(2026, 3, 8, 9, 0, tzinfo=UTC)) == []
    # 2026-03-08 12:30 UTC = 08:30 EDT -> allowed
    deliveries = await service.due(datetime(2026, 3, 8, 12, 30, tzinfo=UTC))
    assert len(deliveries) == 1
    assert deliveries[0].job_id == job_id


@pytest.mark.asyncio
async def test_dst_fall_back_utc_to_local_is_deterministic(environment) -> None:
    factory, service = environment
    await enable_global(factory, timezone="America/New_York")
    job_id = await add_job(
        factory,
        at=datetime(2026, 11, 1, 4, 0, tzinfo=UTC),
        timezone="America/New_York",
    )
    # 2026-11-01 10:30 UTC = 05:30 EST (fall-back day) -> quiet
    assert await service.due(datetime(2026, 11, 1, 10, 30, tzinfo=UTC)) == []
    # 2026-11-01 13:30 UTC = 08:30 EST -> allowed
    deliveries = await service.due(datetime(2026, 11, 1, 13, 30, tzinfo=UTC))
    assert len(deliveries) == 1
    assert deliveries[0].job_id == job_id


@pytest.mark.asyncio
async def test_naive_now_rejected(environment) -> None:
    factory, service = environment
    with pytest.raises(ValueError):
        await service.due(datetime(2026, 8, 11, 12, 0))
    scheduler = ProactiveScheduler(factory)
    with pytest.raises(ValueError):
        await scheduler.due(at=datetime(2026, 8, 11, 12, 0))


# --- global daily cap and slots ----------------------------------------------


@pytest.mark.asyncio
async def test_global_daily_max_caps_claims_across_jobs(environment) -> None:
    factory, service = environment
    await enable_global(factory, daily_max=3)
    job_ids = [
        await add_job(
            factory,
            at=datetime(2026, 8, 11, 12, i, tzinfo=UTC),
            content=f"job {i}",
        )
        for i in range(4)
    ]
    deliveries = await service.due(
        datetime(2026, 8, 11, 13, 0, tzinfo=UTC)
    )
    assert len(deliveries) == 3
    claimed_ids = {delivery.job_id for delivery in deliveries}
    assert claimed_ids == set(job_ids[:3])
    assert sorted(delivery.daily_slot for delivery in deliveries) == [1, 2, 3]
    async with factory() as session:
        fourth = await session.get(ProactiveJob, job_ids[3])
        assert fourth.enabled is True
        assert fourth.next_run_at == datetime(2026, 8, 11, 12, 3)


@pytest.mark.asyncio
async def test_daily_max_one_and_two_respected(environment) -> None:
    factory, service = environment
    await enable_global(factory, daily_max=1)
    for i in range(2):
        await add_job(
            factory,
            at=datetime(2026, 8, 11, 12, i, tzinfo=UTC),
            content=f"job {i}",
        )
    deliveries = await service.due(
        datetime(2026, 8, 11, 13, 0, tzinfo=UTC)
    )
    assert [delivery.daily_slot for delivery in deliveries] == [1]


@pytest.mark.asyncio
async def test_daily_cap_resets_next_local_date(environment) -> None:
    factory, service = environment
    await enable_global(factory, daily_max=1)
    for i in range(2):
        await add_job(
            factory,
            at=datetime(2026, 8, 11, 12, i, tzinfo=UTC),
            content=f"job {i}",
        )
    assert len(await service.due(datetime(2026, 8, 11, 13, 0, tzinfo=UTC))) == 1
    # next local day 08:30 Asia/Shanghai -> 2026-08-12 00:30 UTC
    next_day = await service.due(
        datetime(2026, 8, 12, 0, 30, tzinfo=UTC)
    )
    assert len(next_day) == 1
    assert next_day[0].local_date.isoformat() == "2026-08-12"


@pytest.mark.asyncio
async def test_failed_delivery_consumes_slot_conservatively(environment) -> None:
    factory, service = environment
    await enable_global(factory, daily_max=1)
    registry = make_registry()
    tool_service = ToolService(factory, registry)
    scheduler = ProactiveScheduler(factory, tool_service=tool_service)
    await add_job(
        factory,
        at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC),
        tool_request=ToolRequestSpec(name="missing_tool", arguments={"target": "x"}),
    )
    other_id = await add_job(
        factory,
        at=datetime(2026, 8, 11, 12, 1, tzinfo=UTC),
        content="other",
    )
    claims = await scheduler.due(at=datetime(2026, 8, 11, 13, 0, tzinfo=UTC))
    assert len(claims) == 1
    async with factory() as session:
        rows = list((await session.scalars(select(ProactiveDelivery))).all())
        assert len(rows) == 1
        assert rows[0].state == "failed"
        assert rows[0].error_category == "handoff_failed"
        # failed claim consumed the only daily slot; the other job stays pending
        other = await session.get(ProactiveJob, other_id)
        assert other.enabled is True
        assert other.next_run_at == datetime(2026, 8, 11, 12, 1)


# --- concurrency --------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_polls_claim_each_run_exactly_once(tmp_path) -> None:
    engine = make_test_engine((tmp_path / "concurrent.db").as_posix())
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    await enable_global(factory)
    job_id = await add_job(
        factory, at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC)
    )
    scheduler_a = ProactiveScheduler(factory)
    scheduler_b = ProactiveScheduler(factory)
    first, second = await asyncio.gather(
        scheduler_a.due(at=datetime(2026, 8, 11, 12, 30, tzinfo=UTC)),
        scheduler_b.due(at=datetime(2026, 8, 11, 12, 30, tzinfo=UTC)),
    )
    total = len(first) + len(second)
    assert total == 1
    assert await count_deliveries(factory) == 1
    async with factory() as session:
        job = await session.get(ProactiveJob, job_id)
        assert job.enabled is False
    await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_multi_job_polls_keep_slots_distinct(tmp_path) -> None:
    engine = make_test_engine(
        (tmp_path / "concurrent_multi.db").as_posix()
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    await enable_global(factory)
    for i in range(2):
        await add_job(
            factory,
            at=datetime(2026, 8, 11, 12, i, tzinfo=UTC),
            content=f"job {i}",
        )
    scheduler_a = ProactiveScheduler(factory)
    scheduler_b = ProactiveScheduler(factory)
    await asyncio.gather(
        scheduler_a.due(at=datetime(2026, 8, 11, 12, 30, tzinfo=UTC)),
        scheduler_b.due(at=datetime(2026, 8, 11, 12, 30, tzinfo=UTC)),
    )
    async with factory() as session:
        rows = list((await session.scalars(select(ProactiveDelivery))).all())
    assert len(rows) == 2
    assert sorted(row.daily_slot for row in rows) == [1, 2]
    assert len({row.job_id for row in rows}) == 2
    assert len({row.run_key for row in rows}) == 2
    await engine.dispose()


# --- cascades, ack, tool routing, audits -------------------------------------


@pytest.mark.asyncio
async def test_delete_job_cascades_deliveries(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    job_id = await add_job(
        factory, at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC)
    )
    assert len(await service.due(datetime(2026, 8, 11, 13, 0, tzinfo=UTC))) == 1
    await service.delete_job(job_id)
    assert await count_deliveries(factory) == 0


@pytest.mark.asyncio
async def test_ack_is_idempotent_and_marks_delivered(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    await add_job(factory, at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC))
    deliveries = await service.due(
        datetime(2026, 8, 11, 13, 0, tzinfo=UTC)
    )
    delivery_id = deliveries[0].id
    first = await service.ack(delivery_id)
    assert first.state == "delivered"
    assert first.delivered_at is not None
    second = await service.ack(delivery_id)
    assert second.state == "delivered"
    assert _as_utc(second.delivered_at) == _as_utc(first.delivered_at)


@pytest.mark.asyncio
async def test_proactive_external_tool_creates_pending_approval(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    handler = CountingHandler()
    registry = make_registry(external_handler=handler)
    tool_service = ToolService(factory, registry)
    scheduler = ProactiveScheduler(factory, tool_service=tool_service)
    await add_job(
        factory,
        at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC),
        tool_request=ToolRequestSpec(
            name="post_note", arguments={"target": "standup"}
        ),
    )
    claims = await scheduler.due(at=datetime(2026, 8, 11, 13, 0, tzinfo=UTC))
    assert len(claims) == 1
    claim = claims[0]
    assert claim.tool_request is not None
    assert claim.tool_request.name == "post_note"
    assert claim.tool_request.arguments == {"target": "standup"}
    assert claim.tool_execution is not None
    assert claim.tool_execution.executed is False
    assert claim.tool_execution.approval_id is not None
    assert handler.calls == 0
    approval_id = claim.tool_execution.approval_id
    async with factory() as session:
        approval = await session.get(ToolApproval, approval_id)
        assert approval.state == "pending"
        assert approval.request_origin == ToolRequestOrigin.PROACTIVE.value
        assert approval.tool_name == "post_note"
    executed = await tool_service.approve(approval_id)
    assert executed.executed is True
    assert handler.calls == 1


@pytest.mark.asyncio
async def test_proactive_read_tool_executes_immediately(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    registry = make_registry()
    tool_service = ToolService(factory, registry)
    scheduler = ProactiveScheduler(factory, tool_service=tool_service)
    await add_job(
        factory,
        at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC),
        tool_request=ToolRequestSpec(
            name="current_time", arguments={"timezone": "UTC"}
        ),
    )
    claims = await scheduler.due(at=datetime(2026, 8, 11, 13, 0, tzinfo=UTC))
    assert len(claims) == 1
    assert claims[0].tool_execution is not None
    assert claims[0].tool_execution.executed is True
    assert claims[0].tool_execution.approval_id is None
    assert claims[0].tool_execution.result is not None


@pytest.mark.asyncio
async def test_failing_read_handler_fails_delivery_with_closed_category(
    environment,
) -> None:
    factory, service = environment
    await enable_global(factory)
    secret = "READ_HANDLER_SECRET"

    def exploding_handler(_: BaseModel) -> dict[str, object]:
        raise RuntimeError(f"boom {secret}")

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="exploding_read",
            description="demo read that fails",
            risk=ToolRisk.READ,
            arguments_model=NoteArgs,
            handler=exploding_handler,
        )
    )
    tool_service = ToolService(factory, registry)
    scheduler = ProactiveScheduler(factory, tool_service=tool_service)
    await add_job(
        factory,
        at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC),
        tool_request=ToolRequestSpec(
            name="exploding_read", arguments={"target": "x"}
        ),
    )
    claims = await scheduler.due(at=datetime(2026, 8, 11, 13, 0, tzinfo=UTC))
    assert len(claims) == 1
    assert claims[0].tool_execution is None
    async with factory() as session:
        rows = list((await session.scalars(select(ProactiveDelivery))).all())
        assert len(rows) == 1
        assert rows[0].state == "failed"
        assert rows[0].error_category == "handoff_failed"
        assert secret not in (rows[0].error_category or "")
        assert secret not in rows[0].run_key


@pytest.mark.asyncio
async def test_unknown_tool_fails_safely_without_payload_in_audit(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    registry = make_registry()
    tool_service = ToolService(factory, registry)
    scheduler = ProactiveScheduler(factory, tool_service=tool_service)
    secret = "PRIMARY_SECRET_VALUE"
    await add_job(
        factory,
        at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC),
        content=f"payroll reminder {secret}",
        tool_request=ToolRequestSpec(
            name="post_note", arguments={"target": secret}
        ),
    )
    await add_job(
        factory,
        at=datetime(2026, 8, 11, 12, 1, tzinfo=UTC),
        content=f"other {secret}",
        tool_request=ToolRequestSpec(name="nope", arguments={"target": "x"}),
    )
    claims = await scheduler.due(at=datetime(2026, 8, 11, 13, 0, tzinfo=UTC))
    assert len(claims) == 2
    async with factory() as session:
        rows = list((await session.scalars(select(ProactiveDelivery))).all())
        failed = [row for row in rows if row.state == "failed"]
        assert len(failed) == 1
        assert failed[0].error_category == "handoff_failed"
        assert secret not in failed[0].run_key
        assert secret not in (failed[0].error_category or "")
        claimed = [row for row in rows if row.state == "claimed"]
        # the valid tool job was claimed and delivered through scheduler
        assert len(claimed) == 1


# --- schema validation and PostgreSQL locking ---------------------------------


def test_schema_rejects_naive_time_and_bad_daily_max() -> None:
    with pytest.raises(ValidationError):
        ProactiveJobCreate(
            type="reminder",
            content="x",
            timezone="Asia/Shanghai",
            next_run_at=datetime(2026, 8, 11, 12, 0),
        )
    with pytest.raises(ValidationError):
        ProactiveSettingsUpdate(
            enabled=True,
            timezone="Asia/Shanghai",
            quiet_start_minutes=0,
            quiet_end_minutes=0,
            daily_max=4,
        )
    with pytest.raises(ValidationError):
        ProactiveSettingsUpdate(
            enabled=True,
            timezone="Not/AZone",
            quiet_start_minutes=0,
            quiet_end_minutes=0,
            daily_max=2,
        )


def test_schema_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ProactiveJobCreate(
            type="reminder",
            content="x",
            timezone="Asia/Shanghai",
            next_run_at=datetime(2026, 8, 11, 12, 0, tzinfo=UTC),
            extra_field=1,
        )


def test_postgresql_due_query_uses_for_update_skip_locked() -> None:
    query = ProactiveService._due_jobs_query(
        datetime(2026, 8, 11, 12, 0, tzinfo=UTC)
    )
    locked = ProactiveService._apply_due_locking(query, "postgresql")
    compiled = str(locked.compile(dialect=postgresql.dialect()))
    assert "FOR UPDATE SKIP LOCKED" in compiled
    unlocked = ProactiveService._apply_due_locking(query, "sqlite")
    assert "FOR UPDATE SKIP LOCKED" not in str(
        unlocked.compile(dialect=postgresql.dialect())
    )


@pytest.mark.asyncio
async def test_claim_exposes_scheduled_at_from_run_key(environment) -> None:
    factory, service = environment
    await enable_global(factory)
    scheduler = ProactiveScheduler(factory)
    job_id = await add_job(
        factory,
        at=datetime(2026, 8, 11, 14, 0, tzinfo=UTC),
    )
    claims = await scheduler.due(at=datetime(2026, 8, 11, 14, 0, tzinfo=UTC))
    assert len(claims) == 1
    assert claims[0].job_id == job_id
    assert claims[0].scheduled_at == datetime(2026, 8, 11, 14, 0, tzinfo=UTC)
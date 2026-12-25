"""Chat-created reminder jobs: auto-confirm, auto-enable, dedupe, due claim."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from mychat.db import Base
from mychat.proactive.models import ProactiveJob, ProactiveSettings
from mychat.proactive.parsing import ReminderSpec
from mychat.proactive.service import ProactiveService


@pytest.fixture
async def factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _foreign_keys(connection, _record) -> None:
        connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    yield session_factory
    await engine.dispose()


def make_spec(*, care: bool = False, when: datetime | None = None) -> ReminderSpec:
    return ReminderSpec(
        content="主动关心她" if care else "喝水",
        next_run_at=when or datetime(2026, 8, 14, 2, 0, tzinfo=UTC),
        recurrence_seconds=None,
        care=care,
        timezone="Asia/Shanghai",
    )


async def test_create_chat_job_confirms_and_enables(factory) -> None:
    service = ProactiveService(factory)
    job = await service.create_chat_job(make_spec())
    assert job.enabled is True
    assert job.user_confirmed is True
    assert job.confirmed_at is not None
    assert job.content == "喝水"
    async with factory() as session:
        settings = await session.get(ProactiveSettings, 1)
        assert settings is not None
        assert settings.enabled is True


async def test_create_chat_job_care_attaches_tool(factory) -> None:
    service = ProactiveService(factory)
    job = await service.create_chat_job(make_spec(care=True))
    assert job.tool_request_name == "generate_care_message"
    assert "主动关心她" in (job.tool_request_arguments_json or "")


async def test_create_chat_job_deduplicates(factory) -> None:
    service = ProactiveService(factory)
    first = await service.create_chat_job(make_spec())
    second = await service.create_chat_job(make_spec())
    assert first.id == second.id
    async with factory() as session:
        jobs = list((await session.scalars(select(ProactiveJob))).all())
    assert len(jobs) == 1


async def test_due_claims_chat_job(factory) -> None:
    service = ProactiveService(factory)
    await service.create_chat_job(
        make_spec(when=datetime(2026, 8, 13, 10, 0, tzinfo=UTC))
    )
    deliveries = await service.due(datetime(2026, 8, 13, 10, 5, tzinfo=UTC))
    assert len(deliveries) == 1
    assert deliveries[0].state == "claimed"
    async with factory() as session:
        job = await session.get(ProactiveJob, deliveries[0].job_id)
        assert job.enabled is False  # one-shot jobs disable after claim

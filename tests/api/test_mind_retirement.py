from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import select

from mychat.app import create_app
from mychat.db import Base
from mychat.memory.models import Memory
from mychat.memory.retention import archive_expired_memories
from mychat.mind.models import MindEvent, MindSettings
from mychat.proactive.parsing import ReminderSpec


@pytest.mark.asyncio
async def test_retired_routes_preserve_existing_records_and_care_reminders(test_settings, tmp_path):
    settings = test_settings.model_copy(
        update={"database_url": f"sqlite+aiosqlite:///{(tmp_path / 'existing.db').as_posix()}"}
    )
    app = create_app(settings)
    database = app.state.database
    async with database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with database.session() as session:
        session.add(MindSettings(id=1, active_push_enabled=True))
        session.add(MindEvent(kind="proactive_message", content="historical record"))
        await session.commit()

    now = datetime.now(UTC).replace(hour=4, minute=0, second=0, microsecond=0)
    await app.state.proactive_service.create_chat_job(
        ReminderSpec(
            content="scheduled care", next_run_at=now, recurrence_seconds=None,
            timezone="Asia/Shanghai", care=True,
        ),
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (await client.get("/v1/mind/state")).status_code == 404
            assert (await client.get("/v1/mind/events/unread")).status_code == 404
            assert (await client.post("/v1/mind/tick")).status_code == 404

        claims = await app.state.proactive_scheduler.due(now + timedelta(seconds=1))
        assert len(claims) == 1
        execution = claims[0].tool_execution
        assert execution is not None and execution.executed
        assert execution.result["message"]

        async with database.session() as session:
            events = (await session.scalars(select(MindEvent))).all()
            assert [event.content for event in events] == ["historical record"]


@pytest.mark.asyncio
async def test_memory_retention_keeps_legacy_preferences(session):
    now = datetime(2026, 8, 15, tzinfo=UTC)
    session.add(MindSettings(id=1, short_tier_ttl_days=3, medium_tier_ttl_days=20))
    cases = [
        ("short", 4, None, "confirmed", "archived"),
        ("short", 4, 1, "confirmed", "confirmed"),
        ("medium", 21, None, "confirmed", "archived"),
        ("medium", 19, None, "confirmed", "confirmed"),
        ("long", 100, None, "confirmed", "confirmed"),
        ("short", 20, None, "proposed", "proposed"),
    ]
    for index, (tier, days, valid_days, status, _) in enumerate(cases):
        session.add(
            Memory(
                kind="fact", tier=tier, content=str(index), normalized_content=str(index),
                status=status, created_at=now - timedelta(days=days),
                valid_from=now - timedelta(days=valid_days) if valid_days else None,
            )
        )
    await session.flush()
    await archive_expired_memories(session, now=now)

    rows = (await session.scalars(select(Memory).order_by(Memory.content))).all()
    assert [row.status for row in rows] == [case[-1] for case in cases]

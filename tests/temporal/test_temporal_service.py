from datetime import UTC, datetime, timedelta

import pytest
from fastapi import HTTPException
from sqlalchemy.dialects import postgresql

from mychat.temporal.models import TemporalEvent
from mychat.temporal.schemas import EventCreate
from mychat.temporal.service import EVENT_LOCK, TemporalService


def event(value, when, confidence=1.0):
    return EventCreate(canonical_key="home", value=value, occurred_at=when, timezone="UTC", confidence=confidence)


def test_event_input_rejects_blank_key_and_normalizes_to_utc():
    with pytest.raises(ValueError):
        EventCreate(canonical_key="   ", value="x", occurred_at=datetime(2026, 1, 1, tzinfo=UTC), timezone="UTC")
    payload = EventCreate(canonical_key="home", value="x", occurred_at=datetime(2026, 1, 1, 2, tzinfo=datetime.strptime("+0200", "%z").tzinfo), timezone="UTC")
    assert payload.occurred_at == datetime(2026, 1, 1, tzinfo=UTC)


@pytest.mark.asyncio
async def test_temporal_revision_clarification_and_acceptance(session):
    service = TemporalService(session)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    original = await service.record(event("a", start))
    assert (await service.record(event("a", start + timedelta(days=1)))).id == original.id
    candidate = await service.record(event("b", start + timedelta(days=1), .5))
    assert candidate.status == "needs_clarification"
    promoted = await service.accept(candidate.id)
    assert promoted.status == "revised" and original.valid_to is not None


@pytest.mark.asyncio
async def test_old_event_cannot_be_silently_promoted(session):
    service = TemporalService(session)
    current = await service.record(event("a", datetime(2026, 2, 1, tzinfo=UTC)))
    old = await service.record(event("b", datetime(2026, 1, 1, tzinfo=UTC)))
    assert old.conflicts_with_id == current.id
    with pytest.raises(HTTPException, match="cannot accept"):
        await service.accept(old.id)


@pytest.mark.asyncio
async def test_temporal_self_references_are_cleared_when_source_is_deleted(session):
    service = TemporalService(session)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    original = await service.record(event("a", start))
    candidate = await service.record(event("b", start + timedelta(days=1), .5))
    assert candidate.conflicts_with_id == original.id

    await session.delete(original)
    await session.flush()
    await session.refresh(candidate)
    assert candidate.conflicts_with_id is None


def test_event_input_and_postgres_lock_contract():
    with pytest.raises(ValueError):
        event("x", datetime(2026, 1, 1))
    assert "pg_advisory_xact_lock" in EVENT_LOCK
    from mychat.temporal.models import TemporalEvent
    assert "FOR UPDATE" in str(TemporalEvent.__table__.select().with_for_update().compile(dialect=postgresql.dialect()))


def test_temporal_active_index_is_declared():
    assert any(index.name == "ix_current_temporal_event" for index in TemporalEvent.__table__.indexes)

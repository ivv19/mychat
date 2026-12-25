from __future__ import annotations

from datetime import UTC, datetime, timedelta
import inspect
import math
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.emotion.models import EmotionBaseline, EmotionSnapshot
from mychat.emotion.ports import EmotionMemoryPort
from mychat.emotion.schemas import EmotionApplyInput, EmotionDeltaInput
from mychat.emotion.service import (
    COORDINATE_BOUNDS,
    DEFAULT_BASELINE,
    DEFAULT_HALF_LIFE_SECONDS,
    EMOTION_ADVISORY_LOCK,
    EmotionService,
    as_utc,
)


def assert_http_error(error: pytest.ExceptionInfo[HTTPException], status: int) -> None:
    assert error.value.status_code == status


def baseline_row(*, half_life: float = 10.0) -> EmotionBaseline:
    return EmotionBaseline(
        id=1,
        valence=0.2,
        arousal=0.3,
        trust=0.4,
        intimacy=0.5,
        concern=0.6,
        curiosity=0.3,
        fear=0.2,
        valence_half_life_seconds=half_life,
        arousal_half_life_seconds=half_life,
        trust_half_life_seconds=half_life,
        intimacy_half_life_seconds=half_life,
        concern_half_life_seconds=half_life,
        curiosity_half_life_seconds=half_life,
        fear_half_life_seconds=half_life,
    )


def snapshot_row(at: datetime) -> EmotionSnapshot:
    return EmotionSnapshot(
        valence=1.0,
        arousal=0.9,
        trust=0.8,
        intimacy=0.7,
        concern=0.6,
        curiosity=0.5,
        fear=0.4,
        trigger_ref="event-1",
        occurred_at=at,
    )


def test_emotion_schema_rejects_naive_time_bad_trigger_and_unknown_delta() -> None:
    with pytest.raises(ValueError):
        EmotionApplyInput(
            deltas=EmotionDeltaInput(valence=0.1),
            trigger_ref="event-1",
            at=datetime(2026, 1, 1),
        )
    with pytest.raises(ValueError):
        EmotionApplyInput(
            deltas=EmotionDeltaInput(valence=0.1),
            trigger_ref="   ",
            at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    with pytest.raises(ValueError):
        EmotionApplyInput.model_validate(
            {
                "deltas": {"persona": 1},
                "trigger_ref": "event-1",
                "at": "2026-01-01T00:00:00Z",
            }
        )
    with pytest.raises(ValueError):
        EmotionDeltaInput(valence=math.inf)


@pytest.mark.asyncio
async def test_apply_clamps_each_delta_and_final_coordinate_bounds(session) -> None:
    service = EmotionService(session)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    first = await service.apply(
        {
            "valence": 1.0,
            "arousal": -1.0,
            "trust": 1.0,
            "intimacy": 1.0,
            "concern": 1.0,
        },
        trigger_ref=" event-1 ",
        at=start,
    )
    assert first.trigger_ref == "event-1"
    assert first.valence == pytest.approx(DEFAULT_BASELINE["valence"] + 0.22)
    assert first.arousal == pytest.approx(
        max(0.0, DEFAULT_BASELINE["arousal"] - 0.22)
    )
    assert first.trust == pytest.approx(DEFAULT_BASELINE["trust"] + 0.22)

    latest = first
    for index in range(10):
        latest = await service.apply(
            {"valence": 100, "trust": 100, "concern": -100},
            trigger_ref=f"event-{index + 2}",
            at=start,
        )
    assert latest.valence == 1.0
    assert latest.trust == 1.0
    assert latest.concern == 0.0
    for name, (lower, upper) in COORDINATE_BOUNDS.items():
        assert lower <= getattr(latest, name) <= upper


@pytest.mark.asyncio
async def test_apply_rejects_invalid_coordinate_time_and_trigger(session) -> None:
    service = EmotionService(session)
    aware = datetime(2026, 1, 1, tzinfo=UTC)

    with pytest.raises(HTTPException) as unknown:
        await service.apply(
            {"persona": 1}, trigger_ref="event-1", at=aware
        )
    assert_http_error(unknown, 422)
    with pytest.raises(HTTPException) as naive:
        await service.apply(
            {"valence": 0.1},
            trigger_ref="event-1",
            at=datetime(2026, 1, 1),
        )
    assert_http_error(naive, 422)
    with pytest.raises(HTTPException) as blank:
        await service.apply({"valence": 0.1}, trigger_ref=" ", at=aware)
    assert_http_error(blank, 422)
    with pytest.raises(HTTPException) as long_ref:
        await service.apply(
            {"valence": 0.1}, trigger_ref="x" * 256, at=aware
        )
    assert_http_error(long_ref, 422)


@pytest.mark.asyncio
async def test_get_applies_exact_per_coordinate_half_life_decay(session) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    session.add(baseline_row(half_life=10.0))
    session.add(snapshot_row(start))
    await session.flush()
    session.expire_all()

    view = await EmotionService(session).get(start + timedelta(seconds=10))
    assert view.valence == pytest.approx(0.6)
    assert view.arousal == pytest.approx(0.6)
    assert view.trust == pytest.approx(0.6)
    assert view.intimacy == pytest.approx(0.6)
    assert view.concern == pytest.approx(0.6)
    assert view.trigger_ref == "event-1"
    assert view.occurred_at == start
    assert view.decayed_at == start + timedelta(seconds=10)


@pytest.mark.asyncio
async def test_later_apply_decays_previous_state_before_adding_delta(session) -> None:
    service = EmotionService(session)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    await service.apply(
        {"valence": 0.15}, trigger_ref="event-1", at=start
    )

    later = await service.apply(
        {"valence": 0.10},
        trigger_ref="event-2",
        at=start + timedelta(seconds=DEFAULT_HALF_LIFE_SECONDS["valence"]),
    )

    expected = DEFAULT_BASELINE["valence"] + 0.15
    expected = DEFAULT_BASELINE["valence"] + (
        expected - DEFAULT_BASELINE["valence"]
    ) * 0.5 + 0.10
    assert later.valence == pytest.approx(expected)


@pytest.mark.asyncio
async def test_get_is_read_only_even_when_baseline_was_not_seeded(session) -> None:
    service = EmotionService(session)
    at = datetime(2026, 1, 1, tzinfo=UTC)
    before_baselines = await session.scalar(
        select(func.count()).select_from(EmotionBaseline)
    )
    before_snapshots = await session.scalar(
        select(func.count()).select_from(EmotionSnapshot)
    )

    view = await service.get(at)

    after_baselines = await session.scalar(
        select(func.count()).select_from(EmotionBaseline)
    )
    after_snapshots = await session.scalar(
        select(func.count()).select_from(EmotionSnapshot)
    )
    assert before_baselines == after_baselines == 0
    assert before_snapshots == after_snapshots == 0
    assert view.coordinates == DEFAULT_BASELINE
    assert view.snapshot_id is None


@pytest.mark.asyncio
async def test_reset_appends_baseline_without_deleting_snapshot_history(session) -> None:
    service = EmotionService(session)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    changed = await service.apply(
        {"valence": 0.15, "arousal": 0.15},
        trigger_ref="event-1",
        at=start,
    )
    reset = await service.reset(
        trigger_ref="reset-1", at=start + timedelta(seconds=1)
    )
    history = await service.history()

    assert [item.id for item in history] == [changed.id, reset.id]
    assert reset.trigger_ref == "reset-1"
    for name, baseline in DEFAULT_BASELINE.items():
        assert getattr(reset, name) == baseline


@pytest.mark.asyncio
async def test_get_apply_and_reset_reject_backward_time_after_sqlite_round_trip(
    session,
) -> None:
    service = EmotionService(session)
    start = datetime(2026, 1, 2, tzinfo=UTC)
    await service.apply(
        {"valence": 0.1}, trigger_ref="event-1", at=start
    )
    await session.commit()
    session.expire_all()
    backwards = start - timedelta(microseconds=1)

    with pytest.raises(HTTPException) as get_error:
        await service.get(backwards)
    assert_http_error(get_error, 409)
    with pytest.raises(HTTPException) as apply_error:
        await service.apply(
            {"valence": 0.1}, trigger_ref="event-2", at=backwards
        )
    assert_http_error(apply_error, 409)
    with pytest.raises(HTTPException) as reset_error:
        await service.reset(trigger_ref="reset-1", at=backwards)
    assert_http_error(reset_error, 409)

    current = await service.get(start)
    assert as_utc(current.occurred_at) == start


@pytest.mark.asyncio
async def test_get_clamp_to_head_reads_head_instead_of_409(session) -> None:
    service = EmotionService(session)
    start = datetime(2026, 1, 2, tzinfo=UTC)
    head = await service.apply(
        {"valence": 0.1}, trigger_ref="event-1", at=start
    )
    await session.commit()
    session.expire_all()
    backwards = start - timedelta(seconds=10)

    with pytest.raises(HTTPException) as strict_error:
        await service.get(backwards)
    assert_http_error(strict_error, 409)

    clamped = await service.get(backwards, clamp_to_head=True)
    assert clamped.snapshot_id == head.id
    assert clamped.decayed_at == as_utc(head.occurred_at)
    assert clamped.valence == head.valence


def test_emotion_memory_port_exposes_only_projection_safe_data() -> None:
    public_methods = {
        name
        for name, member in inspect.getmembers(
            EmotionMemoryPort, predicate=inspect.isfunction
        )
        if not name.startswith("_")
    }
    assert public_methods == {"record_emotion"}
    signature = inspect.signature(EmotionMemoryPort.record_emotion)
    assert set(signature.parameters) == {
        "self",
        "event_ref",
        "coordinates",
        "occurred_at",
    }
    rendered = str(signature).casefold()
    for forbidden in (
        "persona",
        "memory_text",
        "canonical",
        "tool",
        "approval",
        "filesystem",
        "user_message",
    ):
        assert forbidden not in rendered


def test_emotion_postgresql_serialization_contract() -> None:
    assert "pg_advisory_xact_lock" in EMOTION_ADVISORY_LOCK
    compiled = str(
        select(EmotionSnapshot)
        .with_for_update()
        .compile(dialect=postgresql.dialect())
    )
    assert "FOR UPDATE" in compiled

    bound = SimpleNamespace(dialect=postgresql.dialect())
    service = EmotionService(
        cast(AsyncSession, SimpleNamespace(bind=bound))
    )
    assert "FOR UPDATE" in str(
        service._latest_statement(for_update=True).compile(
            dialect=postgresql.dialect()
        )
    )
    assert "FOR UPDATE" in str(
        service._baseline_statement(for_update=True).compile(
            dialect=postgresql.dialect()
        )
    )


@pytest.mark.asyncio
async def test_emotion_mutations_call_production_head_lock(session) -> None:
    service = EmotionService(session)
    head_lock = AsyncMock(wraps=service._lock_head)
    service._lock_head = head_lock
    start = datetime(2026, 1, 1, tzinfo=UTC)

    await service.apply(
        {"valence": 0.1}, trigger_ref="event-1", at=start
    )
    await service.reset(
        trigger_ref="reset-1", at=start + timedelta(seconds=1)
    )

    assert head_lock.await_count == 2


@pytest.mark.asyncio
async def test_emotion_postgresql_lock_helper_executes_advisory_sql() -> None:
    class RecordingSession:
        bind = SimpleNamespace(dialect=postgresql.dialect())

        def __init__(self) -> None:
            self.calls: list[tuple[object, dict[str, str]]] = []

        async def execute(self, statement, parameters):
            self.calls.append((statement, parameters))

    recording = RecordingSession()
    service = EmotionService(cast(AsyncSession, recording))

    await service._lock_head()

    assert len(recording.calls) == 1
    statement, parameters = recording.calls[0]
    assert "pg_advisory_xact_lock" in str(statement)
    assert parameters == {"key": "emotion:head"}

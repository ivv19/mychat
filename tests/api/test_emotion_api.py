from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx
from fastapi import HTTPException
import pytest
from sqlalchemy import func, select

from mychat.app import create_app
from mychat.config import Settings
from mychat.emotion.models import EmotionSnapshot
from mychat.emotion.service import (
    DEFAULT_BASELINE,
    DEFAULT_HALF_LIFE_SECONDS,
    EmotionService,
)
from mychat.models import Base


@pytest.fixture
async def emotion_client() -> AsyncIterator[tuple[httpx.AsyncClient, object]]:
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            _env_file=None,
        )
    )
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client, app
    await app.state.database.dispose()


@pytest.mark.asyncio
async def test_emotion_api_apply_decay_and_reset_lifecycle(emotion_client) -> None:
    client, app = emotion_client
    initial = await client.get(
        "/v1/emotion", params={"at": "2026-01-01T08:00:00+08:00"}
    )
    assert initial.status_code == 200
    assert initial.json()["coordinates"] == DEFAULT_BASELINE
    assert initial.json()["trigger_ref"] is None
    assert initial.json()["decayed_at"] == "2026-01-01T00:00:00Z"

    applied = await client.post(
        "/v1/emotion/apply",
        json={
            "deltas": {"valence": 10, "arousal": 10},
            "trigger_ref": " event-1 ",
            "at": "2026-01-01T08:00:00+08:00",
        },
    )
    assert applied.status_code == 201, applied.text
    assert applied.json()["coordinates"]["valence"] == pytest.approx(
        DEFAULT_BASELINE["valence"] + 0.22
    )
    assert applied.json()["coordinates"]["arousal"] == pytest.approx(
        DEFAULT_BASELINE["arousal"] + 0.22
    )
    assert applied.json()["trigger_ref"] == "event-1"
    assert applied.json()["occurred_at"] == "2026-01-01T00:00:00Z"
    assert applied.json()["half_life_seconds"] == DEFAULT_HALF_LIFE_SECONDS

    decayed = await client.get(
        "/v1/emotion",
        params={
            "at": "2026-01-01T06:00:00Z",
        },
    )
    assert decayed.status_code == 200
    assert decayed.json()["coordinates"]["valence"] == pytest.approx(
        DEFAULT_BASELINE["valence"]
        + 0.22 * 2 ** (-21_600 / DEFAULT_HALF_LIFE_SECONDS["valence"])
    )
    assert decayed.json()["coordinates"]["arousal"] == pytest.approx(
        DEFAULT_BASELINE["arousal"]
        + 0.22
        * 2
        ** (-21_600 / DEFAULT_HALF_LIFE_SECONDS["arousal"])
    )

    reset = await client.post(
        "/v1/emotion/reset",
        json={
            "trigger_ref": "reset-1",
            "at": "2026-01-01T06:00:01Z",
        },
    )
    assert reset.status_code == 201
    assert reset.json()["coordinates"] == DEFAULT_BASELINE
    assert reset.json()["trigger_ref"] == "reset-1"

    async with app.state.database.session() as session:
        count = await session.scalar(
            select(func.count()).select_from(EmotionSnapshot)
        )
    assert count == 2

    backwards = await client.post(
        "/v1/emotion/apply",
        json={
            "deltas": {"concern": 0.1},
            "trigger_ref": "event-2",
            "at": "2026-01-01T06:00:00Z",
        },
    )
    assert backwards.status_code == 409


@pytest.mark.asyncio
async def test_emotion_api_validation_and_read_without_write(emotion_client) -> None:
    client, app = emotion_client
    naive_get = await client.get(
        "/v1/emotion", params={"at": "2026-01-01T00:00:00"}
    )
    naive_apply = await client.post(
        "/v1/emotion/apply",
        json={
            "deltas": {"valence": 0.1},
            "trigger_ref": "event-1",
            "at": "2026-01-01T00:00:00",
        },
    )
    unknown_delta = await client.post(
        "/v1/emotion/apply",
        json={
            "deltas": {"persona": 1},
            "trigger_ref": "event-1",
            "at": "2026-01-01T00:00:00Z",
        },
    )
    boolean_delta = await client.post(
        "/v1/emotion/apply",
        json={
            "deltas": {"valence": True},
            "trigger_ref": "event-boolean",
            "at": "2026-01-01T00:00:00Z",
        },
    )
    blank_trigger = await client.post(
        "/v1/emotion/reset",
        json={"trigger_ref": "  ", "at": "2026-01-01T00:00:00Z"},
    )
    long_trigger = await client.post(
        "/v1/emotion/reset",
        json={
            "trigger_ref": "x" * 256,
            "at": "2026-01-01T00:00:00Z",
        },
    )
    assert naive_get.status_code == 422
    assert naive_apply.status_code == 422
    assert unknown_delta.status_code == 422
    assert boolean_delta.status_code == 422
    assert blank_trigger.status_code == 422
    assert long_trigger.status_code == 422

    aware_get = await client.get(
        "/v1/emotion", params={"at": "2026-01-01T00:00:00Z"}
    )
    assert aware_get.status_code == 200
    async with app.state.database.session() as session:
        assert (
            await session.scalar(select(func.count()).select_from(EmotionSnapshot))
        ) == 0



@pytest.mark.asyncio
async def test_emotion_apply_clamp_to_head_attaches_to_latest(emotion_client) -> None:
    client, app = emotion_client
    async with app.state.database.session() as session:
        service = EmotionService(session)
        head = await service.apply(
            {"valence": 0.2},
            "head",
            datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC),
        )
        backdated = await service.apply(
            {"arousal": 0.1},
            "backdated",
            datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC),
            clamp_to_head=True,
        )
        assert backdated.occurred_at.replace(tzinfo=UTC) == (
            head.occurred_at.replace(tzinfo=UTC)
        )
        assert backdated.trigger_ref == "backdated"
        await session.commit()

    async with app.state.database.session() as session:
        service = EmotionService(session)
        with pytest.raises(HTTPException) as exc:
            await service.apply(
                {"arousal": 0.1},
                "strict",
                datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC),
            )
        assert exc.value.status_code == 409

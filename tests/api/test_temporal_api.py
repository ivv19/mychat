from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings
from mychat.models import Base


@pytest.fixture
async def temporal_client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(Settings(environment="test", database_url="sqlite+aiosqlite:///:memory:", _env_file=None))
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client
    await app.state.database.dispose()


@pytest.mark.asyncio
async def test_temporal_api_validates_uuid_timezone_and_clarification(temporal_client) -> None:
    invalid_uuid = await temporal_client.post("/v1/events/not-a-uuid/accept")
    assert invalid_uuid.status_code == 422
    invalid_zone = await temporal_client.post(
        "/v1/events",
        json={"canonical_key": "where", "value": "a", "occurred_at": "2026-01-01T00:00:00Z", "timezone": "Not/AZone"},
    )
    blank_key = await temporal_client.post(
        "/v1/events",
        json={"canonical_key": "  ", "value": "a", "occurred_at": "2026-01-01T00:00:00Z", "timezone": "UTC"},
    )
    assert invalid_zone.status_code == 422
    assert blank_key.status_code == 422

    original = await temporal_client.post(
        "/v1/events",
        json={"canonical_key": "where", "value": "a", "occurred_at": "2026-02-01T00:00:00Z", "timezone": "UTC"},
    )
    older = await temporal_client.post(
        "/v1/events",
        json={"canonical_key": "where", "value": "b", "occurred_at": "2026-01-01T00:00:00Z", "timezone": "UTC"},
    )
    assert original.status_code == 201
    assert older.json()["status"] == "needs_clarification"
    assert (await temporal_client.post(f"/v1/events/{older.json()['id']}/accept")).status_code == 409


@pytest.mark.asyncio
async def test_temporal_api_success_lifecycle(temporal_client) -> None:
    original = await temporal_client.post(
        "/v1/events",
        json={
            "canonical_key": "current_city",
            "value": "Nanjing",
            "occurred_at": "2026-01-01T08:00:00+08:00",
            "timezone": "Asia/Shanghai",
            "confidence": 1.0,
        },
    )
    candidate = await temporal_client.post(
        "/v1/events",
        json={
            "canonical_key": "current_city",
            "value": "Shanghai",
            "occurred_at": "2026-02-01T08:00:00+08:00",
            "timezone": "Asia/Shanghai",
            "confidence": 0.5,
        },
    )
    assert candidate.status_code == 201, candidate.text
    accepted = await temporal_client.post(
        f"/v1/events/{candidate.json()['id']}/accept"
    )
    current = await temporal_client.get("/v1/events/current_city")
    history = await temporal_client.get("/v1/events/current_city/history")

    assert original.status_code == 201
    assert candidate.status_code == 201
    assert accepted.status_code == 200
    assert accepted.json()["status"] == "revised"
    assert current.json()["value"] == "Shanghai"
    assert len(history.json()) == 2
    assert history.json()[0]["valid_to"] is not None

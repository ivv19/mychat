from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings
from mychat.db import Base


@pytest.fixture
async def growth_client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            _env_file=None,
            cors_origins=[],
        )
    )
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client
    await app.state.database.dispose()


def test_growth_and_knowledge_routes_registered() -> None:
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            _env_file=None,
            cors_origins=[],
        )
    )
    paths = app.openapi()["paths"]
    for path in (
        "/v1/growth/settings",
        "/v1/growth/events",
        "/v1/growth/persona/run",
        "/v1/growth/learning/run",
        "/v1/knowledge/items",
        "/v1/knowledge/stats",
        "/v1/knowledge/shares",
        "/v1/knowledge/items/{item_id}/archive",
    ):
        assert path in paths, path


@pytest.mark.asyncio
async def test_growth_settings_defaults_and_update(growth_client: httpx.AsyncClient) -> None:
    response = await growth_client.get("/v1/growth/settings")
    assert response.status_code == 200
    payload = response.json()
    assert payload["persona_evolution_enabled"] is True
    assert payload["persona_auto_activate"] is True
    assert payload["learning_enabled"] is True
    assert payload["learning_fetch_enabled"] is False
    assert payload["learning_daily_item_cap"] == 5
    assert payload["knowledge_share_daily_max"] == 1
    assert payload["knowledge_retention_days"] == 120
    assert payload["knowledge_max_active_items"] == 500
    assert payload["last_learning_date"] is None

    updated = await growth_client.put(
        "/v1/growth/settings",
        json={
            "persona_evolution_enabled": True,
            "persona_auto_activate": False,
            "learning_enabled": True,
            "learning_fetch_enabled": True,
            "learning_daily_item_cap": 3,
            "knowledge_share_daily_max": 2,
            "knowledge_retention_days": 90,
            "knowledge_max_active_items": 300,
        },
    )
    assert updated.status_code == 200
    body = updated.json()
    assert body["persona_auto_activate"] is False
    assert body["learning_fetch_enabled"] is True
    assert body["learning_daily_item_cap"] == 3

    invalid = await growth_client.put(
        "/v1/growth/settings",
        json={
            "persona_evolution_enabled": True,
            "persona_auto_activate": True,
            "learning_enabled": True,
            "learning_fetch_enabled": False,
            "learning_daily_item_cap": 99,
            "knowledge_share_daily_max": 1,
            "knowledge_retention_days": 120,
            "knowledge_max_active_items": 500,
        },
    )
    assert invalid.status_code == 422


@pytest.mark.asyncio
async def test_knowledge_items_stats_and_archive(growth_client: httpx.AsyncClient) -> None:
    items = await growth_client.get("/v1/knowledge/items")
    assert items.status_code == 200
    assert items.json() == {"object": "list", "data": []}

    stats = await growth_client.get("/v1/knowledge/stats")
    assert stats.status_code == 200
    assert stats.json()["active_items"] == 0

    shares = await growth_client.get("/v1/knowledge/shares")
    assert shares.status_code == 200
    assert shares.json()["data"] == []

    missing = await growth_client.post(
        "/v1/knowledge/items/00000000-0000-0000-0000-000000000001/archive"
    )
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_manual_runs_are_noops_without_provider(growth_client: httpx.AsyncClient) -> None:
    persona = await growth_client.post("/v1/growth/persona/run")
    assert persona.status_code == 200
    assert persona.json()["ran"] is False

    learning = await growth_client.post("/v1/growth/learning/run")
    assert learning.status_code == 200
    assert learning.json()["ran"] is False

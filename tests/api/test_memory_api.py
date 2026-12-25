from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings
from mychat.db import Base


@pytest.fixture
async def memory_client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(Settings(environment="test", database_url="sqlite+aiosqlite:///:memory:", _env_file=None))
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client
    await app.state.database.dispose()


@pytest.mark.asyncio
async def test_browse_pages_filters_timestamps_and_privacy(memory_client):
    ids = set()
    for text, privacy, kind in (
        ("Tea 10%_off", "cloud", "preference"), ("Tea 100 off", "cloud", "fact"),
        ("Tea in the garden", "private_local", "fact"), ("Tea rule", "cloud", "boundary"),
    ):
        record = (await memory_client.post("/v1/memories", json={
            "kind": kind, "content": text, "privacy": privacy,
        })).json()
        ids.add(record["id"])
        if kind == "preference":
            await memory_client.post("/v1/memories/" + record["id"] + "/confirm")

    async def page(**params):
        result = await memory_client.post("/v1/memories/browse", json=params)
        assert result.status_code == 200
        assert result.headers["cache-control"] == "no-store"
        return result.json()

    assert (await page())["total"] == 2
    first = await page(cloud_safe=False, limit=2)
    second = await page(cloud_safe=False, limit=2, offset=2)
    assert first["total"] == second["total"] == 4
    assert {r["id"] for r in first["items"] + second["items"]} == ids
    assert first["counts"] == {"warm": 1, "hot": 0, "cold": 0}
    assert (await page(search="tea 10%_"))["total"] == 1
    warm, = (await page(heat="warm"))["items"]
    assert warm["recall_count"] == 0 and warm["last_recalled_at"] is None
    for field in ("created_at", "updated_at", "valid_from"):
        assert warm[field].endswith(("Z", "+00:00"))
    assert (await page(kind="fact", status="proposed"))["total"] == 1
    assert not (await page(status="proposed", heat="warm"))["items"]
    for params in ({"limit": 101}, {"offset": -1}, {"search": "x" * 257}):
        assert (await memory_client.post("/v1/memories/browse", json=params)).status_code == 422


@pytest.mark.asyncio
async def test_stale_version_cannot_be_reconfirmed_or_revised(memory_client):
    original = (await memory_client.post("/v1/memories", json={"kind": "fact", "content": "tea"})).json()
    url = "/v1/memories/" + original["id"]
    await memory_client.post(url + "/confirm")
    assert (await memory_client.post(url + "/revise", json={"content": "TEA  "})).status_code == 422
    updated = (await memory_client.post(url + "/revise", json={"content": "coffee"})).json()
    assert (await memory_client.post(url + "/confirm")).status_code == 409
    assert (await memory_client.post(url + "/revise", json={"content": "cola"})).status_code == 409
    replacement = "/v1/memories/" + updated["id"]
    await memory_client.post(replacement + "/archive")
    assert (await memory_client.post(replacement + "/confirm")).status_code == 409
    assert not (await memory_client.get("/v1/memories", params={"query": "tea"})).json()


@pytest.mark.asyncio
async def test_heat_filters_and_reads_do_not_promote_memories(memory_client: httpx.AsyncClient) -> None:
    created = await memory_client.post("/v1/memories", json={"kind": "fact", "content": "Likes tea", "tier": "long"})
    memory_id = created.json()["id"]
    await memory_client.post(f"/v1/memories/{memory_id}/confirm")
    found = await memory_client.get("/v1/memories", params={"query": "tea", "heat_tier": "warm"})
    assert found.json()[0]["heat_tier"] == "warm"
    assert found.json()[0]["tier"] == "long"
    assert found.json()[0]["last_recalled_at"] is None
    assert (await memory_client.get("/v1/memories/export")).json()[0]["recall_count"] == 0
    assert (await memory_client.get("/v1/memories", params={"heat_tier": "hot"})).json() == []
    assert (await memory_client.get("/v1/memories", params={"heat_tier": "long"})).status_code == 422


@pytest.mark.asyncio
async def test_memory_lifecycle_and_export(memory_client: httpx.AsyncClient) -> None:
    created = await memory_client.post("/v1/memories", json={"kind": "fact", "content": "Likes tea", "evidence": [{"id": "m1"}]})
    assert created.status_code == 201
    memory_id = created.json()["id"]
    assert (await memory_client.post(f"/v1/memories/{memory_id}/confirm")).status_code == 200
    listed = await memory_client.get("/v1/memories", params={"query": "tea"})
    assert [item["id"] for item in listed.json()] == [memory_id]
    revised = await memory_client.post(f"/v1/memories/{memory_id}/revise", json={"content": "Likes green tea"})
    assert revised.status_code == 201
    revised_id = revised.json()["id"]
    assert (await memory_client.post(f"/v1/memories/{revised_id}/archive")).status_code == 200
    exported = await memory_client.get("/v1/memories/export")
    assert exported.status_code == 200 and len(exported.json()) == 2
    assert (await memory_client.delete(f"/v1/memories/{revised_id}")).status_code == 204


@pytest.mark.asyncio
async def test_profile_routes_and_failure_statuses(memory_client: httpx.AsyncClient) -> None:
    missing = await memory_client.post("/v1/memories/00000000-0000-0000-0000-000000000000/confirm")
    assert missing.status_code == 404
    created = await memory_client.post("/v1/memories", json={"kind": "preference", "content": "Dark", "profile_key": "theme", "profile_value": "dark"})
    memory_id = created.json()["id"]
    assert (await memory_client.post(f"/v1/memories/{memory_id}/confirm")).status_code == 200
    profile = await memory_client.get("/v1/profile")
    assert profile.json()[0]["value"] == "dark"
    assert (await memory_client.post("/v1/profile/theme/lock", json={"locked": True})).status_code == 200
    history_after_lock = await memory_client.get("/v1/profile/theme/history")
    assert [(item["version"], item["is_current"], item["locked"]) for item in history_after_lock.json()] == [
        (1, False, False),
        (2, True, True),
    ]
    second = await memory_client.post("/v1/memories", json={"kind": "preference", "content": "Light", "profile_key": "theme", "profile_value": "light"})
    assert (await memory_client.post(f"/v1/memories/{second.json()['id']}/confirm")).status_code == 409
    override = await memory_client.put("/v1/profile/theme", json={"value": "light", "confidence": 1, "locked": False})
    assert override.status_code == 200
    history = await memory_client.get("/v1/profile/theme/history")
    assert len(history.json()) == 3


@pytest.mark.asyncio
async def test_validation_returns_422(memory_client: httpx.AsyncClient) -> None:
    response = await memory_client.post("/v1/memories", json={"kind": "not-a-kind", "content": "x"})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_default_memory_list_is_cloud_safe_and_datetime_inputs_are_utc(memory_client: httpx.AsyncClient) -> None:
    for payload in (
        {"kind": "fact", "content": "cloud"},
        {"kind": "fact", "content": "local", "privacy": "private_local"},
        {"kind": "boundary", "content": "boundary"},
    ):
        assert (await memory_client.post("/v1/memories", json=payload)).status_code == 201

    default_list = await memory_client.get("/v1/memories")
    unsafe_list = await memory_client.get("/v1/memories", params={"cloud_safe": "false"})
    assert [item["content"] for item in default_list.json()] == ["cloud"]
    assert {item["content"] for item in unsafe_list.json()} == {"cloud", "local", "boundary"}

    naive = await memory_client.post(
        "/v1/memories", json={"kind": "fact", "content": "naive", "valid_from": "2026-01-01T00:00:00"}
    )
    offset = await memory_client.post(
        "/v1/memories", json={"kind": "fact", "content": "offset", "valid_from": "2026-01-01T02:00:00+02:00"}
    )
    assert naive.status_code == 422
    assert offset.status_code == 201
    assert offset.json()["valid_from"] == "2026-01-01T00:00:00Z"

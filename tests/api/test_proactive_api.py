"""Proactive API: settings, job CRUD, due poll, ack, and tool metadata."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from mychat.app import create_app
from mychat.config import Settings
from mychat.models import Base
from mychat.tools.registry import ToolDefinition
from mychat.tools.types import ToolRisk


class PostNoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str = Field(min_length=1, max_length=64)


class CountingHandler:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, _: BaseModel) -> dict[str, object]:
        self.calls += 1
        return {"handled": True}


@pytest.fixture
async def proactive_client() -> AsyncIterator[tuple[httpx.AsyncClient, object, CountingHandler]]:
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            _env_file=None,
        )
    )
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    handler = CountingHandler()
    app.state.tool_registry.register(
        ToolDefinition(
            name="post_note",
            description="demo external",
            risk=ToolRisk.EXTERNAL,
            arguments_model=PostNoteArgs,
            handler=handler,
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        yield client, app, handler
    await app.state.database.dispose()


async def enable_settings(client: httpx.AsyncClient) -> None:
    response = await client.put(
        "/v1/proactive/settings",
        json={
            "enabled": True,
            "timezone": "Asia/Shanghai",
            "quiet_start_minutes": 23 * 60,
            "quiet_end_minutes": 8 * 60,
            "daily_max": 3,
        },
    )
    assert response.status_code == 200


async def create_confirmed_job(
    client: httpx.AsyncClient,
    *,
    at: str = "2026-08-11T12:00:00Z",
    tool_request: dict[str, object] | None = None,
) -> str:
    payload: dict[str, object] = {
        "type": "reminder",
        "content": "standup followup",
        "timezone": "Asia/Shanghai",
        "next_run_at": at,
        "enabled": True,
    }
    if tool_request is not None:
        payload["tool_request"] = tool_request
    created = await client.post("/v1/proactive/jobs", json=payload)
    assert created.status_code == 201, created.text
    job_id = created.json()["id"]
    confirmed = await client.post(f"/v1/proactive/jobs/{job_id}/confirm")
    assert confirmed.status_code == 200
    return job_id


@pytest.mark.asyncio
async def test_settings_defaults_and_roundtrip(proactive_client) -> None:
    client, _, _ = proactive_client
    defaults = await client.get("/v1/proactive/settings")
    assert defaults.status_code == 200
    body = defaults.json()
    assert body == {
        "enabled": False,
        "timezone": "Asia/Shanghai",
        "quiet_start_minutes": 23 * 60,
        "quiet_end_minutes": 8 * 60,
        "daily_max": 3,
    }
    updated = await client.put(
        "/v1/proactive/settings",
        json={
            "enabled": True,
            "timezone": "UTC",
            "quiet_start_minutes": 0,
            "quiet_end_minutes": 0,
            "daily_max": 1,
        },
    )
    assert updated.status_code == 200
    assert updated.json()["daily_max"] == 1
    assert updated.json()["timezone"] == "UTC"


@pytest.mark.asyncio
async def test_settings_rejects_bad_values(proactive_client) -> None:
    client, _, _ = proactive_client
    for payload in (
        {
            "enabled": True,
            "timezone": "Asia/Shanghai",
            "quiet_start_minutes": 0,
            "quiet_end_minutes": 0,
            "daily_max": 4,
        },
        {
            "enabled": True,
            "timezone": "Not/AZone",
            "quiet_start_minutes": 0,
            "quiet_end_minutes": 0,
            "daily_max": 2,
        },
        {
            "enabled": True,
            "timezone": "Asia/Shanghai",
            "quiet_start_minutes": -1,
            "quiet_end_minutes": 0,
            "daily_max": 2,
        },
    ):
        response = await client.put("/v1/proactive/settings", json=payload)
        assert response.status_code == 422, response.text
    extra = {
        "enabled": True,
        "timezone": "Asia/Shanghai",
        "quiet_start_minutes": 0,
        "quiet_end_minutes": 0,
        "daily_max": 2,
        "unexpected": True,
    }
    assert (await client.put("/v1/proactive/settings", json=extra)).status_code == 422


@pytest.mark.asyncio
async def test_job_crud_lifecycle(proactive_client) -> None:
    client, _, _ = proactive_client
    created = await client.post(
        "/v1/proactive/jobs",
        json={
            "type": "reminder",
            "content": "water the plants",
            "timezone": "Asia/Shanghai",
            "next_run_at": "2026-08-11T12:00:00+00:00",
            "recurrence_seconds": 86400,
        },
    )
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["type"] == "reminder"
    assert body["user_confirmed"] is False
    assert body["recurrence_seconds"] == 86400
    job_id = body["id"]

    listing = await client.get("/v1/proactive/jobs")
    assert listing.status_code == 200
    assert [item["id"] for item in listing.json()["data"]] == [job_id]

    fetched = await client.get(f"/v1/proactive/jobs/{job_id}")
    assert fetched.status_code == 200
    assert fetched.json()["content"] == "water the plants"

    patched = await client.patch(
        f"/v1/proactive/jobs/{job_id}",
        json={"content": "water the garden", "timezone": "UTC"},
    )
    assert patched.status_code == 200
    assert patched.json()["content"] == "water the garden"
    assert patched.json()["timezone"] == "UTC"

    confirmed = await client.post(f"/v1/proactive/jobs/{job_id}/confirm")
    assert confirmed.status_code == 200
    assert confirmed.json()["user_confirmed"] is True
    assert confirmed.json()["confirmed_at"] is not None

    deleted = await client.delete(f"/v1/proactive/jobs/{job_id}")
    assert deleted.status_code == 204
    assert (await client.get(f"/v1/proactive/jobs/{job_id}")).status_code == 404


@pytest.mark.asyncio
async def test_job_creation_validation(proactive_client) -> None:
    client, _, _ = proactive_client
    naive = await client.post(
        "/v1/proactive/jobs",
        json={
            "type": "reminder",
            "content": "x",
            "timezone": "Asia/Shanghai",
            "next_run_at": "2026-08-11T12:00:00",
        },
    )
    assert naive.status_code == 422
    blank = await client.post(
        "/v1/proactive/jobs",
        json={
            "type": "reminder",
            "content": "   ",
            "timezone": "Asia/Shanghai",
            "next_run_at": "2026-08-11T12:00:00Z",
        },
    )
    assert blank.status_code == 422
    bad_type = await client.post(
        "/v1/proactive/jobs",
        json={
            "type": "spam",
            "content": "x",
            "timezone": "Asia/Shanghai",
            "next_run_at": "2026-08-11T12:00:00Z",
        },
    )
    assert bad_type.status_code == 422
    extra = await client.post(
        "/v1/proactive/jobs",
        json={
            "type": "reminder",
            "content": "x",
            "timezone": "Asia/Shanghai",
            "next_run_at": "2026-08-11T12:00:00Z",
            "nope": 1,
        },
    )
    assert extra.status_code == 422


@pytest.mark.asyncio
async def test_due_claims_one_shot_and_ack(proactive_client) -> None:
    client, _, _ = proactive_client
    await enable_settings(client)
    job_id = await create_confirmed_job(client)

    first = await client.post(
        "/v1/proactive/due",
        json={"at": "2026-08-11T13:00:00Z"},
    )
    assert first.status_code == 200, first.text
    data = first.json()["data"]
    assert len(data) == 1
    claim = data[0]
    assert claim["job_id"] == job_id
    assert claim["content"] == "standup followup"
    assert claim["local_date"] == "2026-08-11"
    assert claim["tool_request"] is None
    assert claim["tool_execution"] is None
    delivery_id = claim["delivery_id"]

    second = await client.post(
        "/v1/proactive/due",
        json={"at": "2026-08-11T14:00:00Z"},
    )
    assert second.json()["data"] == []

    acked = await client.post(f"/v1/proactive/deliveries/{delivery_id}/ack")
    assert acked.status_code == 200
    assert acked.json()["state"] == "delivered"
    assert acked.json()["delivered_at"] is not None
    # ack is idempotent
    again = await client.post(f"/v1/proactive/deliveries/{delivery_id}/ack")
    assert again.status_code == 200
    assert again.json()["state"] == "delivered"


@pytest.mark.asyncio
async def test_due_requires_aware_at_and_404s(proactive_client) -> None:
    client, _, _ = proactive_client
    await enable_settings(client)
    naive = await client.post(
        "/v1/proactive/due", json={"at": "2026-08-11T13:00:00"}
    )
    assert naive.status_code == 422
    missing = await client.post(
        "/v1/proactive/deliveries/00000000-0000-0000-0000-000000000000/ack"
    )
    assert missing.status_code == 404
    unknown = await client.patch(
        "/v1/proactive/jobs/00000000-0000-0000-0000-000000000000",
        json={"content": "x"},
    )
    assert unknown.status_code == 404


@pytest.mark.asyncio
async def test_due_respects_quiet_hours(proactive_client) -> None:
    client, _, _ = proactive_client
    await enable_settings(client)
    await create_confirmed_job(client)
    quiet = await client.post(
        "/v1/proactive/due",
        json={"at": "2026-08-11T15:00:00Z"},  # 23:00 local
    )
    assert quiet.status_code == 200
    assert quiet.json()["data"] == []
    allowed = await client.post(
        "/v1/proactive/due",
        json={"at": "2026-08-11T14:59:00Z"},  # 22:59 local
    )
    assert len(allowed.json()["data"]) == 1


@pytest.mark.asyncio
async def test_due_tool_request_creates_pending_approval(proactive_client) -> None:
    client, _, handler = proactive_client
    await enable_settings(client)
    await create_confirmed_job(
        client,
        tool_request={
            "name": "post_note",
            "arguments": {"target": "standup"},
        },
    )
    due = await client.post(
        "/v1/proactive/due",
        json={"at": "2026-08-11T13:00:00Z"},
    )
    assert due.status_code == 200, due.text
    claim = due.json()["data"][0]
    assert claim["tool_request"] == {
        "name": "post_note",
        "arguments": {"target": "standup"},
    }
    assert claim["tool_execution"]["executed"] is False
    approval_id = claim["tool_execution"]["approval"]["id"]
    assert claim["tool_execution"]["approval"]["state"] == "pending"
    assert handler.calls == 0

    approval = await client.get(f"/v1/tool-approvals/{approval_id}")
    assert approval.status_code == 200
    assert approval.json()["request_origin"] == "proactive"
    assert approval.json()["arguments"] == {"target": "standup"}

    approved = await client.post(f"/v1/tool-approvals/{approval_id}/approve")
    assert approved.status_code == 200, approved.text
    assert approved.json()["executed"] is True
    assert handler.calls == 1


@pytest.mark.asyncio
async def test_due_unknown_tool_fails_safely_without_raw_errors(proactive_client) -> None:
    client, _, _ = proactive_client
    await enable_settings(client)
    await create_confirmed_job(
        client,
        tool_request={"name": "missing_tool", "arguments": {"target": "x"}},
    )
    due = await client.post(
        "/v1/proactive/due",
        json={"at": "2026-08-11T13:00:00Z"},
    )
    assert due.status_code == 200, due.text
    claim = due.json()["data"][0]
    assert claim["tool_request"] == {
        "name": "missing_tool",
        "arguments": {"target": "x"},
    }
    # no tool execution metadata, no raw exception text anywhere
    assert claim["tool_execution"] is None
    rendered = due.text
    for forbidden in ("Traceback", "exception", "Traceback (most", "failed"):
        assert forbidden not in rendered
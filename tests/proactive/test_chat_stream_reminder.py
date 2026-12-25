# -*- coding: utf-8 -*-
from __future__ import annotations

import json

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings
from mychat.db import Base
from mychat.providers.types import (
    ProviderEvent,
    ProviderRequest,
    ProviderUsage,
)


class ReminderFakeProvider:
    """Emits a chat reply, plus a JSON title/content for copy requests."""

    name = "deepseek"

    def __init__(self) -> None:
        self.requests: list[ProviderRequest] = []

    async def stream(self, request: ProviderRequest):
        self.requests.append(request)
        if request.request_id.startswith("reminder-copy-"):
            yield ProviderEvent(
                kind="text_delta",
                text='{"title":"交周报","content":"记得明天下午前把周报交掉"}',
                resolved_model=request.model,
            )
        else:
            yield ProviderEvent(
                kind="text_delta", text="好的", resolved_model=request.model
            )
        yield ProviderEvent(
            kind="usage",
            usage=ProviderUsage(
                cache_hit_input_tokens=2,
                cache_miss_input_tokens=3,
                completion_tokens=4,
                reasoning_tokens=1,
                total_tokens=9,
            ),
            resolved_model=request.model,
        )
        yield ProviderEvent(
            kind="done", finish_reason="stop", resolved_model=request.model
        )


async def make_client(provider):
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            user_timezone="Asia/Shanghai",
            _env_file=None,
        ),
        provider=provider,
    )
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ), app


async def read_sse(response):
    events: list[tuple[str, dict]] = []
    lines = response.text.splitlines()
    name = None
    data_lines: list[str] = []
    for line in lines:
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
        elif line == "" and name is not None:
            payload = json.loads("".join(data_lines))
            events.append((name, payload))
            name = None
            data_lines = []
    return events


@pytest.mark.asyncio
async def test_reminder_scheduled_with_generated_title_and_aware_time() -> None:
    provider = ReminderFakeProvider()
    client, app = await make_client(provider)
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "明天13点提醒我交周报",
                "client_at": "2026-08-13T04:00:00+00:00",
                "timezone": "Asia/Shanghai",
                "model": "deepseek-v4-flash",
            },
        )
        assert response.status_code == 200
        events = await read_sse(response)
        reminder = next(
            (p for name, p in events if name == "reminder_scheduled"), None
        )
        assert reminder is not None, [name for name, _ in events]
        job = reminder["job"]
        assert job["title"] == "交周报"
        assert job["content"] == "记得明天下午前把周报交掉"
        assert job["next_run_at"] == "2026-08-14T05:00:00+00:00"

        main_request = next(
            r for r in provider.requests
            if not r.request_id.startswith("reminder-copy-")
        )
        note = next(
            m.content for m in main_request.messages
            if m.role == "system" and "系统注记" in (m.content or "")
        )
        assert "触发时间：2026-08-14 13:00" in note
        assert "交周报" in note
    finally:
        await client.aclose()
        await app.state.database.dispose()


class PlainFakeProvider:
    """Never returns JSON for copy requests, exercising the fallback."""

    name = "deepseek"

    async def stream(self, request: ProviderRequest):
        yield ProviderEvent(
            kind="text_delta", text="好的", resolved_model=request.model
        )
        yield ProviderEvent(
            kind="usage",
            usage=ProviderUsage(
                cache_hit_input_tokens=1,
                cache_miss_input_tokens=2,
                completion_tokens=3,
                reasoning_tokens=0,
                total_tokens=6,
            ),
            resolved_model=request.model,
        )
        yield ProviderEvent(
            kind="done", finish_reason="stop", resolved_model=request.model
        )


@pytest.mark.asyncio
async def test_reminder_falls_back_when_copy_generation_fails() -> None:
    provider = PlainFakeProvider()
    client, app = await make_client(provider)
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "明天13点提醒我交周报",
                "client_at": "2026-08-13T04:00:00+00:00",
                "timezone": "Asia/Shanghai",
                "model": "deepseek-v4-flash",
            },
        )
        assert response.status_code == 200
        events = await read_sse(response)
        reminder = next(
            (p for name, p in events if name == "reminder_scheduled"), None
        )
        assert reminder is not None
        job = reminder["job"]
        assert job["title"] is None
        assert job["content"] == "交周报"
        assert job["next_run_at"] == "2026-08-14T05:00:00+00:00"
    finally:
        await client.aclose()
        await app.state.database.dispose()
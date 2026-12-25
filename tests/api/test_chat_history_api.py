"""Chat history endpoint tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from mychat.app import create_app
from mychat.chat.service import ChatStore
from mychat.config import Settings
from mychat.db import Base


def app_settings() -> Settings:
    return Settings(
        environment="test",
        database_url="sqlite+aiosqlite:///:memory:",
        user_timezone="Asia/Shanghai",
        _env_file=None,
    )


@pytest.mark.asyncio
async def test_history_returns_user_and_assistant_messages() -> None:
    settings = app_settings()
    app = create_app(settings)
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with app.state.database.session() as session:
        store = ChatStore(session)
        conversation = await store.create_conversation(mode="mixed")
        at = datetime(2026, 8, 1, 10, 0, tzinfo=UTC)
        await store.append_message(
            conversation.id,
            role="user",
            content="hello",
            client_at=at,
            timezone="UTC",
            provider_visible=True,
        )
        await store.append_message(
            conversation.id,
            role="assistant",
            content="hi there",
            client_at=at + timedelta(seconds=1),
            timezone="UTC",
            provider_visible=True,
        )
        await session.commit()
        conversation_id = conversation.id
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    try:
        response = await client.get(
            "/v1/chat/history",
            params={"conversation_id": str(conversation_id)},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["conversation"]["id"] == str(conversation_id)
        roles = [item["role"] for item in payload["messages"]]
        assert roles == ["user", "assistant"]
        contents = [item["content"] for item in payload["messages"]]
        assert "hello" in contents
        assert "hi there" in contents
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_history_unknown_conversation_returns_404() -> None:
    settings = app_settings()
    app = create_app(settings)
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    try:
        response = await client.get(
            "/v1/chat/history",
            params={"conversation_id": "00000000-0000-0000-0000-000000000000"},
        )
        assert response.status_code == 404
    finally:
        await client.aclose()
        await app.state.database.dispose()

@pytest.mark.asyncio
async def test_history_latest_returns_most_recent_conversation() -> None:
    settings = app_settings()
    app = create_app(settings)
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with app.state.database.session() as session:
        store = ChatStore(session)
        older = await store.create_conversation(mode="mixed")
        newer = await store.create_conversation(mode="work")
        at = datetime(2026, 8, 1, 10, 0, tzinfo=UTC)
        await store.append_message(
            older.id,
            role="user",
            content="older chat",
            client_at=at,
            timezone="UTC",
            provider_visible=True,
        )
        await store.append_message(
            newer.id,
            role="user",
            content="newer chat",
            client_at=at + timedelta(minutes=1),
            timezone="UTC",
            provider_visible=True,
        )
        await session.commit()
        newer_id = newer.id
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    try:
        response = await client.get("/v1/chat/history/latest")
        assert response.status_code == 200
        payload = response.json()
        assert payload["conversation"]["id"] == str(newer_id)
        assert [item["content"] for item in payload["messages"]] == [
            "newer chat"
        ]
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_history_latest_empty_database_returns_404() -> None:
    settings = app_settings()
    app = create_app(settings)
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    try:
        response = await client.get("/v1/chat/history/latest")
        assert response.status_code == 404
    finally:
        await client.aclose()
        await app.state.database.dispose()


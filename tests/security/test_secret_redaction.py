"""Secret redaction across Settings repr, health, SSE, static, and logs.

All markers below are synthetic values that must never appear in any
client-visible body, static asset, or captured log line.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings
from mychat.db import Base
from mychat.providers.types import ProviderEvent, ProviderRequest

LEAK = "sk-SECRET_LEAK_MARKER_0123456789"
DB_PASSWORD = "db-password-leak-marker"


class LeakyProvider:
    """A provider whose raw exception embeds a fake provider key."""

    name = "deepseek"

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        del request
        if False:
            yield
        raise RuntimeError(f"upstream echoed {LEAK}")


async def _client_and_app(
    provider,
) -> tuple[httpx.AsyncClient, object]:
    settings = Settings(
        environment="test",
        database_url="sqlite+aiosqlite:///:memory:",
        user_timezone="UTC",
        _env_file=None,
    )
    app = create_app(settings, provider=provider)
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    )
    return client, app


def test_settings_repr_redacts_keys_and_database_passwords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MYCHAT_ENV", "development")
    monkeypatch.setenv(
        "MYCHAT_DATABASE_URL",
        f"postgresql+asyncpg://mychat:{DB_PASSWORD}@db/mychat",
    )
    monkeypatch.setenv("MYCHAT_MODEL_API_KEY", LEAK)
    monkeypatch.setenv("MYCHAT_DEEPSEEK_API_KEY", LEAK)
    monkeypatch.setenv("MYCHAT_KIMI_API_KEY", LEAK)

    settings = Settings()

    rendered = repr(settings)
    assert LEAK not in rendered
    assert DB_PASSWORD not in rendered
    assert str(settings) == rendered


@pytest.mark.asyncio
async def test_internal_stream_error_is_sanitized(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, app = await _client_and_app(LeakyProvider())
    caplog.set_level(logging.WARNING)
    try:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "trigger the leak",
                "client_at": "2026-08-11T00:00:00Z",
                "timezone": "UTC",
                "cloud_allowed": True,
            },
        )
        assert response.status_code == 200
        assert LEAK not in response.text
        assert "error" in response.text
        assert "chat_stream_failed" in response.text
    finally:
        await client.aclose()
        await app.state.database.dispose()
    assert LEAK not in caplog.text


@pytest.mark.asyncio
async def test_openai_completion_errors_are_sanitized() -> None:
    client, app = await _client_and_app(LeakyProvider())
    try:
        single = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek-v4-flash",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "cloud_allowed": True,
            },
        )
        assert single.status_code == 502
        assert LEAK not in single.text
        assert "Chat completion failed" in single.text

        streamed = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek-v4-flash",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "cloud_allowed": True,
            },
        )
        assert streamed.status_code == 200
        assert LEAK not in streamed.text
        assert "Chat completion failed" in streamed.text
    finally:
        await client.aclose()
        await app.state.database.dispose()


@pytest.mark.asyncio
async def test_health_failure_and_liveness_never_echo_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, app = await _client_and_app(LeakyProvider())
    caplog.set_level(logging.WARNING)

    async def broken_probe() -> None:
        raise RuntimeError(f"connection refused {LEAK}")

    app.state.database.probe = broken_probe  # type: ignore[method-assign]
    try:
        live = await client.get("/health/live")
        assert live.status_code == 200
        assert live.json() == {"status": "ok"}
        assert LEAK not in live.text

        ready = await client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json() == {"status": "not_ready", "database": "unavailable"}
        assert LEAK not in ready.text
    finally:
        await client.aclose()
        await app.state.database.dispose()
    assert "Database readiness probe failed" in caplog.text
    assert LEAK not in caplog.text


@pytest.mark.asyncio
async def test_static_assets_and_404_do_not_expose_secrets() -> None:
    client, app = await _client_and_app(LeakyProvider())
    try:
        for path in (
            "/",
            "/app.js",
            "/styles.css",
            "/manifest.webmanifest",
            "/service-worker.js",
            "/icon.svg",
        ):
            response = await client.get(path)
            assert response.status_code == 200, path
            assert LEAK not in response.text

        missing = await client.get(f"/v1/definitely-missing?token={LEAK}")
        assert missing.status_code == 404
        assert LEAK not in missing.text
    finally:
        await client.aclose()
        await app.state.database.dispose()

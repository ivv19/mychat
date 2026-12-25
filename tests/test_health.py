from __future__ import annotations

from collections.abc import AsyncIterator
import importlib
import sys

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings


def test_app_module_import_exposes_only_a_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    sys.modules.pop("mychat.app", None)
    monkeypatch.setenv("MYCHAT_ENV", "production")
    monkeypatch.setenv("MYCHAT_DATABASE_URL", "sqlite+aiosqlite:///:memory:")

    module = importlib.import_module("mychat.app")

    assert not hasattr(module, "app")
    assert callable(module.create_app)
    app = module.create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            _env_file=None,
        )
    )
    assert app.state.settings.environment == "test"


@pytest.fixture
async def client(test_settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(test_settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as api:
        yield api
    await app.state.database.dispose()


@pytest.mark.asyncio
async def test_live_health_does_not_depend_on_database(client: httpx.AsyncClient) -> None:
    response = await client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_ready_health_reports_available_database(client: httpx.AsyncClient) -> None:
    response = await client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "database": "available"}


@pytest.mark.asyncio
async def test_ready_health_redacts_database_failure(test_settings: Settings) -> None:
    app = create_app(test_settings)
    leaked_secret = "do-not-leak"

    async def fail_probe() -> None:
        raise RuntimeError(
            f"postgresql+asyncpg://user:{leaked_secret}@private-db/mychat"
        )

    app.state.database.probe = fail_probe
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as api:
        response = await api.get("/health/ready")
    await app.state.database.dispose()

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "database": "unavailable",
    }
    assert leaked_secret not in response.text

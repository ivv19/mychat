"""Static shell asset delivery: routes, content types, cache policy, no catch-all."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings
from mychat.db import Base

SHELL = {
    "/": ("text/html", b"<html"),
    "/app.js": ("text/javascript", b"createSSEParser"),
    "/appearance.js": ("text/javascript", b"initAppearance"),
    "/voice.js": ("text/javascript", b"SpeechRecognition"),
    "/voice-recorder.js": ("text/javascript", b"registerProcessor"),
    "/styles.css": ("text/css", b":root"),
    "/manifest.webmanifest": ("application/manifest+json", b'"name"'),
    "/service-worker.js": ("text/javascript", b"SHELL_CACHE"),
    "/icon.svg": ("image/svg+xml", b"<svg"),
    "/rain-window.png": ("image/png", b"\x89PNG\r\n\x1a\n"),
    "/dream-room.png": ("image/png", b"\x89PNG\r\n\x1a\n"),
    "/portraits.png": ("image/png", b"\x89PNG\r\n\x1a\n"),
    "/symbols.svg": ("image/svg+xml", b'<symbol id="book-open"'),
}


@pytest.fixture
async def web_client() -> AsyncIterator[httpx.AsyncClient]:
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
        yield client
    await app.state.database.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", sorted(SHELL))
async def test_shell_asset_route_and_content_type(
    web_client: httpx.AsyncClient, path: str
) -> None:
    expected_type, marker = SHELL[path]
    response = await web_client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(expected_type)
    assert marker in response.content


@pytest.mark.asyncio
async def test_shell_assets_are_no_cache(
    web_client: httpx.AsyncClient,
) -> None:
    for path in sorted(SHELL):
        response = await web_client.get(path)
        cache_control = response.headers.get("cache-control", "")
        assert "no-cache" in cache_control
        assert "no-store" in cache_control


@pytest.mark.asyncio
async def test_static_routes_need_no_database() -> None:
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            _env_file=None,
        )
    )
    # No schema creation, no startup side effects: static assets serve directly.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.get("/")).status_code == 200
        assert (await client.get("/app.js")).status_code == 200
    await app.state.database.dispose()


@pytest.mark.asyncio
async def test_unknown_v1_route_is_json_404_not_html(
    web_client: httpx.AsyncClient,
) -> None:
    response = await web_client.get("/v1/does-not-exist")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")


@pytest.mark.asyncio
async def test_unknown_root_path_is_404_no_fallback_catch_all(
    web_client: httpx.AsyncClient,
) -> None:
    response = await web_client.get("/definitely-not-a-page")
    assert response.status_code == 404
    assert "index.html" not in response.text


@pytest.mark.asyncio
async def test_v1_api_still_served_with_web_router_mounted(
    web_client: httpx.AsyncClient,
) -> None:
    response = await web_client.get("/v1/tools")
    assert response.status_code == 200
    assert response.json()["object"] == "list"

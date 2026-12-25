"""Complete API assembly: every router group mounted, CORS injection, chat smoke."""

from __future__ import annotations

import json
from decimal import Decimal
from collections.abc import AsyncIterator

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings
from mychat.db import Base
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import (
    ProviderEvent,
    ProviderRequest,
    ProviderUsage,
)

REQUIRED_PATHS = {
    "/health/live": {"get"},
    "/health/ready": {"get"},
    "/v1/chat/stream": {"post"},
    "/v1/chat/completions": {"post"},
    "/v1/models": {"get"},
    "/v1/memories": {"get", "post"},
    "/v1/memories/export": {"get"},
    "/v1/memories/{memory_id}/confirm": {"post"},
    "/v1/profile": {"get"},
    "/v1/profile/{key}": {"put"},
    "/v1/persona": {"get"},
    "/v1/persona/core/history": {"get"},
    "/v1/persona/overlays/proposals": {"post"},
    "/v1/persona/overlays/{proposal_id}/activate": {"post"},
    "/v1/persona/audit": {"get"},
    "/v1/emotion": {"get"},
    "/v1/emotion/apply": {"post"},
    "/v1/emotion/reset": {"post"},
    "/v1/events": {"post"},
    "/v1/events/{key}": {"get"},
    "/v1/events/{key}/history": {"get"},
    "/v1/metrics/usage": {"get"},
    "/v1/metrics/budget": {"get", "put"},
    "/v1/tools": {"get"},
    "/v1/tools/{name}/requests": {"post"},
    "/v1/tool-approvals": {"get"},
    "/v1/tool-approvals/{approval_id}": {"get"},
    "/v1/tool-approvals/{approval_id}/approve": {"post"},
    "/v1/proactive/settings": {"get", "put"},
    "/v1/proactive/jobs": {"get", "post"},
    "/v1/proactive/jobs/{job_id}": {"get", "patch", "delete"},
    "/v1/proactive/due": {"post"},
    "/v1/proactive/deliveries/{delivery_id}/ack": {"post"},
}


def _make_app(*, cors_origins: list[str] | None = None) -> object:
    return create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            _env_file=None,
            cors_origins=[] if cors_origins is None else cors_origins,
        )
    )


@pytest.fixture
async def assembly_client() -> AsyncIterator[httpx.AsyncClient]:
    app = _make_app()
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client
    await app.state.database.dispose()


def test_openapi_exposes_every_required_api_group() -> None:
    app = _make_app()
    paths = app.openapi()["paths"]
    missing = {
        f"{method.upper()} {path}"
        for path, methods in REQUIRED_PATHS.items()
        for method in methods
        if path not in paths or not methods.issubset(set(paths[path]))
    }
    assert missing == set()


@pytest.mark.asyncio
async def test_representative_live_smoke(assembly_client: httpx.AsyncClient) -> None:
    live = await assembly_client.get("/health/live")
    assert live.status_code == 200 and live.json() == {"status": "ok"}
    tools = await assembly_client.get("/v1/tools")
    assert tools.status_code == 200 and tools.json()["object"] == "list"
    assert (await assembly_client.get("/v1/memories")).status_code == 200
    assert (await assembly_client.get("/v1/profile")).status_code == 200
    assert (await assembly_client.get("/v1/persona")).status_code == 200

    event = await assembly_client.post(
        "/v1/events",
        json={
            "canonical_key": "weather",
            "value": {"condition": "sunny"},
            "occurred_at": "2026-01-01T00:00:00Z",
            "timezone": "UTC",
            "confidence": 0.9,
        },
    )
    assert event.status_code == 201
    current = await assembly_client.get("/v1/events/weather")
    assert current.status_code == 200
    assert current.json()["canonical_key"] == "weather"

    emotion = await assembly_client.get(
        "/v1/emotion", params={"at": "2026-01-01T00:00:00Z"}
    )
    assert emotion.status_code == 200
    assert set(emotion.json()["coordinates"]) == {
        "valence",
        "arousal",
        "trust",
        "intimacy",
        "concern",
        "curiosity",
        "fear",
    }
    assert (await assembly_client.get("/v1/metrics/budget")).status_code == 200
    usage = await assembly_client.get(
        "/v1/metrics/usage", params={"at": "2026-01-01T00:00:00Z"}
    )
    assert usage.status_code == 200 and usage.json()["records"] == []
    settings = await assembly_client.get("/v1/proactive/settings")
    assert settings.status_code == 200 and settings.json()["enabled"] is False


class AssemblyProvider:
    name = "deepseek"

    def __init__(self) -> None:
        self.requests: list[ProviderRequest] = []

    async def stream(self, request: ProviderRequest):
        self.requests.append(request)
        yield ProviderEvent(
            kind="text_delta",
            text="assembled",
            resolved_model=request.model,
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
            kind="done",
            finish_reason="stop",
            resolved_model=request.model,
        )


def parse_internal(body: str) -> list[tuple[str, dict[str, object]]]:
    frames: list[tuple[str, dict[str, object]]] = []
    for raw in body.strip().split("\n\n"):
        lines = raw.splitlines()
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads(
            next(line[6:] for line in lines if line.startswith("data: "))
        )
        frames.append((event, data))
    return frames


@pytest.mark.asyncio
async def test_chat_stream_works_through_assembled_app() -> None:
    provider = AssemblyProvider()
    registry = ProviderRegistry()
    registry.register(provider)
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            _env_file=None,
        ),
        provider_registry=registry,
    )
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "message": "hello from assembly",
                "client_at": "2026-07-28T00:00:00Z",
                "timezone": "UTC",
                "cloud_allowed": True,
                "model": "deepseek-v4-flash",
                "complexity": "simple",
            },
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = parse_internal(response.text)
        names = [name for name, _ in events]
        assert names[:3] == ["route", "response_context", "delta"]
        assert events[1][1] == {
            "response_style": "balanced",
            "response_style_source": "default",
            "model_id": "deepseek-v4-flash",
            "trust": "cloud",
            "memories": [],
        }
        assert "usage" in names and names[-1] == "done"
        assert Decimal(events[-2][1]["cost_cny"]) >= 0
        assert events[-2][1]["total_tokens"] == 6
        assert events[-1][1]["finish_reason"] == "stop"
        assert len(provider.requests) == 1
    await app.state.database.dispose()


@pytest.mark.asyncio
async def test_cors_origins_come_from_settings() -> None:
    allowed = _make_app(cors_origins=["https://panel.example.test"])
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=allowed), base_url="http://test"
    ) as client:
        preflight = await client.options(
            "/v1/tools",
            headers={
                "Origin": "https://panel.example.test",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert (
            preflight.headers.get("access-control-allow-origin")
            == "https://panel.example.test"
        )
    await allowed.state.database.dispose()

    denied = _make_app(cors_origins=[])
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=denied), base_url="http://test"
    ) as client:
        preflight = await client.options(
            "/v1/tools",
            headers={
                "Origin": "https://evil.example.test",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.headers.get("access-control-allow-origin") is None
    await denied.state.database.dispose()

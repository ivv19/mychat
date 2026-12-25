"""App wiring: tool registry/service and proactive scheduler reachable."""

from __future__ import annotations

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings
from mychat.models import Base
from mychat.proactive.scheduler import ProactiveScheduler
from mychat.proactive.service import ProactiveService
from mychat.tools.service import ToolService


@pytest.mark.asyncio
async def test_app_wires_tools_and_proactive_services() -> None:
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            _env_file=None,
        )
    )
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    assert isinstance(app.state.tool_service, ToolService)
    assert isinstance(app.state.proactive_service, ProactiveService)
    assert isinstance(app.state.proactive_scheduler, ProactiveScheduler)
    names = [item.name for item in app.state.tool_registry.list()]
    assert "current_time" in names
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        tools = await client.get("/v1/tools")
        assert tools.status_code == 200
        by_name = {item["name"]: item for item in tools.json()["data"]}
        assert by_name["current_time"]["risk"] == "read"
        assert "parameters" in by_name["current_time"]
        executed = await client.post(
            "/v1/tools/current_time/requests",
            json={"arguments": {"timezone": "UTC"}},
        )
        assert executed.status_code == 200
        assert executed.json()["executed"] is True
        assert "utc_time" in executed.json()["result"]
        settings = await client.get("/v1/proactive/settings")
        assert settings.status_code == 200
        assert settings.json()["enabled"] is False
    await app.state.database.dispose()
"""One coherent offline acceptance journey across Tasks 1-5 capabilities.

Uses SQLite + the OfflineProvider + a fake write tool: no provider network
calls, no Neo4j, no external services. Exercises persistence across two app
instances (cross-session recall) and the full lifecycle of every API group.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from mychat.app import create_app
from mychat.config import Settings
from mychat.db import Base
from mychat.providers.offline import OfflineProvider
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import ProviderEvent, ProviderRequest
from mychat.tools.registry import ToolDefinition, ToolRegistry, default_registry
from mychat.tools.types import ToolRisk


class WriteArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str


class WriteFileHandler:
    """Fake write tool: records calls, never touches the filesystem."""

    def __init__(self) -> None:
        self.calls = 0
        self.last_target: str | None = None

    async def __call__(self, arguments: WriteArguments) -> dict[str, object]:
        self.calls += 1
        self.last_target = arguments.target
        return {"written": True, "target": arguments.target}


class CatalogOfflineProvider(OfflineProvider):
    """OfflineProvider bound to a catalog-concrete name for routing."""

    name = "deepseek"

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        async for event in OfflineProvider.stream(self, request):
            if event.resolved_model != request.model:
                yield replace(event, resolved_model=request.model)
            else:
                yield event


def _build_app(database_url: str, handler: WriteFileHandler):
    registry = default_registry()
    registry.register(
        ToolDefinition(
            name="write_file",
            description="write a file (fake)",
            risk=ToolRisk.WRITE,
            arguments_model=WriteArguments,
            handler=handler,
        )
    )
    provider_registry = ProviderRegistry()
    provider_registry.register(CatalogOfflineProvider())
    return create_app(
        Settings(
            environment="test",
            database_url=database_url,
            user_timezone="UTC",
            _env_file=None,
        ),
        provider_registry=provider_registry,
        tool_registry=registry,
    )


async def _client(app) -> httpx.AsyncClient:
    async with app.state.database.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    )


def _parse_sse(body: str) -> list[tuple[str, dict[str, object]]]:
    frames: list[tuple[str, dict[str, object]]] = []
    for raw in body.strip().split("\n\n"):
        lines = raw.splitlines()
        if not lines:
            continue
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads(
            next(line[6:] for line in lines if line.startswith("data: "))
        )
        frames.append((event, data))
    return frames


def _minutes_of_day(when: datetime) -> int:
    return when.hour * 60 + when.minute


@pytest.fixture(scope="module")
def journey_db(tmp_path_factory: pytest.TempPathFactory) -> str:
    db_path = tmp_path_factory.mktemp("journey") / "journey.db"
    return f"sqlite+aiosqlite:///{db_path.as_posix()}"


@pytest.mark.asyncio
async def test_offline_acceptance_journey(journey_db: str) -> None:
    handler = WriteFileHandler()

    # ---- Session A: writes and lifecycle ----
    app_a = _build_app(journey_db, handler)
    client_a = await _client(app_a)
    try:
        live = await client_a.get("/health/live")
        assert live.status_code == 200 and live.json() == {"status": "ok"}

        # Chat: streaming with durable persistence across turns.
        first = await client_a.post(
            "/v1/chat/stream",
            json={
                "message": "hello from acceptance",
                "client_at": "2026-08-11T00:00:00Z",
                "timezone": "UTC",
                "cloud_allowed": True,
            },
        )
        assert first.status_code == 200
        events = _parse_sse(first.text)
        names = [name for name, _ in events]
        assert names == ["route", "response_context", "delta", "usage", "done"]
        assert events[0][1]["provider"] == "deepseek"
        assert events[1][1]["response_style_source"] == "default"
        assert events[1][1]["memories"] == []
        conversation_id = events[-1][1]["conversation_id"]
        second = await client_a.post(
            "/v1/chat/stream",
            json={
                "message": "do you remember me",
                "client_at": "2026-08-11T00:01:00Z",
                "timezone": "UTC",
                "cloud_allowed": True,
                "conversation_id": conversation_id,
            },
        )
        assert second.status_code == 200
        assert [name for name, _ in _parse_sse(second.text)][-1] == "done"

        # Memory: create, confirm, and surface in the profile projection.
        memory = await client_a.post(
            "/v1/memories",
            json={
                "kind": "preference",
                "content": "user likes dark tea",
                "evidence": [{"id": "ev-a"}],
                "profile_key": "tea",
                "profile_value": "dark",
            },
        )
        assert memory.status_code == 201
        memory_id = memory.json()["id"]
        assert (await client_a.post(f"/v1/memories/{memory_id}/confirm")).status_code == 200
        profile = await client_a.get("/v1/profile")
        assert profile.status_code == 200
        assert any(item["key"] == "tea" and item["value"] == "dark" for item in profile.json())

        # Persona: proposal requires evidence, activation works, core is user-only.
        proposal = await client_a.post(
            "/v1/persona/overlays/proposals",
            json={
                "trait": "warmth",
                "target": 0.1,
                "evidence_ids": ["ev-1", "ev-2", "ev-3"],
            },
        )
        assert proposal.status_code == 201
        proposal_id = proposal.json()["id"]
        activated = await client_a.post(
            f"/v1/persona/overlays/{proposal_id}/activate",
            json={"actor": "user"},
        )
        assert activated.status_code == 200
        blocked = await client_a.put(
            "/v1/persona/core",
            json={"document": {"warmth": 0.9}, "actor": "adaptive"},
        )
        assert blocked.status_code == 403

        # Emotion: delta clamp and half-life decay. Chats above already
        # created interaction snapshots, so query at a later instant.
        e0 = "2026-08-11T04:00:00Z"
        baseline = await client_a.get("/v1/emotion", params={"at": e0})
        assert baseline.status_code == 200
        baseline_valence = baseline.json()["coordinates"]["valence"]
        applied = await client_a.post(
            "/v1/emotion/apply",
            json={"deltas": {"valence": 1.0}, "trigger_ref": "journey", "at": e0},
        )
        assert applied.status_code == 201
        applied_valence = applied.json()["coordinates"]["valence"]
        assert abs(applied_valence - baseline_valence - 0.22) < 1e-9
        later = await client_a.get(
            "/v1/emotion", params={"at": "2026-08-12T00:00:00Z"}
        )
        later_valence = later.json()["coordinates"]["valence"]
        assert abs(later_valence - baseline_valence) < abs(
            applied_valence - baseline_valence
        )

        # Temporal: accepted revision, then low-confidence clarification, accept.
        t0 = "2026-08-11T00:00:00Z"
        event = await client_a.post(
            "/v1/events",
            json={
                "canonical_key": "weather",
                "value": {"condition": "sunny"},
                "occurred_at": t0,
                "timezone": "UTC",
                "confidence": 0.95,
            },
        )
        assert event.status_code == 201
        revised = await client_a.post(
            "/v1/events",
            json={
                "canonical_key": "weather",
                "value": {"condition": "rainy"},
                "occurred_at": "2026-08-11T01:00:00Z",
                "timezone": "UTC",
                "confidence": 0.95,
            },
        )
        assert revised.status_code == 201
        current = await client_a.get("/v1/events/weather")
        assert current.json()["value"] == {"condition": "rainy"}
        unclear = await client_a.post(
            "/v1/events",
            json={
                "canonical_key": "weather",
                "value": {"condition": "cloudy"},
                "occurred_at": "2026-08-11T02:00:00Z",
                "timezone": "UTC",
                "confidence": 0.5,
            },
        )
        assert unclear.status_code == 201
        assert unclear.json()["status"] == "needs_clarification"
        accepted = await client_a.post(
            f"/v1/events/{unclear.json()['id']}/accept"
        )
        assert accepted.status_code == 200

        # Tools: read auto-executes; write requires exactly-once approval.
        tools = await client_a.get("/v1/tools")
        assert tools.status_code == 200
        names = {item["name"]: item for item in tools.json()["data"]}
        assert names["current_time"]["risk"] == "read"
        executed = await client_a.post(
            "/v1/tools/current_time/requests",
            json={"arguments": {"timezone": "UTC"}},
        )
        assert executed.status_code == 200 and executed.json()["executed"] is True
        pending = await client_a.post(
            "/v1/tools/write_file/requests",
            json={"arguments": {"target": "a.txt"}},
        )
        assert pending.status_code == 200 and pending.json()["executed"] is False
        approval_id = pending.json()["approval"]["id"]
        approvals = await client_a.get("/v1/tool-approvals")
        assert any(item["id"] == approval_id for item in approvals.json()["data"])
        approved = await client_a.post(f"/v1/tool-approvals/{approval_id}/approve")
        assert approved.status_code == 200 and approved.json()["executed"] is True
        assert handler.calls == 1 and handler.last_target == "a.txt"
        again = await client_a.post(f"/v1/tool-approvals/{approval_id}/approve")
        assert again.status_code == 409
        assert handler.calls == 1
        rejected = await client_a.post(
            "/v1/tools/write_file/requests",
            json={"arguments": {"target": "b.txt"}},
        )
        reject_id = rejected.json()["approval"]["id"]
        assert (await client_a.post(f"/v1/tool-approvals/{reject_id}/reject")).status_code == 200
        assert handler.calls == 1

        # Proactive: quiet window suppresses, daily limit caps deliveries.
        now = datetime.now(UTC)
        minutes = _minutes_of_day(now)
        settings = await client_a.put(
            "/v1/proactive/settings",
            json={
                "enabled": True,
                "timezone": "UTC",
                "quiet_start_minutes": (minutes - 15) % 1440,
                "quiet_end_minutes": (minutes + 15) % 1440,
                "daily_max": 1,
            },
        )
        assert settings.status_code == 200
        job = await client_a.post(
            "/v1/proactive/jobs",
            json={
                "type": "reminder",
                "content": "drink water",
                "timezone": "UTC",
                "next_run_at": (now + timedelta(minutes=1)).isoformat(),
                "enabled": True,
            },
        )
        assert job.status_code == 201
        job_id = job.json()["id"]
        assert (await client_a.post(f"/v1/proactive/jobs/{job_id}/confirm")).status_code == 200
        due = await client_a.post(
            "/v1/proactive/due",
            json={"at": (now + timedelta(minutes=1)).isoformat()},
        )
        assert due.status_code == 200 and due.json()["data"] == []
        quiet_off = await client_a.put(
            "/v1/proactive/settings",
            json={
                "enabled": True,
                "timezone": "UTC",
                "quiet_start_minutes": 0,
                "quiet_end_minutes": 0,
                "daily_max": 1,
            },
        )
        assert quiet_off.status_code == 200
        due = await client_a.post(
            "/v1/proactive/due",
            json={"at": (now + timedelta(minutes=1)).isoformat()},
        )
        assert due.status_code == 200
        claims = due.json()["data"]
        assert len(claims) == 1
        delivery_id = claims[0]["delivery_id"]
        assert (
            await client_a.post(f"/v1/proactive/deliveries/{delivery_id}/ack")
        ).status_code == 200
        second_job = await client_a.post(
            "/v1/proactive/jobs",
            json={
                "type": "reminder",
                "content": "second reminder",
                "timezone": "UTC",
                "next_run_at": (now + timedelta(minutes=2)).isoformat(),
                "enabled": True,
            },
        )
        second_job_id = second_job.json()["id"]
        await client_a.post(f"/v1/proactive/jobs/{second_job_id}/confirm")
        due = await client_a.post(
            "/v1/proactive/due",
            json={"at": (now + timedelta(minutes=2)).isoformat()},
        )
        assert due.status_code == 200 and due.json()["data"] == []

        # Usage and budget accounting.
        usage = await client_a.get("/v1/metrics/usage")
        assert usage.status_code == 200 and len(usage.json()["records"]) == 2
        budget = await client_a.put(
            "/v1/metrics/budget",
            json={"soft_limit_cny": 0, "hard_override": False, "enabled": True},
        )
        assert budget.status_code == 200
        warned = await client_a.post(
            "/v1/chat/stream",
            json={
                "message": "one more turn",
                "client_at": "2026-08-11T03:00:00Z",
                "timezone": "UTC",
                "cloud_allowed": True,
            },
        )
        warned_events = _parse_sse(warned.text)
        usage_event = next(payload for name, payload in warned_events if name == "usage")
        assert usage_event["soft_limit_warning"] is True
    finally:
        await client_a.aclose()
        await app_a.state.database.dispose()

    # ---- Session B: cross-session persistence with a fresh app instance ----
    app_b = _build_app(journey_db, handler)
    client_b = await _client(app_b)
    try:
        memories = await client_b.get("/v1/memories", params={"query": "dark tea"})
        assert memories.status_code == 200
        assert any(item["content"] == "user likes dark tea" for item in memories.json())
        profile = await client_b.get("/v1/profile")
        assert any(item["key"] == "tea" for item in profile.json())
        persona = await client_b.get("/v1/persona")
        assert persona.status_code == 200
        assert any(
            item["trait"] == "warmth" and item["state"] == "active"
            for item in persona.json()["overlays"]
        )
        usage = await client_b.get("/v1/metrics/usage")
        assert len(usage.json()["records"]) == 3
        assert app_b.state.provider_clients == ()
    finally:
        await client_b.aclose()
        await app_b.state.database.dispose()

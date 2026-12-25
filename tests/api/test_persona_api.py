from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings
from mychat.models import Base
from mychat.persona import service as persona_service


@pytest.fixture
async def persona_client() -> AsyncIterator[httpx.AsyncClient]:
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
async def test_persona_api_full_version_activation_and_rollback_lifecycle(
    persona_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": datetime(2026, 1, 1, tzinfo=UTC)}
    monkeypatch.setattr(persona_service, "_now", lambda: clock["now"])

    empty = await persona_client.get("/v1/persona")
    assert empty.status_code == 200
    assert empty.json() == {"core": None, "overlays": [], "policies": []}

    forbidden_core = await persona_client.put(
        "/v1/persona/core",
        json={"document": {"voice": "warm"}, "actor": "adaptive"},
    )
    assert forbidden_core.status_code == 403

    first_core = await persona_client.put(
        "/v1/persona/core",
        json={
            "document": {"voice": "warm"},
            "diff": {"voice": {"to": "warm"}},
            "reason": "explicit choice",
            "actor": "user",
        },
    )
    second_core = await persona_client.put(
        "/v1/persona/core",
        json={
            "document": {"voice": "direct"},
            "diff": {"voice": {"from": "warm", "to": "direct"}},
        },
    )
    history = await persona_client.get("/v1/persona/core/history")
    assert first_core.status_code == 201
    assert second_core.status_code == 201
    assert [(item["version"], item["is_current"]) for item in history.json()] == [
        (1, False),
        (2, True),
    ]
    assert second_core.json()["parent_id"] == first_core.json()["id"]

    malformed = await persona_client.post(
        "/v1/persona/overlays/proposals",
        json={
            "trait": "warmth",
            "target": 0.05,
            "evidence_ids": [
                "message-1",
                "message-2",
                "message-3",
                " message-3 ",
            ],
        },
    )
    too_large = await persona_client.post(
        "/v1/persona/overlays/proposals",
        json={
            "trait": "warmth",
            "target": 0.2,
            "evidence_ids": ["message-1", "message-2", "message-3"],
        },
    )
    boolean_target = await persona_client.post(
        "/v1/persona/overlays/proposals",
        json={
            "trait": "warmth",
            "target": True,
            "evidence_ids": ["message-1", "message-2", "message-3"],
        },
    )
    assert malformed.status_code == 422
    assert too_large.status_code == 409
    assert boolean_target.status_code == 422

    first_proposal = await persona_client.post(
        "/v1/persona/overlays/proposals",
        json={
            "trait": " warmth ",
            "target": 0.1,
            "evidence_ids": [" message-1 ", "message-2", "message-3"],
            "actor": "adaptive",
        },
    )
    assert first_proposal.status_code == 201, first_proposal.text
    first_id = first_proposal.json()["id"]
    second_proposal = await persona_client.post(
        "/v1/persona/overlays/proposals",
        json={
            "trait": "warmth",
            "target": 0.0,
            "evidence_ids": ["message-4", "message-5", "message-6"],
        },
    )
    assert second_proposal.status_code == 201, second_proposal.text
    second_id = second_proposal.json()["id"]

    forbidden_activation = await persona_client.post(
        f"/v1/persona/overlays/{first_id}/activate",
        json={"actor": "adaptive"},
    )
    assert forbidden_activation.status_code == 403
    forbidden_backfill = await persona_client.post(
        f"/v1/persona/overlays/{first_id}/activate",
        json={"actor": "user", "at": "2025-12-01T00:00:00Z"},
    )
    assert forbidden_backfill.status_code == 422
    first_active = await persona_client.post(
        f"/v1/persona/overlays/{first_id}/activate",
        json={"actor": "user"},
    )
    assert first_active.status_code == 200
    assert first_active.json()["valid_from"] == "2026-01-01T00:00:00Z"

    locked = await persona_client.put(
        "/v1/persona/overlays/warmth/lock",
        json={"locked": True, "actor": "user"},
    )
    assert locked.status_code == 200
    blocked = await persona_client.post(
        "/v1/persona/overlays/proposals",
        json={
            "trait": "warmth",
            "target": 0.2,
            "evidence_ids": ["message-4", "message-5", "message-6"],
        },
    )
    assert blocked.status_code == 409
    assert (
        await persona_client.put(
            "/v1/persona/overlays/warmth/lock",
            json={"locked": False, "actor": "user"},
        )
    ).status_code == 200

    clock["now"] = datetime(2026, 1, 1, 23, 59, 59, 999999, tzinfo=UTC)
    cooling_down = await persona_client.post(
        f"/v1/persona/overlays/{second_id}/activate",
    )
    clock["now"] = datetime(2026, 1, 2, tzinfo=UTC)
    exact_boundary = await persona_client.post(
        f"/v1/persona/overlays/{second_id}/activate",
    )
    assert cooling_down.status_code == 409
    assert exact_boundary.status_code == 200

    clock["now"] = datetime(2026, 1, 3, tzinfo=UTC)
    forbidden_rollback_backfill = await persona_client.post(
        "/v1/persona/overlays/warmth/rollback",
        json={
            "target_version": 1,
            "actor": "user",
            "at": "2025-12-01T00:00:00Z",
        },
    )
    assert forbidden_rollback_backfill.status_code == 422
    rolled_back = await persona_client.post(
        "/v1/persona/overlays/warmth/rollback",
        json={
            "target_version": 1,
            "actor": "user",
        },
    )
    assert rolled_back.status_code == 201
    assert rolled_back.json()["id"] != first_id
    assert rolled_back.json()["version"] == 3
    assert rolled_back.json()["target"] == 0.1

    current = await persona_client.get("/v1/persona")
    assert current.status_code == 200
    assert current.json()["core"]["id"] == second_core.json()["id"]
    assert [item["id"] for item in current.json()["overlays"]] == [
        rolled_back.json()["id"]
    ]
    assert current.json()["policies"] == [
        {"trait": "warmth", "locked": False}
    ]

    audit = await persona_client.get("/v1/persona/audit")
    assert audit.status_code == 200
    assert "overlay_rolled_back" in [event["action"] for event in audit.json()]
    assert all(
        set(event)
        == {
            "id",
            "action",
            "actor",
            "core_version_id",
            "overlay_version_id",
            "trait",
            "created_at",
        }
        for event in audit.json()
    )


@pytest.mark.asyncio
async def test_persona_api_reports_403_404_and_422(
    persona_client: httpx.AsyncClient,
) -> None:
    invalid_id = await persona_client.post(
        "/v1/persona/overlays/not-a-uuid/activate"
    )
    missing = await persona_client.post(
        "/v1/persona/overlays/00000000-0000-0000-0000-000000000000/activate"
    )
    forbidden_lock = await persona_client.put(
        "/v1/persona/overlays/humor/lock",
        json={"locked": True, "actor": "adaptive"},
    )
    client_controlled_time = await persona_client.post(
        "/v1/persona/overlays/00000000-0000-0000-0000-000000000000/activate",
        json={"at": "2026-01-01T00:00:00Z"},
    )
    boolean_version = await persona_client.post(
        "/v1/persona/overlays/humor/rollback",
        json={"target_version": True},
    )
    assert invalid_id.status_code == 422
    assert missing.status_code == 404
    assert forbidden_lock.status_code == 403
    assert client_controlled_time.status_code == 422
    assert boolean_version.status_code == 422

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex

from mychat.persona.models import (
    PersonaAuditEvent,
    PersonaCoreVersion,
    PersonaOverlayVersion,
)
from mychat.persona.service import PERSONA_ADVISORY_LOCK, PersonaService, as_utc


EVIDENCE = ["message-1", "message-2", "message-3"]


def assert_http_error(error: pytest.ExceptionInfo[HTTPException], status: int) -> None:
    assert error.value.status_code == status


@pytest.mark.asyncio
async def test_core_is_user_only_and_updates_append_versions(session) -> None:
    service = PersonaService(session)

    with pytest.raises(HTTPException) as forbidden:
        await service.update_core(
            {"voice": "warm"},
            diff={"voice": {"to": "warm"}},
            actor="adaptive",
        )
    assert_http_error(forbidden, 403)

    first = await service.update_core(
        {"voice": "warm", "boundaries": ["honest"]},
        diff={"voice": {"to": "warm"}},
        reason="initial user choice",
        actor="user",
    )
    second = await service.update_core(
        {"voice": "direct", "boundaries": ["honest"]},
        diff={"voice": {"from": "warm", "to": "direct"}},
        reason="explicit adjustment",
        actor="user",
    )

    history = await service.core_history()
    assert [(item.version, item.is_current) for item in history] == [
        (1, False),
        (2, True),
    ]
    assert first.id != second.id
    assert second.parent_id == first.id
    assert history[0].document == {"voice": "warm", "boundaries": ["honest"]}
    assert history[1].document == {"voice": "direct", "boundaries": ["honest"]}
    assert (await service.current_core()).id == second.id

    audits = await service.audit()
    assert [event.action for event in audits] == ["core_updated", "core_updated"]
    assert all(event.actor == "user" for event in audits)
    assert not hasattr(audits[0], "document")
    assert not hasattr(audits[0], "message_text")


@pytest.mark.asyncio
async def test_overlay_proposal_validates_actor_evidence_target_and_delta(session) -> None:
    service = PersonaService(session)

    with pytest.raises(HTTPException) as forbidden:
        await service.propose_overlay(
            "humor", 0.05, EVIDENCE, actor="user"
        )
    assert_http_error(forbidden, 403)

    for evidence in (
        ["one", "two"],
        ["one", " two ", "two"],
        ["one", "two", "  "],
        ["one", "two", "three", " three "],
    ):
        with pytest.raises(HTTPException) as malformed:
            await service.propose_overlay("humor", 0.05, evidence)
        assert_http_error(malformed, 422)

    for target in (-1.01, 1.01):
        with pytest.raises(HTTPException) as malformed:
            await service.propose_overlay("humor", target, EVIDENCE)
        assert_http_error(malformed, 422)

    with pytest.raises(HTTPException) as too_large:
        await service.propose_overlay("humor", 0.100001, EVIDENCE)
    assert_http_error(too_large, 409)

    proposal = await service.propose_overlay(
        " humor ",
        0.10,
        [" message-1 ", "message-2", "message-3"],
        reason="consistent event references",
    )
    assert proposal.trait == "humor"
    assert proposal.evidence_message_ids == EVIDENCE
    assert proposal.delta == pytest.approx(0.10)
    assert proposal.state == "proposed"
    assert proposal.version == 1


@pytest.mark.asyncio
async def test_trait_lock_is_user_controlled_and_blocks_propose_and_activate(session) -> None:
    service = PersonaService(session)

    with pytest.raises(HTTPException) as forbidden:
        await service.set_lock("warmth", True, actor="adaptive")
    assert_http_error(forbidden, 403)

    locked = await service.set_lock(" warmth ", True, actor="user")
    assert locked.trait == "warmth"
    assert locked.locked is True

    with pytest.raises(HTTPException) as locked_proposal:
        await service.propose_overlay("warmth", 0.05, EVIDENCE)
    assert_http_error(locked_proposal, 409)

    await service.set_lock("warmth", False, actor="user")
    proposal = await service.propose_overlay("warmth", 0.05, EVIDENCE)
    await service.set_lock("warmth", True, actor="user")

    with pytest.raises(HTTPException) as locked_activation:
        await service.activate(
            proposal.id,
            actor="user",
            at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    assert_http_error(locked_activation, 409)


@pytest.mark.asyncio
async def test_activation_is_user_only_and_enforces_exact_24_hour_cooldown(session) -> None:
    service = PersonaService(session)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    first_proposal = await service.propose_overlay("warmth", 0.10, EVIDENCE)

    with pytest.raises(HTTPException) as forbidden:
        await service.activate(first_proposal.id, actor="adaptive", at=start)
    assert_http_error(forbidden, 403)

    first = await service.activate(first_proposal.id, actor="user", at=start)
    assert first.id == first_proposal.id
    assert first.state == "active"
    assert as_utc(first.valid_from) == start

    second_proposal = await service.propose_overlay(
        "warmth", 0.20, ["message-4", "message-5", "message-6"]
    )
    with pytest.raises(HTTPException) as cooling_down:
        await service.activate(
            second_proposal.id,
            actor="user",
            at=start + timedelta(hours=24) - timedelta(microseconds=1),
        )
    assert_http_error(cooling_down, 409)

    second = await service.activate(
        second_proposal.id,
        actor="user",
        at=start + timedelta(hours=24),
    )
    assert second.state == "active"
    assert second.delta == pytest.approx(0.10)
    assert as_utc(first.valid_to) == start + timedelta(hours=24)
    assert [item.id for item in await service.active_overlays()] == [second.id]


@pytest.mark.asyncio
async def test_adaptive_proposal_is_blocked_during_activation_cooldown(session) -> None:
    service = PersonaService(session)
    activated_at = datetime.now(UTC)
    first = await service.propose_overlay("warmth", 0.10, EVIDENCE)
    await service.activate(first.id, actor="user", at=activated_at)

    with pytest.raises(HTTPException) as cooling_down:
        await service.propose_overlay(
            "warmth",
            0.20,
            ["message-4", "message-5", "message-6"],
        )

    assert_http_error(cooling_down, 409)


@pytest.mark.asyncio
async def test_activation_revalidates_evidence_and_delta_against_current_head(session) -> None:
    service = PersonaService(session)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    stale = await service.propose_overlay("formality", -0.10, EVIDENCE)
    current = await service.propose_overlay(
        "formality", 0.10, ["message-4", "message-5", "message-6"]
    )
    await service.activate(current.id, actor="user", at=start)

    with pytest.raises(HTTPException) as stale_delta:
        await service.activate(
            stale.id,
            actor="user",
            at=start + timedelta(hours=24),
        )
    assert_http_error(stale_delta, 409)

    stale.evidence_message_ids = ["message-1", "message-1", "message-2"]
    await session.flush()
    with pytest.raises(HTTPException) as stale_evidence:
        await service.activate(
            stale.id,
            actor="user",
            at=start + timedelta(hours=24),
        )
    assert_http_error(stale_evidence, 409)


@pytest.mark.asyncio
async def test_rollback_creates_a_new_version_and_preserves_historical_target(session) -> None:
    service = PersonaService(session)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    first = await service.propose_overlay("warmth", 0.10, EVIDENCE)
    await service.activate(first.id, actor="user", at=start)
    second = await service.propose_overlay(
        "warmth", 0.20, ["message-4", "message-5", "message-6"]
    )
    await service.activate(second.id, actor="user", at=start + timedelta(hours=24))

    historical_id = first.id
    historical_version = first.version
    historical_target = first.target
    historical_valid_to = as_utc(first.valid_to)

    restored = await service.rollback(
        "warmth",
        target_version=1,
        actor="user",
        at=start + timedelta(hours=48),
    )
    assert restored.id != historical_id
    assert restored.version == 3
    assert restored.parent_id == second.id
    assert restored.target == historical_target
    assert restored.delta == pytest.approx(-0.10)
    assert restored.state == "active"

    history = await service.overlay_history("warmth")
    historical = next(item for item in history if item.id == historical_id)
    assert historical.version == historical_version
    assert historical.target == historical_target
    assert as_utc(historical.valid_to) == historical_valid_to
    assert [item.id for item in await service.active_overlays()] == [restored.id]

    with pytest.raises(HTTPException) as forbidden:
        await service.rollback("warmth", 1, actor="adaptive", at=start + timedelta(hours=72))
    assert_http_error(forbidden, 403)
    with pytest.raises(HTTPException) as missing:
        await service.rollback("warmth", 999, actor="user", at=start + timedelta(hours=72))
    assert_http_error(missing, 404)

    actions = [event.action for event in await service.audit()]
    assert actions == [
        "overlay_proposed",
        "overlay_activated",
        "overlay_proposed",
        "overlay_activated",
        "overlay_rolled_back",
    ]


@pytest.mark.asyncio
async def test_unknown_proposal_is_404_and_wrong_state_is_409(session) -> None:
    service = PersonaService(session)
    missing_id = UUID("00000000-0000-0000-0000-000000000000")
    with pytest.raises(HTTPException) as missing:
        await service.activate(
            missing_id,
            actor="user",
            at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    assert_http_error(missing, 404)

    proposal = await service.propose_overlay("humor", 0.05, EVIDENCE)
    await service.activate(
        proposal.id,
        actor="user",
        at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    with pytest.raises(HTTPException) as wrong_state:
        await service.activate(
            proposal.id,
            actor="user",
            at=datetime(2026, 1, 2, tzinfo=UTC),
        )
    assert_http_error(wrong_state, 409)


@pytest.mark.asyncio
async def test_rollback_rejects_a_version_that_was_never_active(session) -> None:
    service = PersonaService(session)
    proposal = await service.propose_overlay("humor", 0.05, EVIDENCE)

    with pytest.raises(HTTPException) as invalid_target:
        await service.rollback(
            "humor",
            proposal.version,
            actor="user",
            at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    assert_http_error(invalid_target, 409)


@pytest.mark.asyncio
async def test_rollback_rejects_time_before_current_active_interval(session) -> None:
    service = PersonaService(session)
    active_at = datetime(2026, 1, 2, tzinfo=UTC)
    proposal = await service.propose_overlay("humor", 0.05, EVIDENCE)
    active = await service.activate(proposal.id, actor="user", at=active_at)

    with pytest.raises(HTTPException) as invalid_time:
        await service.rollback(
            "humor",
            proposal.version,
            actor="user",
            at=active_at - timedelta(microseconds=1),
        )

    assert_http_error(invalid_time, 409)
    await session.refresh(active)
    assert active.state == "active"
    assert active.valid_to is None


@pytest.mark.asyncio
async def test_overlay_database_rejects_invalid_interval_and_adaptive_delta(
    session,
) -> None:
    invalid_interval = PersonaOverlayVersion(
        trait="invalid_interval",
        version=1,
        target=0.1,
        delta=0.1,
        state="rolled_back",
        evidence_message_ids=EVIDENCE,
        actor="user",
        valid_from=None,
        valid_to=datetime(2026, 1, 1, tzinfo=UTC),
    )
    with pytest.raises(IntegrityError):
        async with session.begin_nested():
            session.add(invalid_interval)
            await session.flush()

    invalid_adaptive_delta = PersonaOverlayVersion(
        trait="invalid_adaptive_delta",
        version=1,
        target=0.5,
        delta=0.5,
        state="proposed",
        evidence_message_ids=EVIDENCE,
        actor="adaptive",
    )
    with pytest.raises(IntegrityError):
        async with session.begin_nested():
            session.add(invalid_adaptive_delta)
            await session.flush()

    count = await session.scalar(
        select(func.count()).select_from(PersonaOverlayVersion)
    )
    assert count == 0


def test_persona_postgresql_lock_and_partial_index_contracts() -> None:
    assert "pg_advisory_xact_lock" in PERSONA_ADVISORY_LOCK
    assert "FOR UPDATE" in str(
        select(PersonaCoreVersion)
        .with_for_update()
        .compile(dialect=postgresql.dialect())
    )
    assert "FOR UPDATE" in str(
        select(PersonaOverlayVersion)
        .with_for_update()
        .compile(dialect=postgresql.dialect())
    )

    core_index = next(
        index
        for index in PersonaCoreVersion.__table__.indexes
        if index.name == "uq_current_persona_core"
    )
    overlay_index = next(
        index
        for index in PersonaOverlayVersion.__table__.indexes
        if index.name == "uq_current_persona_overlay_trait"
    )
    core_ddl = str(CreateIndex(core_index).compile(dialect=postgresql.dialect()))
    overlay_ddl = str(CreateIndex(overlay_index).compile(dialect=postgresql.dialect()))
    assert "WHERE is_current" in core_ddl
    assert "WHERE state = 'active' AND valid_to IS NULL" in overlay_ddl

    bound = SimpleNamespace(dialect=postgresql.dialect())
    service = PersonaService(
        cast(AsyncSession, SimpleNamespace(bind=bound))
    )
    assert "FOR UPDATE" in str(
        service._current_core_statement().compile(dialect=postgresql.dialect())
    )
    assert "FOR UPDATE" in str(
        service._active_statement("warmth").compile(
            dialect=postgresql.dialect()
        )
    )
    assert "FOR UPDATE" in str(
        service._overlay_by_id_statement(
            UUID("00000000-0000-0000-0000-000000000000")
        ).compile(dialect=postgresql.dialect())
    )


@pytest.mark.asyncio
async def test_persona_mutations_call_production_lock_helpers(session) -> None:
    service = PersonaService(session)
    core_lock = AsyncMock(wraps=service._lock_core)
    service._lock_core = core_lock
    await service.update_core({"voice": "warm"}, actor="user")
    core_lock.assert_awaited_once()

    trait_lock = AsyncMock(wraps=service._lock_trait)
    service._lock_trait = trait_lock
    proposal = await service.propose_overlay("humor", 0.05, EVIDENCE)
    await service.activate(
        proposal.id,
        actor="user",
        at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert trait_lock.await_count == 2


@pytest.mark.asyncio
async def test_persona_postgresql_lock_helper_executes_advisory_sql() -> None:
    class RecordingSession:
        bind = SimpleNamespace(dialect=postgresql.dialect())

        def __init__(self) -> None:
            self.calls: list[tuple[object, dict[str, str]]] = []

        async def execute(self, statement, parameters):
            self.calls.append((statement, parameters))

    recording = RecordingSession()
    service = PersonaService(cast(AsyncSession, recording))

    await service._lock_trait("warmth")

    assert len(recording.calls) == 1
    statement, parameters = recording.calls[0]
    assert "pg_advisory_xact_lock" in str(statement)
    assert parameters == {"key": "persona:trait:warmth"}


@pytest.mark.asyncio
async def test_audit_is_append_only_and_contains_only_allowlisted_references(session) -> None:
    service = PersonaService(session)
    await service.update_core(
        {"private_memory": "must-not-be-copied"},
        diff={"private_memory": {"to": "must-not-be-copied"}},
        reason="reason may contain user text",
        actor="user",
    )
    event = (await service.audit())[0]
    allowed_columns = {
        "id",
        "action",
        "actor",
        "core_version_id",
        "overlay_version_id",
        "trait",
        "created_at",
    }
    assert set(PersonaAuditEvent.__table__.columns.keys()) == allowed_columns

    event_count = await session.scalar(select(func.count()).select_from(PersonaAuditEvent))
    assert event_count == 1
    assert event.core_version_id is not None
    assert event.overlay_version_id is None
    assert event.trait is None

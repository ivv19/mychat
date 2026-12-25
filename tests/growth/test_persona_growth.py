from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.chat.models import ChatMessage, Conversation
from mychat.growth.models import GrowthEvent
from mychat.growth.persona_growth import GROWTH_TRAITS, PersonaGrowthRunner
from mychat.persona.models import PersonaAuditEvent, PersonaOverlayVersion
from mychat.persona.service import PersonaService
from mychat.providers.types import (
    ProviderEvent,
    ProviderRequest,
    ProviderUsage,
)

START = datetime(2026, 8, 13, 12, 0, tzinfo=UTC)
USAGE = ProviderUsage(
    cache_hit_input_tokens=100,
    cache_miss_input_tokens=200,
    completion_tokens=50,
    reasoning_tokens=0,
    total_tokens=350,
)


class FakeProvider:
    def __init__(self, text: str) -> None:
        self.text = text

    async def stream(self, request: ProviderRequest):
        del request
        yield ProviderEvent(kind="text_delta", text=self.text)
        yield ProviderEvent(kind="usage", usage=USAGE)
        yield ProviderEvent(kind="done", finish_reason="stop")


class RaisingProvider(FakeProvider):
    async def stream(self, request: ProviderRequest):
        del request
        yield ProviderEvent(kind="done", finish_reason="stop")
        raise RuntimeError("provider down")


async def seed_conversation(session: AsyncSession, *, count: int = 3) -> list[str]:
    conversation = Conversation(mode="companion")
    session.add(conversation)
    await session.flush()
    ids: list[str] = []
    for index in range(count):
        message = ChatMessage(
            conversation_id=conversation.id,
            role="user" if index % 2 == 0 else "assistant",
            content=f"message text {index} about shared interests",
            client_at=START - timedelta(hours=count - index),
            timezone="UTC",
            created_at=START - timedelta(hours=count - index),
        )
        session.add(message)
        await session.flush()
        ids.append(str(message.id))
    await session.commit()
    return ids


def make_runner(*, provider=None, clock=None) -> PersonaGrowthRunner:
    # run_if_due receives the session directly; the factory is unused in tests.
    return PersonaGrowthRunner(
        None,  # type: ignore[arg-type]
        provider=provider,
        local_model="deepseek-v4-flash" if provider is not None else None,
        timezone="UTC",
        clock=clock,
    )


def decision_json(ids: list[str], *, trait: str = "curiosity", strength: float = 0.05) -> str:
    return json.dumps(
        {
            "propose": True,
            "trait": trait,
            "direction": "increase",
            "strength": strength,
            "reason": "重复出现的好奇追问",
            "evidence_ids": ids[:3],
        },
        ensure_ascii=False,
    )


@pytest.mark.asyncio
async def test_runner_proposes_and_auto_activates_tiny_drift(session) -> None:
    ids = await seed_conversation(session)
    runner = make_runner(
        provider=FakeProvider(decision_json(ids)),
        clock=lambda: START,
    )

    event = await runner.run_if_due(session, START)

    assert event is not None
    assert event.kind == "persona_growth"
    assert event.detail["activated"] is True
    assert event.detail["trait"] == "curiosity"
    assert event.detail["delta"] == pytest.approx(0.05)
    assert event.total_tokens == 350

    overlay = await session.scalar(
        select(PersonaOverlayVersion).where(
            PersonaOverlayVersion.trait == "curiosity"
        )
    )
    assert overlay is not None
    assert overlay.state == "active"
    assert overlay.actor == "adaptive"
    assert overlay.target == pytest.approx(0.05)
    audit = (
        await session.scalars(
            select(PersonaAuditEvent).order_by(PersonaAuditEvent.created_at)
        )
    ).all()
    assert [item.action for item in audit] == [
        "overlay_proposed",
        "overlay_auto_activated",
    ]
    assert audit[1].actor == "adaptive"

    # Once per day: a second call in the same day does nothing.
    assert await runner.run_if_due(session, START) is None


@pytest.mark.asyncio
async def test_runner_leaves_large_drift_as_proposal(session) -> None:
    ids = await seed_conversation(session)
    runner = make_runner(
        provider=FakeProvider(decision_json(ids, strength=0.10)),
        clock=lambda: START,
    )

    event = await runner.run_if_due(session, START)

    assert event is not None
    assert event.detail["activated"] is False
    overlay = await session.scalar(
        select(PersonaOverlayVersion).where(
            PersonaOverlayVersion.trait == "curiosity"
        )
    )
    assert overlay.state == "proposed"
    assert overlay.target == pytest.approx(0.10)


@pytest.mark.asyncio
async def test_runner_skips_when_model_says_no_signal(session) -> None:
    ids = await seed_conversation(session)
    del ids
    runner = make_runner(
        provider=FakeProvider('{"propose": false}'),
        clock=lambda: START,
    )

    event = await runner.run_if_due(session, START)

    assert event is not None
    assert event.kind == "persona_growth"
    assert event.detail["proposed"] is False
    assert (
        await session.scalar(select(PersonaOverlayVersion).limit(1))
    ) is None


@pytest.mark.asyncio
async def test_runner_requires_real_evidence_ids(session) -> None:
    await seed_conversation(session)
    runner = make_runner(
        provider=FakeProvider(decision_json(["fake-1", "fake-2", "fake-3"])),
        clock=lambda: START,
    )

    event = await runner.run_if_due(session, START)

    assert event is not None
    assert event.detail["proposed"] is False
    assert event.detail["reason"] == "insufficient evidence"


@pytest.mark.asyncio
async def test_runner_records_error_event_when_provider_fails(session) -> None:
    await seed_conversation(session)
    runner = make_runner(provider=RaisingProvider("boom"), clock=lambda: START)

    event = await runner.run_if_due(session, START)

    assert event is not None
    assert event.kind == "persona_error"
    assert "provider down" in event.detail["error"]


@pytest.mark.asyncio
async def test_trait_taxonomy_is_closed(session) -> None:
    assert len(GROWTH_TRAITS) == 8
    assert set(GROWTH_TRAITS) == {
        "playfulness",
        "curiosity",
        "warmth",
        "directness",
        "expressiveness",
        "reflectiveness",
        "independence",
        "patience",
    }


@pytest.mark.asyncio
async def test_auto_activate_rejects_user_proposals_and_large_deltas(session) -> None:
    service = PersonaService(session)
    proposal = await service.propose_overlay(
        "warmth",
        0.10,
        ["message-1", "message-2", "message-3"],
        actor="adaptive",
    )
    with pytest.raises(HTTPException) as too_large:
        await service.auto_activate(proposal.id, at=START)
    assert too_large.value.status_code == 409

    user_proposal = await service.propose_overlay(
        "directness",
        0.05,
        ["message-4", "message-5", "message-6"],
        actor="adaptive",
    )
    user_proposal.actor = "user"
    await session.flush()
    with pytest.raises(HTTPException) as forbidden:
        await service.auto_activate(user_proposal.id, at=START)
    assert forbidden.value.status_code == 403

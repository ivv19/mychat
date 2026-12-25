from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime
from inspect import signature

import pytest
from fastapi import HTTPException

from mychat.chat.prompt import PromptAssembler
from mychat.chat.service import ChatTurnService, PreparedTurn
from mychat.memory.service import MemoryService
from mychat.providers.registry import ProviderRegistry
from mychat.providers.router import ModelRouter
from mychat.providers.types import (
    ProviderEvent,
    ProviderMessage,
    ProviderRequest,
    ProviderToolDefinition,
)


class StubProvider:
    def __init__(self, name: str) -> None:
        self.name = name

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        del request
        if False:
            yield ProviderEvent(kind="done")


class RecordingRouter(ModelRouter):
    def __init__(
        self, registry: ProviderRegistry, order: list[object]
    ) -> None:
        super().__init__(registry=registry)
        self.order = order
        self.calls: list[dict[str, object]] = []

    def route(self, **kwargs):  # type: ignore[no-untyped-def]
        self.order.append("route")
        self.calls.append(dict(kwargs))
        return super().route(**kwargs)


class RecordingAssembler(PromptAssembler):
    def __init__(self, order: list[object]) -> None:
        super().__init__()
        self.order = order
        self.trusts: list[str] = []

    def assemble(self, **kwargs):  # type: ignore[no-untyped-def]
        self.order.append("assemble")
        self.trusts.append(kwargs["trust"])
        return super().assemble(**kwargs)


def hybrid_registry() -> ProviderRegistry:
    registry = ProviderRegistry()
    registry.register(
        StubProvider("local_llama"),
        models=("local-qwen3-8b",),
    )
    registry.register(StubProvider("deepseek"))
    registry.register(StubProvider("kimi"))
    return registry


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "expected_cloud_safe", "expected_trust"),
    [
        ("local-qwen3-8b", False, "local"),
        ("deepseek-v4-pro", True, "cloud"),
    ],
)
async def test_route_precedes_recall_and_authoritatively_sets_privacy_and_budget(
    session,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    expected_cloud_safe: bool,
    expected_trust: str,
) -> None:
    order: list[object] = []
    recall_boundaries: list[bool] = []

    async def recording_recall(
        self: MemoryService,
        query: str,
        limit: int = 8,
        cloud_safe: bool = True,
        *,
        trace=None,
    ):
        del self, query, limit, trace
        order.append("recall")
        recall_boundaries.append(cloud_safe)
        return []

    monkeypatch.setattr(MemoryService, "recall", recording_recall)
    registry = hybrid_registry()
    model_router = RecordingRouter(registry, order)
    assembler = RecordingAssembler(order)
    service = ChatTurnService(
        session,
        user_timezone="UTC",
        provider_registry=registry,
        model_router=model_router,
        prompt_assembler=assembler,
    )
    seed = await service.persist_user(
        conversation_id=None,
        message="route only this current message",
        client_at=datetime(2026, 7, 28, tzinfo=UTC),
        timezone="UTC",
        mode="work",
    )
    tools = (
        ProviderToolDefinition(
            name="lookup",
            description="read",
            parameters={"type": "object"},
        ),
    )

    turn = await service.prepare(
        seed,
        request_id=f"route-{expected_trust}",
        complexity=None,
        model=model,
        cloud_allowed=True,
        thinking=True,
        reasoning_effort="low",
        max_output_tokens=32,
        tools=tools,
    )

    assert order[:3] == ["route", "recall", "assemble"]
    assert recall_boundaries == [expected_cloud_safe]
    assert assembler.trusts == [expected_trust]
    assert model_router.calls == [
        {
            "mode": "work",
            "current_message": "route only this current message",
            "available_models": registry.available_models,
            "complexity": None,
            "model": model,
            "cloud_allowed": True,
            "tools_present": True,
            "thinking": True,
            "reasoning_effort": "low",
        }
    ]
    assert turn.route.model == model
    assert turn.route.trust == expected_trust
    assert turn.request.model == turn.route.model
    assert turn.request.reasoning_effort == "low"
    assert turn.reservation.record.provider == turn.route.provider
    assert turn.reservation.record.model == turn.route.model
    assert turn.reservation.record.provider_request_id == turn.request.request_id
    assert turn.reservation.soft_warning is False


@pytest.mark.asyncio
async def test_prepare_has_no_forgeable_provider_or_budget_boundary_and_unavailable_is_503(
    session,
) -> None:
    parameters = signature(ChatTurnService.prepare).parameters
    assert "provider_name" not in parameters
    assert "trust" not in parameters
    assert "enforce_cloud_limit" not in parameters

    registry = ProviderRegistry()
    service = ChatTurnService(
        session,
        user_timezone="UTC",
        provider_registry=registry,
        model_router=ModelRouter(registry=registry),
    )
    seed = await service.persist_user(
        conversation_id=None,
        message="private text must not enter an error",
        client_at=datetime(2026, 7, 28, tzinfo=UTC),
        timezone="UTC",
        mode="work",
    )

    with pytest.raises(HTTPException) as unavailable:
        await service.prepare(
            seed,
            request_id="unavailable",
            complexity=None,
            model="local-qwen3-8b",
            cloud_allowed=False,
            thinking=None,
            reasoning_effort=None,
            max_output_tokens=16,
        )

    assert unavailable.value.status_code == 503
    assert unavailable.value.detail == "Selected model is unavailable"
    assert "private text" not in unavailable.value.detail


@pytest.mark.asyncio
async def test_prepared_turn_rejects_route_request_and_reservation_mismatches(
    session,
) -> None:
    registry = hybrid_registry()
    service = ChatTurnService(
        session,
        user_timezone="UTC",
        provider_registry=registry,
        model_router=ModelRouter(registry=registry),
    )
    seed = await service.persist_user(
        conversation_id=None,
        message="validate frozen attempt",
        client_at=datetime(2026, 7, 28, tzinfo=UTC),
        timezone="UTC",
        mode="work",
    )
    turn = await service.prepare(
        seed,
        request_id="consistent-attempt",
        complexity=None,
        model="local-qwen3-8b",
        cloud_allowed=True,
        thinking=None,
        reasoning_effort=None,
        max_output_tokens=16,
    )
    mismatched_request = ProviderRequest(
        request_id="different-request",
        model=turn.request.model,
        messages=(ProviderMessage(role="user", content="x"),),
    )

    with pytest.raises(ValueError, match="request"):
        replace(turn, request=mismatched_request)

    turn.reservation.record.provider = "deepseek"
    with pytest.raises(ValueError, match="reservation"):
        PreparedTurn(
            seed=turn.seed,
            intent=turn.intent,
            route=turn.route,
            request=turn.request,
            reservation=turn.reservation,
        )

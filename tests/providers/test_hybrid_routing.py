from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import FrozenInstanceError

import pytest

from mychat.providers.registry import ProviderRegistry
from mychat.providers.router import (
    ModelRouter,
    ModelUnavailableError,
    RouteDecision,
)
from mychat.providers.types import ProviderEvent, ProviderRequest


UNSUPPORTED_CATALOG_MODEL_MESSAGE = (
    "Unsupported model; choose one of: mychat-auto, local-qwen3-8b, "
    "local-qwen3-4b, deepseek-v4-flash, deepseek-v4-pro, kimi-k3"
)


class StubProvider:
    def __init__(self, name: str) -> None:
        self.name = name

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        if False:
            yield ProviderEvent(kind="done")


def test_route_decision_is_frozen_and_exposes_auditable_boundary() -> None:
    decision = ModelRouter().route(
        current_message="hello",
        mode="work",
        model="local-qwen3-8b",
        available_models={"local-qwen3-8b"},
    )

    assert (
        decision.provider,
        decision.model,
        decision.trust,
        decision.source,
        decision.reason,
        decision.thinking,
        decision.reasoning_effort,
    ) == (
        "local_llama",
        "local-qwen3-8b",
        "local",
        "explicit_model",
        "explicit_model",
        False,
        None,
    )
    with pytest.raises(FrozenInstanceError):
        decision.model = "deepseek-v4-pro"  # type: ignore[misc]


def test_route_decision_rejects_inconsistent_or_open_ended_metadata() -> None:
    with pytest.raises(ValueError, match="provider and trust"):
        RouteDecision(
            provider="kimi",
            model="local-qwen3-8b",
            trust="cloud",
            source="explicit_model",
            reason="explicit_model",
            thinking=False,
            reasoning_effort=None,
        )
    with pytest.raises(ValueError, match="source and reason"):
        RouteDecision(
            provider="deepseek",
            model="deepseek-v4-pro",
            trust="cloud",
            source="auto",
            reason="model_output_said_so",
            thinking=False,
            reasoning_effort=None,
        )


def test_explicit_model_wins_and_mychat_auto_uses_policy() -> None:
    available = {
        "local-qwen3-8b",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
        "kimi-k3",
    }
    explicit = ModelRouter().route(
        current_message="hello",
        mode="companion",
        complexity="simple",
        model="deepseek-v4-pro",
        available_models=available,
    )
    automatic = ModelRouter().route(
        current_message="hello",
        mode="work",
        model="mychat-auto",
        available_models=available,
    )

    assert explicit.model == "deepseek-v4-pro"
    assert explicit.source == "explicit_model"
    assert explicit.reason == "explicit_model"
    assert automatic.model == "local-qwen3-8b"
    assert automatic.source == "auto"
    assert automatic.reason == "auto_simple_local"


def test_explicit_unavailable_or_unknown_models_fail_closed() -> None:
    router = ModelRouter()

    with pytest.raises(ValueError) as unavailable:
        router.route(
            current_message="private prompt that must not be echoed",
            mode="work",
            model="local-qwen3-8b",
            available_models=set(),
        )
    with pytest.raises(ValueError) as unknown:
        router.route(
            current_message="another private prompt",
            mode="work",
            model="attacker-controlled",
            available_models={"local-qwen3-8b"},
        )

    assert str(unavailable.value) == "Selected model is unavailable"
    assert isinstance(unavailable.value, ModelUnavailableError)
    assert str(unknown.value) == UNSUPPORTED_CATALOG_MODEL_MESSAGE
    assert "private prompt" not in str(unavailable.value)
    assert "attacker-controlled" not in str(unknown.value)


def test_cloud_disallowed_never_selects_cloud_and_empty_availability_fails() -> None:
    router = ModelRouter()

    local = router.route(
        current_message="analyze this",
        mode="work",
        complexity="complex",
        available_models={"local-qwen3-4b", "deepseek-v4-pro"},
        cloud_allowed=False,
    )
    assert local.model == "local-qwen3-4b"
    assert local.trust == "local"
    assert local.source == "auto"
    assert local.reason == "cloud_disallowed_local"

    with pytest.raises(ValueError) as explicit_cloud:
        router.route(
            current_message="sensitive",
            mode="work",
            model="deepseek-v4-pro",
            available_models={"local-qwen3-8b", "deepseek-v4-pro"},
            cloud_allowed=False,
        )
    with pytest.raises(ValueError) as no_local:
        router.route(
            current_message="secret that cannot appear in errors",
            mode="work",
            available_models=set(),
            cloud_allowed=False,
        )

    assert str(explicit_cloud.value) == "Cloud models are disabled for this request"
    assert str(no_local.value) == "No local model is available"
    assert "secret" not in str(no_local.value)


def test_explicit_complexity_routes_simple_locally_and_complex_to_deepseek() -> None:
    available = {
        "local-qwen3-8b",
        "local-qwen3-4b",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
        "kimi-k3",
    }
    router = ModelRouter()

    simple = router.route(
        current_message="question",
        mode="work",
        complexity="simple",
        available_models=available,
    )
    complex_route = router.route(
        current_message="question",
        mode="work",
        complexity="complex",
        available_models=available,
    )

    assert (simple.model, simple.source, simple.reason) == (
        "local-qwen3-8b",
        "explicit_complexity",
        "explicit_simple_local",
    )
    assert (complex_route.model, complex_route.source, complex_route.reason) == (
        "deepseek-v4-pro",
        "explicit_complexity",
        "explicit_complex_cloud",
    )


def test_auto_score_is_deterministic_auditable_and_never_selects_kimi() -> None:
    available = {
        "local-qwen3-8b",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
        "kimi-k3",
    }
    router = ModelRouter()

    simple = router.route(
        current_message="今天过得怎么样？",
        mode="companion",
        available_models=available,
    )
    complex_route = router.route(
        current_message=(
            "请分析并调试下面代码，给出三个修改步骤：\n"
            "```python\nresult = process(data)\n```"
        ),
        mode="work",
        tools_present=True,
        available_models=available,
    )
    only_kimi_cloud = router.route(
        current_message="请分析复杂架构",
        mode="work",
        tools_present=True,
        available_models={"local-qwen3-8b", "kimi-k3"},
    )

    assert (simple.model, simple.reason) == (
        "local-qwen3-8b",
        "auto_simple_local",
    )
    assert (complex_route.model, complex_route.reason) == (
        "deepseek-v4-pro",
        "auto_complex_cloud",
    )
    assert complex_route.source == "auto"
    assert only_kimi_cloud.model == "local-qwen3-8b"
    assert only_kimi_cloud.reason == "auto_complex_local_fallback"


def test_auto_uses_deepseek_when_local_is_unavailable() -> None:
    router = ModelRouter()

    simple = router.route(
        current_message="hello",
        mode="work",
        available_models={"deepseek-v4-flash", "deepseek-v4-pro"},
    )
    complex_route = router.route(
        current_message="analyze and debug this architecture",
        mode="work",
        tools_present=True,
        available_models={"deepseek-v4-flash", "deepseek-v4-pro"},
    )

    assert (simple.model, simple.reason) == (
        "deepseek-v4-flash",
        "auto_simple_cloud_fallback",
    )
    assert (complex_route.model, complex_route.reason) == (
        "deepseek-v4-pro",
        "auto_complex_cloud",
    )


def test_thinking_policy_is_validated_per_catalog_model() -> None:
    router = ModelRouter()

    kimi = router.route(
        current_message="long context",
        mode="work",
        model="kimi-k3",
        available_models={"kimi-k3"},
    )
    assert kimi.thinking is True
    assert kimi.reasoning_effort == "max"

    with pytest.raises(ValueError, match="requires thinking"):
        router.route(
            current_message="long context",
            mode="work",
            model="kimi-k3",
            available_models={"kimi-k3"},
            thinking=False,
        )
    low = router.route(
        current_message="work",
        mode="work",
        model="deepseek-v4-pro",
        available_models={"deepseek-v4-pro"},
        thinking=True,
        reasoning_effort="low",
    )
    assert low.reasoning_effort == "low"

    deepseek = router.route(
        current_message="work",
        mode="work",
        model="deepseek-v4-pro",
        available_models={"deepseek-v4-pro"},
    )
    assert deepseek.thinking is False
    assert deepseek.reasoning_effort is None


def test_registry_routes_from_concrete_model_bindings() -> None:
    local = StubProvider("local_llama")
    deepseek = StubProvider("deepseek")
    registry = ProviderRegistry()
    registry.register(local, models=("local-qwen3-8b",))
    registry.register(deepseek)

    decision = ModelRouter(registry=registry).route(
        current_message="hello",
        mode="work",
    )

    assert decision.model == "local-qwen3-8b"
    assert registry.available_models == frozenset(
        {
            "local-qwen3-8b",
            "deepseek-v4-flash",
            "deepseek-v4-pro",
        }
    )
    assert registry.resolve_model("local-qwen3-8b").provider is local
    assert registry.resolve_model("local-qwen3-4b").available is False


def test_registry_requires_one_exact_local_model_binding() -> None:
    registry = ProviderRegistry()
    local = StubProvider("local_llama")

    with pytest.raises(ValueError, match="exactly one concrete local model"):
        registry.register(local)
    with pytest.raises(ValueError, match="exactly one concrete local model"):
        registry.register(
            local,
            models=("local-qwen3-8b", "local-qwen3-4b"),
        )


def test_registry_validates_provider_model_ownership() -> None:
    registry = ProviderRegistry()

    with pytest.raises(ValueError, match="does not own"):
        registry.register(
            StubProvider("deepseek"),
            models=("kimi-k3",),
        )
    with pytest.raises(ValueError, match="does not own"):
        registry.register(
            StubProvider("kimi"),
            models=("deepseek-v4-pro",),
        )
    with pytest.raises(ValueError, match="Unsupported model") as unknown:
        registry.register(
            StubProvider("deepseek"),
            models=("attacker-controlled",),  # type: ignore[arg-type]
        )
    assert "attacker-controlled" not in str(unknown.value)


def test_router_validates_boolean_and_availability_inputs_without_echoing() -> None:
    router = ModelRouter()

    with pytest.raises(ValueError, match="cloud_allowed"):
        router.route(
            current_message="private",
            mode="work",
            cloud_allowed="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="tools_present"):
        router.route(
            current_message="private",
            mode="work",
            tools_present=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError) as invalid_available:
        router.route(
            current_message="private",
            mode="work",
            available_models={"attacker-controlled"},
        )
    assert str(invalid_available.value) == UNSUPPORTED_CATALOG_MODEL_MESSAGE

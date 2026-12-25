from __future__ import annotations

from dataclasses import FrozenInstanceError
from collections.abc import AsyncIterator

import pytest

from mychat.providers.catalog import MODEL_CATALOG, ModelSpec
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import ProviderEvent, ProviderRequest


EXPECTED_MODEL_IDS = {
    "mychat-auto",
    "local-qwen3-8b",
    "local-qwen3-4b",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
    "kimi-k3",
}


class StubProvider:
    def __init__(self, name: str) -> None:
        self.name = name

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        if False:
            yield ProviderEvent(kind="done")


def test_default_catalog_is_closed_and_declares_routing_capabilities() -> None:
    assert set(MODEL_CATALOG.model_ids) == EXPECTED_MODEL_IDS

    auto = MODEL_CATALOG.get("mychat-auto")
    assert auto.provider == "router"
    assert auto.trust == "derived"
    assert auto.context_window_tokens is None
    assert auto.availability_required is False

    local = MODEL_CATALOG.get("local-qwen3-8b")
    assert local.provider == "local_llama"
    assert local.trust == "local"
    assert local.context_window_tokens == 8192
    assert local.supports_tools is True
    assert local.thinking_policy == "optional"
    assert local.availability_required is True

    kimi = MODEL_CATALOG.get("kimi-k3")
    assert kimi.provider == "kimi"
    assert kimi.trust == "cloud"
    assert kimi.context_window_tokens == 1_048_576
    assert kimi.supports_tools is True
    assert kimi.thinking_policy == "required"


def test_catalog_and_specs_are_immutable_and_unknown_models_fail_closed() -> None:
    spec = MODEL_CATALOG.get("deepseek-v4-pro")

    with pytest.raises(FrozenInstanceError):
        spec.provider = "kimi"  # type: ignore[misc]
    with pytest.raises(TypeError):
        MODEL_CATALOG.specs["attacker-model"] = spec  # type: ignore[index]
    with pytest.raises(ValueError, match="Unsupported model") as error:
        MODEL_CATALOG.get("attacker-controlled")

    assert "attacker-controlled" not in str(error.value)


def test_model_spec_rejects_inconsistent_or_open_ended_metadata() -> None:
    with pytest.raises(ValueError, match="model_id"):
        ModelSpec(
            model_id="attacker-model",  # type: ignore[arg-type]
            provider="deepseek",
            trust="cloud",
            context_window_tokens=131_072,
            supports_tools=True,
            thinking_policy="optional",
            availability_required=True,
        )

    with pytest.raises(ValueError, match="router"):
        ModelSpec(
            model_id="mychat-auto",
            provider="deepseek",
            trust="derived",
            context_window_tokens=None,
            supports_tools=True,
            thinking_policy="optional",
            availability_required=False,
        )

    with pytest.raises(ValueError, match="context_window_tokens"):
        ModelSpec(
            model_id="local-qwen3-8b",
            provider="local_llama",
            trust="local",
            context_window_tokens=True,  # type: ignore[arg-type]
            supports_tools=True,
            thinking_policy="optional",
            availability_required=True,
        )


def test_public_metadata_is_safe_and_cannot_mutate_the_catalog() -> None:
    first = MODEL_CATALOG.list_public()
    second = MODEL_CATALOG.list_public()

    assert first is not second
    assert first[0] is not second[0]
    assert {item["id"] for item in first} == EXPECTED_MODEL_IDS
    assert all(
        set(item)
        == {
            "id",
            "provider",
            "trust",
            "context_window_tokens",
            "supports_tools",
            "thinking_policy",
            "availability_required",
        }
        for item in first
    )
    assert not any(
        forbidden in item
        for item in first
        for forbidden in ("endpoint", "base_url", "api_key", "key", "secret")
    )

    first[0]["provider"] = "attacker-controlled"
    assert MODEL_CATALOG.get("mychat-auto").provider == "router"
    assert MODEL_CATALOG.list_public()[0]["provider"] == "router"


def test_empty_registry_starts_and_reports_known_providers_unavailable() -> None:
    registry = ProviderRegistry()

    for name in ("local_llama", "deepseek", "kimi"):
        resolution = registry.get(name)
        assert resolution.name == name
        assert resolution.available is False
        assert resolution.provider is None

    assert registry.list_availability() == {
        "local_llama": False,
        "deepseek": False,
        "kimi": False,
    }


def test_registry_registers_and_resolves_a_provider_by_closed_name() -> None:
    provider = StubProvider("deepseek")
    registry = ProviderRegistry()

    registry.register(provider)
    resolution = registry.resolve("deepseek")

    assert resolution.name == "deepseek"
    assert resolution.available is True
    assert resolution.provider is provider
    assert registry.list_availability()["deepseek"] is True

    with pytest.raises(FrozenInstanceError):
        resolution.available = False  # type: ignore[misc]


def test_registry_rejects_duplicate_router_unknown_and_mismatched_providers() -> None:
    provider = StubProvider("deepseek")
    registry = ProviderRegistry((provider,))

    with pytest.raises(ValueError, match="already registered"):
        registry.register(provider)

    with pytest.raises(ValueError, match="catalog-only"):
        registry.register(StubProvider("router"))
    with pytest.raises(ValueError, match="Unsupported provider") as unknown_register:
        registry.register(StubProvider("attacker-controlled"))
    with pytest.raises(ValueError, match="Unsupported provider") as unknown_get:
        registry.get("attacker-controlled")

    assert "attacker-controlled" not in str(unknown_register.value)
    assert "attacker-controlled" not in str(unknown_get.value)


def test_registry_rejects_objects_that_do_not_implement_provider_port() -> None:
    registry = ProviderRegistry()

    with pytest.raises(ValueError, match="ProviderPort"):
        registry.register(object())  # type: ignore[arg-type]


def test_registry_fails_closed_for_non_text_provider_names() -> None:
    registry = ProviderRegistry()

    with pytest.raises(ValueError, match="Unsupported provider"):
        registry.get([])  # type: ignore[arg-type]

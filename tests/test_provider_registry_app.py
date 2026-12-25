from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings
from mychat.providers.offline import OfflineProvider
from mychat.providers.registry import ProviderRegistry
from mychat.providers.router import ModelRouter, ModelUnavailableError
from mychat.providers.types import ProviderEvent, ProviderRequest


class InjectedDeepSeek:
    name = "deepseek"

    def __init__(self) -> None:
        self.close_calls = 0

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        del request
        if False:
            yield ProviderEvent(kind="done")

    async def aclose(self) -> None:
        self.close_calls += 1


def settings(**overrides: object) -> Settings:
    return Settings(
        environment="test",
        database_url="sqlite+aiosqlite:///:memory:",
        user_timezone="UTC",
        _env_file=None,
        **overrides,
    )


def test_no_keys_and_disabled_local_builds_an_empty_offline_registry() -> None:
    app = create_app(settings())

    assert app.state.provider_registry.available_models == frozenset()
    assert not hasattr(app.state, "provider")
    assert isinstance(app.state.model_router, ModelRouter)
    with pytest.raises(ModelUnavailableError):
        app.state.model_router.route(
            mode="work",
            current_message="hello",
        )
    assert app.state.provider_clients == ()


def test_compatibility_provider_is_closed_catalog_only_and_never_app_owned() -> None:
    provider = InjectedDeepSeek()
    app = create_app(settings(), provider=provider)

    assert app.state.provider_registry.available_models == frozenset(
        {"deepseek-v4-flash", "deepseek-v4-pro"}
    )
    assert (
        app.state.provider_registry.resolve_model("deepseek-v4-pro").provider
        is provider
    )

    with pytest.raises(ValueError, match="provider_registry"):
        create_app(
            settings(),
            provider=provider,
            provider_registry=ProviderRegistry(),
        )
    with pytest.raises(ValueError, match="catalog"):
        create_app(settings(), provider=OfflineProvider())


@pytest.mark.asyncio
async def test_configured_providers_bind_exact_models_and_owned_clients_are_direct_and_closed() -> None:
    app = create_app(
        settings(
            deepseek_api_key="deepseek-secret",
            kimi_api_key="kimi-secret",
            local_llama_enabled=True,
            local_llama_model_id="local-qwen3-4b",
            local_llama_upstream_model="private-upstream-alias",
        )
    )

    assert app.state.provider_registry.available_models == frozenset(
        {
            "local-qwen3-4b",
            "deepseek-v4-flash",
            "deepseek-v4-pro",
            "kimi-k3",
        }
    )
    assert (
        app.state.provider_registry.resolve_model("deepseek-v4-pro").available
        is True
    )
    complex_route = app.state.model_router.route(
        mode="work",
        current_message="deep analysis please",
        complexity="complex",
    )
    assert complex_route.provider == "deepseek"
    assert complex_route.model == "deepseek-v4-pro"
    clients = app.state.provider_clients
    assert len(clients) == 1
    assert all(isinstance(client, httpx.AsyncClient) for client in clients)
    assert all(client.trust_env is False for client in clients)
    assert all(client.follow_redirects is False for client in clients)
    local = app.state.provider_registry.resolve_model(
        "local-qwen3-4b"
    ).provider
    assert local is not None
    local_client = local._client  # type: ignore[attr-defined]
    assert local_client.trust_env is False
    assert local_client.follow_redirects is False
    kimi = app.state.provider_registry.resolve_model("kimi-k3").provider
    assert kimi is not None
    kimi_client = kimi._client  # type: ignore[attr-defined]
    assert kimi_client not in clients
    assert kimi_client.trust_env is False
    assert kimi_client.follow_redirects is False

    async with app.router.lifespan_context(app):
        pass

    assert all(client.is_closed for client in clients)
    assert local_client.is_closed is True
    assert kimi_client.is_closed is True


@pytest.mark.asyncio
async def test_injected_provider_lifecycle_remains_owned_by_the_caller() -> None:
    provider = InjectedDeepSeek()
    app = create_app(settings(), provider=provider)

    async with app.router.lifespan_context(app):
        pass

    assert provider.close_calls == 0

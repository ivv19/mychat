from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from mychat.app import create_app
from mychat.config import Settings
from mychat.providers.catalog import MODEL_CATALOG
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import ProviderEvent, ProviderRequest


class NoNetworkProvider:
    def __init__(self, name: str) -> None:
        self.name = name
        self.stream_calls = 0

    async def stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[ProviderEvent]:
        del request
        self.stream_calls += 1
        raise AssertionError("the model catalog endpoint must not probe providers")
        yield ProviderEvent(kind="done")


@pytest.mark.asyncio
async def test_models_endpoint_is_closed_ordered_passive_and_secret_free() -> None:
    local = NoNetworkProvider("local_llama")
    deepseek = NoNetworkProvider("deepseek")
    registry = ProviderRegistry()
    registry.register(local, models=("local-qwen3-8b",))
    registry.register(deepseek)
    app = create_app(
        Settings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            local_llama_base_url="http://172.20.0.8:8080/v1",
            local_llama_allowed_hosts=["172.20.0.8"],
            local_llama_upstream_model="private-upstream-alias",
            deepseek_api_key="deepseek-secret",
            _env_file=None,
        ),
        provider_registry=registry,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/v1/models")

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert [item["id"] for item in body["data"]] == list(
        MODEL_CATALOG.model_ids
    )
    by_id = {item["id"]: item for item in body["data"]}
    assert by_id["mychat-auto"]["available"] is True
    assert by_id["mychat-auto"]["health"] == "derived"
    assert by_id["local-qwen3-8b"]["available"] is True
    assert by_id["local-qwen3-8b"]["health"] == "unknown"
    assert by_id["local-qwen3-4b"]["available"] is False
    assert by_id["local-qwen3-4b"]["health"] == "unavailable"
    assert local.stream_calls == deepseek.stream_calls == 0

    rendered = response.text
    for forbidden in (
        "172.20.0.8",
        "private-upstream-alias",
        "deepseek-secret",
        "base_url",
        "endpoint",
        "api_key",
        "raw_error",
    ):
        assert forbidden not in rendered

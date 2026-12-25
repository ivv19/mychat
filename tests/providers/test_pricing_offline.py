from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from mychat.providers.base import ProviderPort
from mychat.providers.offline import OfflineProvider
from mychat.providers.pricing import (
    KIMI_PRICE_TABLE_VERSION,
    KIMI_PRICE_TABLE_EFFECTIVE_DATE,
    LOCAL_PRICE_TABLE_VERSION,
    PRICE_TABLE_EFFECTIVE_DATE,
    PRICE_TABLE_VERSION,
    calculate_cost,
    estimate_cost,
)
from mychat.providers.types import ProviderMessage, ProviderRequest, ProviderUsage


def test_flash_and_pro_prices_use_exact_decimal_arithmetic() -> None:
    usage = ProviderUsage(
        cache_hit_input_tokens=1_000_000,
        cache_miss_input_tokens=1_000_000,
        completion_tokens=1_000_000,
        reasoning_tokens=500_000,
        total_tokens=3_000_000,
    )

    flash = calculate_cost("deepseek-v4-flash", usage)
    pro = calculate_cost("deepseek-v4-pro", usage)

    assert flash.amount_cny == Decimal("3.04416")
    assert pro.amount_cny == Decimal("9.4221")
    assert flash.table_version == PRICE_TABLE_VERSION
    assert flash.effective_date == date(2026, 7, 28)
    assert flash.effective_date == PRICE_TABLE_EFFECTIVE_DATE
    assert flash.model == "deepseek-v4-flash"
    assert PRICE_TABLE_VERSION == "deepseek-v4-usd-2026-07-28-fx7.20-cny"


@pytest.mark.parametrize(
    ("model", "cache_hit", "cache_miss", "output"),
    [
        (
            "deepseek-v4-flash",
            Decimal("0.02016"),
            Decimal("1.008"),
            Decimal("2.016"),
        ),
        (
            "deepseek-v4-pro",
            Decimal("0.0261"),
            Decimal("3.132"),
            Decimal("6.264"),
        ),
        (
            "kimi-k3",
            Decimal("2.16"),
            Decimal("21.60"),
            Decimal("108.00"),
        ),
    ],
)
def test_official_usd_rates_have_exact_fixed_cny_quotes(
    model: str,
    cache_hit: Decimal,
    cache_miss: Decimal,
    output: Decimal,
) -> None:
    usage_by_kind = (
        ProviderUsage(1_000_000, 0, 0, 0, 1_000_000),
        ProviderUsage(0, 1_000_000, 0, 0, 1_000_000),
        ProviderUsage(0, 0, 1_000_000, 0, 1_000_000),
    )

    assert tuple(
        calculate_cost(model, usage).amount_cny for usage in usage_by_kind
    ) == (cache_hit, cache_miss, output)


def test_estimate_treats_all_input_as_cache_miss_and_output_as_requested_max() -> None:
    estimate = estimate_cost(
        "deepseek-v4-pro",
        estimated_input_tokens=250_000,
        max_output_tokens=100_000,
    )

    assert estimate.amount_cny == Decimal("1.4094")


@pytest.mark.parametrize("model", ["deepseek-chat", "deepseek-reasoner"])
def test_retired_legacy_model_names_are_not_priced(model: str) -> None:
    usage = ProviderUsage(
        cache_hit_input_tokens=0,
        cache_miss_input_tokens=1,
        completion_tokens=1,
        reasoning_tokens=0,
        total_tokens=2,
    )

    with pytest.raises(ValueError, match="retired on 2026-07-24"):
        calculate_cost(model, usage)


def test_offline_costs_zero() -> None:
    offline = estimate_cost(
        "offline",
        estimated_input_tokens=10_000,
        max_output_tokens=2_000,
    )

    assert offline.amount_cny == Decimal("0")


@pytest.mark.parametrize(
    "model", ["local-qwen3-8b", "local-qwen3-4b"]
)
def test_local_models_meter_tokens_at_zero_api_cost(model: str) -> None:
    quote = calculate_cost(
        model,
        ProviderUsage(
            cache_hit_input_tokens=1_000_000,
            cache_miss_input_tokens=1_000_000,
            completion_tokens=1_000_000,
            reasoning_tokens=250_000,
            total_tokens=3_000_000,
        ),
    )

    assert quote.amount_cny == Decimal("0")
    assert quote.model == model
    assert quote.table_version == LOCAL_PRICE_TABLE_VERSION


def test_kimi_k3_uses_versioned_usd_to_cny_quote() -> None:
    quote = calculate_cost(
        "kimi-k3",
        ProviderUsage(
            cache_hit_input_tokens=1_000_000,
            cache_miss_input_tokens=1_000_000,
            completion_tokens=1_000_000,
            reasoning_tokens=500_000,
            total_tokens=3_000_000,
        ),
    )

    # Official USD rates are 0.30/3/15 per million tokens. The immutable
    # 7.20 CNY/USD conversion is encoded in the quote version.
    assert quote.amount_cny == Decimal("131.76")
    assert quote.model == "kimi-k3"
    assert quote.table_version == KIMI_PRICE_TABLE_VERSION
    assert quote.table_version == "kimi-k3-usd-2026-07-28-fx7.20-cny"
    assert quote.effective_date == date(2026, 7, 28)
    assert quote.effective_date == KIMI_PRICE_TABLE_EFFECTIVE_DATE


@pytest.mark.asyncio
async def test_offline_provider_is_deterministic_and_emits_terminal_usage() -> None:
    provider = OfflineProvider()
    request = ProviderRequest(
        request_id="offline-1",
        model="offline",
        messages=(ProviderMessage(role="user", content="private input"),),
    )

    first = [event async for event in provider.stream(request)]
    second = [event async for event in provider.stream(request)]

    assert isinstance(provider, ProviderPort)
    assert first == second
    assert [event.kind for event in first] == ["text_delta", "usage", "done"]
    assert first[0].text == "（离线模式）消息已收到。"
    assert first[1].usage is not None
    assert first[1].usage.total_tokens > 0
    assert first[2].resolved_model == "offline"


@pytest.mark.asyncio
async def test_offline_usage_changes_deterministically_with_input_length() -> None:
    provider = OfflineProvider()

    async def usage_for(content: str) -> ProviderUsage:
        request = ProviderRequest(
            request_id="same-id",
            model="offline",
            messages=(ProviderMessage(role="user", content=content),),
        )
        events = [event async for event in provider.stream(request)]
        assert events[-2].usage is not None
        return events[-2].usage

    short = await usage_for("a")
    long = await usage_for("a" * 100)

    assert long.cache_miss_input_tokens > short.cache_miss_input_tokens

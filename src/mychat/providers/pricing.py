"""Versioned DeepSeek pricing with exact CNY decimal arithmetic."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .router import normalize_model
from .types import ProviderUsage


USD_TO_CNY_RATE = Decimal("7.20")
PRICE_TABLE_VERSION = "deepseek-v4-usd-2026-07-28-fx7.20-cny"
PRICE_TABLE_EFFECTIVE_DATE = date(2026, 7, 28)
LOCAL_PRICE_TABLE_VERSION = "local-zero-cny-2026-07-26"
LOCAL_PRICE_TABLE_EFFECTIVE_DATE = date(2026, 7, 26)
KIMI_PRICE_TABLE_VERSION = "kimi-k3-usd-2026-07-28-fx7.20-cny"
KIMI_PRICE_TABLE_EFFECTIVE_DATE = date(2026, 7, 28)
_ONE_MILLION = Decimal(1_000_000)


@dataclass(frozen=True, slots=True)
class ModelPrice:
    cache_hit_input_cny_per_million: Decimal
    cache_miss_input_cny_per_million: Decimal
    output_cny_per_million: Decimal


@dataclass(frozen=True, slots=True)
class CostQuote:
    amount_cny: Decimal
    model: str
    table_version: str
    effective_date: date


def _fixed_cny(usd_per_million: str) -> Decimal:
    return Decimal(usd_per_million) * USD_TO_CNY_RATE


_PRICES: dict[str, ModelPrice] = {
    # Official USD/MTok prices converted with the immutable quote above.
    "deepseek-v4-flash": ModelPrice(
        cache_hit_input_cny_per_million=_fixed_cny("0.0028"),
        cache_miss_input_cny_per_million=_fixed_cny("0.14"),
        output_cny_per_million=_fixed_cny("0.28"),
    ),
    "deepseek-v4-pro": ModelPrice(
        cache_hit_input_cny_per_million=_fixed_cny("0.003625"),
        cache_miss_input_cny_per_million=_fixed_cny("0.435"),
        output_cny_per_million=_fixed_cny("0.87"),
    ),
    "kimi-k3": ModelPrice(
        cache_hit_input_cny_per_million=_fixed_cny("0.30"),
        cache_miss_input_cny_per_million=_fixed_cny("3.00"),
        output_cny_per_million=_fixed_cny("15.00"),
    ),
}


def _quote(
    model: str,
    amount: Decimal,
    *,
    table_version: str = PRICE_TABLE_VERSION,
    effective_date: date = PRICE_TABLE_EFFECTIVE_DATE,
) -> CostQuote:
    return CostQuote(
        amount_cny=amount,
        model=model,
        table_version=table_version,
        effective_date=effective_date,
    )


def calculate_cost(model: str, usage: ProviderUsage) -> CostQuote:
    if model == "offline" or model in {"local-qwen3-8b", "local-qwen3-4b"}:
        return _quote(
            model,
            Decimal("0"),
            table_version=LOCAL_PRICE_TABLE_VERSION,
            effective_date=LOCAL_PRICE_TABLE_EFFECTIVE_DATE,
        )
    if model == "kimi-k3":
        canonical = model
        table_version = KIMI_PRICE_TABLE_VERSION
        effective_date = KIMI_PRICE_TABLE_EFFECTIVE_DATE
    else:
        canonical = normalize_model(model).model
        table_version = PRICE_TABLE_VERSION
        effective_date = PRICE_TABLE_EFFECTIVE_DATE
    price = _PRICES[canonical]
    amount = (
        Decimal(usage.cache_hit_input_tokens)
        * price.cache_hit_input_cny_per_million
        + Decimal(usage.cache_miss_input_tokens)
        * price.cache_miss_input_cny_per_million
        + Decimal(usage.completion_tokens) * price.output_cny_per_million
    ) / _ONE_MILLION
    return _quote(
        canonical,
        amount,
        table_version=table_version,
        effective_date=effective_date,
    )


def estimate_cost(
    model: str, *, estimated_input_tokens: int, max_output_tokens: int
) -> CostQuote:
    for name, value in (
        ("estimated_input_tokens", estimated_input_tokens),
        ("max_output_tokens", max_output_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    usage = ProviderUsage(
        cache_hit_input_tokens=0,
        cache_miss_input_tokens=estimated_input_tokens,
        completion_tokens=max_output_tokens,
        reasoning_tokens=0,
        total_tokens=estimated_input_tokens + max_output_tokens,
    )
    return calculate_cost(model, usage)

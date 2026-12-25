from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import func, select

from mychat.chat.models import (
    RESERVATION_TTL,
    BudgetPolicy,
    ChatMessage,
    Conversation,
    UsageRecord,
)
from mychat.chat.service import BudgetService, ChatStore


@pytest.mark.asyncio
async def test_chat_store_preserves_local_messages_and_cascades_with_conversation(
    session,
) -> None:
    store = ChatStore(session)
    conversation = await store.create_conversation(mode="mixed", title="Local chat")
    visible = await store.append_message(
        conversation.id,
        role="user",
        content="provider-visible",
        client_at=datetime(2026, 7, 1, 8, tzinfo=UTC),
        timezone="Asia/Shanghai",
        provider_visible=True,
    )
    local_only = await store.append_message(
        conversation.id,
        role="assistant",
        content="must remain local",
        client_at=datetime(2026, 7, 1, 8, 0, 1, tzinfo=UTC),
        timezone="Asia/Shanghai",
        provider_visible=False,
    )

    history = await store.history(conversation.id)
    assert [message.id for message in history] == [visible.id, local_only.id]
    assert [message.content for message in history] == [
        "provider-visible",
        "must remain local",
    ]
    assert history[1].provider_visible is False

    budget = BudgetService(session, user_timezone="UTC")
    reservation = await budget.reserve(
        conversation_id=conversation.id,
        provider_request_id="durable-ledger",
        provider="deepseek",
        model="deepseek-v4-flash",
        resolved_mode="mixed",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.25"),
        price_table_version="deepseek-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=datetime(2026, 7, 1, tzinfo=UTC),
    )

    await session.delete(conversation)
    await session.flush()
    assert await session.scalar(select(func.count()).select_from(ChatMessage)) == 0
    await session.refresh(reservation.record)
    assert reservation.record.conversation_id is None
    assert await session.scalar(select(func.count()).select_from(UsageRecord)) == 1
    assert await budget.monthly_total(
        datetime(2026, 7, 1, 0, 15, tzinfo=UTC)
    ) == Decimal("0.25")


@pytest.mark.asyncio
async def test_chat_store_rejects_naive_time_unknown_conversation_and_bad_mode(
    session,
) -> None:
    store = ChatStore(session)
    with pytest.raises(HTTPException) as bad_mode:
        await store.create_conversation(mode="unsafe")
    assert bad_mode.value.status_code == 422

    conversation = await store.create_conversation(mode="work")
    with pytest.raises(HTTPException) as naive:
        await store.append_message(
            conversation.id,
            role="user",
            content="hello",
            client_at=datetime(2026, 7, 1),
            timezone="UTC",
        )
    assert naive.value.status_code == 422

    with pytest.raises(HTTPException) as missing:
        await store.history("00000000-0000-0000-0000-000000000000")
    assert missing.value.status_code == 404


@pytest.mark.asyncio
async def test_budget_defaults_and_policy_update_are_user_controlled(session) -> None:
    service = BudgetService(session, user_timezone="Asia/Shanghai")
    policy = await service.get_policy()
    assert policy.id == 1
    assert policy.soft_limit_cny == Decimal("50")
    assert policy.hard_limit_cny == Decimal("100")
    assert policy.enabled is True
    assert policy.hard_override is False
    assert await session.get(BudgetPolicy, 1) is None

    with pytest.raises(HTTPException) as forbidden:
        await service.update_policy(hard_override=True, actor="adaptive")
    assert forbidden.value.status_code == 403

    updated = await service.update_policy(
        soft_limit_cny=Decimal("0.50"),
        hard_limit_cny=Decimal("1.00"),
        enabled=True,
        hard_override=True,
        actor="user",
        at=datetime(2026, 7, 1, tzinfo=UTC),
    )
    assert updated.soft_limit_cny == Decimal("0.50")
    assert updated.hard_limit_cny == Decimal("1.00")
    assert updated.hard_override is True
    assert updated.updated_by == "user"
    assert updated.override_updated_at == datetime(2026, 7, 1, tzinfo=UTC)


@pytest.mark.asyncio
async def test_budget_reservation_counts_unsettled_and_reconciles_actual_cost(
    session,
) -> None:
    service = BudgetService(session, user_timezone="Asia/Shanghai")
    await service.update_policy(
        soft_limit_cny=Decimal("0.50"),
        hard_limit_cny=Decimal("1.00"),
        enabled=True,
        hard_override=False,
        actor="user",
    )
    store = ChatStore(session)
    conversation = await store.create_conversation(mode="work")
    at = datetime(2026, 7, 1, tzinfo=UTC)

    first = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="request-1",
        provider="deepseek",
        model="deepseek-v4-pro",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.60"),
        price_table_version="deepseek-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=at,
    )
    assert first.soft_warning is True
    assert first.record.status == "reserved"
    assert first.record.reserved_cost_cny == Decimal("0.60")
    assert first.record.cost_cny == Decimal("0")
    assert first.record.usage_known is False
    assert first.record.reservation_expires_at == at + timedelta(minutes=30)
    assert first.record.reservation_expires_at.utcoffset() == timedelta(0)

    with pytest.raises(HTTPException) as exceeded:
        await service.reserve(
            conversation_id=conversation.id,
            provider_request_id="request-2-blocked",
            provider="deepseek",
            model="deepseek-v4-pro",
            resolved_mode="work",
            cache_miss_input_tokens=100,
            requested_completion_tokens=100,
            estimated_cost_cny=Decimal("0.50"),
            price_table_version="deepseek-2026-07-22",
            price_effective_date=date(2026, 7, 22),
            at=at,
        )
    assert exceeded.value.status_code == 402
    rejected = await session.scalar(
        select(UsageRecord).where(
            UsageRecord.provider_request_id == "request-2-blocked"
        )
    )
    assert rejected is not None
    assert rejected.status == "rejected"
    assert rejected.cost_cny == Decimal("0")
    assert rejected.reserved_cost_cny == Decimal("0.50")
    assert rejected.usage_known is False
    assert rejected.estimated_input_tokens == 100
    assert rejected.requested_output_tokens == 100
    assert rejected.total_tokens == 0
    assert not hasattr(rejected, "prompt")

    with pytest.raises(HTTPException) as rejected_retry:
        await service.reserve(
            conversation_id=conversation.id,
            provider_request_id="request-2-blocked",
            provider="deepseek",
            model="deepseek-v4-pro",
            resolved_mode="work",
            cache_miss_input_tokens=100,
            requested_completion_tokens=100,
            estimated_cost_cny=Decimal("0.50"),
            price_table_version="deepseek-2026-07-22",
            price_effective_date=date(2026, 7, 22),
            at=at,
        )
    assert rejected_retry.value.status_code == 409

    reconciled = await service.reconcile(
        first.record.id,
        cache_hit_input_tokens=10,
        cache_miss_input_tokens=20,
        completion_tokens=30,
        reasoning_tokens=5,
        total_tokens=60,
        actual_cost_cny=Decimal("0.40"),
        status="succeeded",
    )
    assert reconciled.status == "succeeded"
    assert reconciled.cost_cny == Decimal("0.40")
    assert reconciled.reserved_cost_cny == Decimal("0.60")
    assert reconciled.total_tokens == 60

    second = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="request-2",
        provider="deepseek",
        model="deepseek-v4-pro",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.50"),
        price_table_version="deepseek-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=at,
    )
    assert second.soft_warning is True

    same_second = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="request-2",
        provider="deepseek",
        model="deepseek-v4-pro",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.50"),
        price_table_version="deepseek-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=at,
    )
    assert same_second.record.id == second.record.id

    with pytest.raises(HTTPException) as collision:
        await service.reserve(
            conversation_id=conversation.id,
            provider_request_id="request-2",
            provider="deepseek",
            model="deepseek-v4-pro",
            resolved_mode="work",
            cache_miss_input_tokens=101,
            requested_completion_tokens=100,
            estimated_cost_cny=Decimal("0.50"),
            price_table_version="deepseek-2026-07-22",
            price_effective_date=date(2026, 7, 22),
            at=at,
        )
    assert collision.value.status_code == 409

    terminal_again = await service.fail(first.record.id)
    assert terminal_again.status == "succeeded"
    assert terminal_again.cost_cny == Decimal("0.40")


@pytest.mark.asyncio
async def test_expired_reservations_stop_counting_without_a_read_side_effect(
    session,
) -> None:
    service = BudgetService(session, user_timezone="UTC")
    await service.update_policy(
        soft_limit_cny=Decimal("0.50"),
        hard_limit_cny=Decimal("1.00"),
        enabled=True,
        hard_override=False,
        actor="user",
    )
    conversation = await ChatStore(session).create_conversation(mode="work")
    at = datetime(2026, 7, 1, tzinfo=UTC)
    stale = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="stale-reservation",
        provider="deepseek",
        model="deepseek-v4-pro",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.75"),
        price_table_version="deepseek-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=at,
    )

    assert await service.monthly_total(
        at + timedelta(minutes=29, seconds=59)
    ) == Decimal("0.75")
    assert await service.monthly_total(
        at + timedelta(minutes=30)
    ) == Decimal("0")
    assert stale.record.status == "reserved"

    replacement = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="replacement-reservation",
        provider="deepseek",
        model="deepseek-v4-pro",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.75"),
        price_table_version="deepseek-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=at + timedelta(minutes=30),
    )
    await session.refresh(stale.record)
    assert stale.record.status == "expired"
    assert stale.record.usage_known is False
    assert replacement.record.status == "reserved"
    assert await service.monthly_total(
        at + timedelta(minutes=30)
    ) == Decimal("0.75")

    with pytest.raises(HTTPException) as stale_retry:
        await service.reserve(
            conversation_id=conversation.id,
            provider_request_id="stale-reservation",
            provider="deepseek",
            model="deepseek-v4-pro",
            resolved_mode="work",
            cache_miss_input_tokens=100,
            requested_completion_tokens=100,
            estimated_cost_cny=Decimal("0.75"),
            price_table_version="deepseek-2026-07-22",
            price_effective_date=date(2026, 7, 22),
            at=at + timedelta(minutes=30),
        )
    assert stale_retry.value.status_code == 409


@pytest.mark.asyncio
async def test_active_reservation_can_renew_but_expired_or_terminal_cannot(
    session,
) -> None:
    service = BudgetService(session, user_timezone="UTC")
    conversation = await ChatStore(session).create_conversation(mode="work")
    now = datetime(2026, 7, 1, 12, tzinfo=UTC)
    active = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="renew-active",
        provider="deepseek",
        model="deepseek-v4-pro",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.50"),
        price_table_version="deepseek-cny-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=now - RESERVATION_TTL + timedelta(minutes=1),
    )

    renewed = await service.renew(active.record.id, at=now)
    assert renewed.reservation_expires_at == now + RESERVATION_TTL

    await service.fail(active.record.id)
    with pytest.raises(RuntimeError, match="lease"):
        await service.renew(active.record.id, at=now + timedelta(seconds=1))

    expired = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="renew-expired",
        provider="deepseek",
        model="deepseek-v4-pro",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.50"),
        price_table_version="deepseek-cny-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=now - RESERVATION_TTL,
    )
    with pytest.raises(RuntimeError, match="lease"):
        await service.renew(expired.record.id, at=now)


@pytest.mark.asyncio
async def test_budget_month_boundary_uses_configured_iana_timezone(session) -> None:
    service = BudgetService(session, user_timezone="Asia/Shanghai")
    store = ChatStore(session)
    conversation = await store.create_conversation(mode="mixed")
    common = {
        "conversation_id": conversation.id,
        "provider": "deepseek",
        "model": "deepseek-v4-flash",
        "resolved_mode": "mixed",
        "cache_hit_input_tokens": 0,
        "cache_miss_input_tokens": 1,
        "completion_tokens": 1,
        "reasoning_tokens": 0,
        "total_tokens": 2,
        "price_table_version": "deepseek-2026-07-22",
        "price_effective_date": date(2026, 7, 22),
        "usage_known": True,
        "status": "succeeded",
    }
    session.add(
        UsageRecord(
            **common,
            provider_request_id="previous-local-month",
            cost_cny=Decimal("80"),
            created_at=datetime(2026, 7, 31, 15, 59, tzinfo=UTC),
            updated_at=datetime(2026, 7, 31, 15, 59, tzinfo=UTC),
        )
    )
    session.add(
        UsageRecord(
            **common,
            provider_request_id="current-local-month",
            cost_cny=Decimal("20"),
            created_at=datetime(2026, 7, 31, 16, 1, tzinfo=UTC),
            updated_at=datetime(2026, 7, 31, 16, 1, tzinfo=UTC),
        )
    )
    await session.flush()

    total = await service.monthly_total(datetime(2026, 8, 15, tzinfo=UTC))
    assert total == Decimal("20")


@pytest.mark.asyncio
async def test_unknown_failed_and_cancelled_usage_holds_reserved_spend(
    session,
) -> None:
    service = BudgetService(session, user_timezone="UTC")
    store = ChatStore(session)
    conversation = await store.create_conversation(mode="companion")
    reservation = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="failed-request",
        provider="deepseek",
        model="deepseek-v4-flash",
        resolved_mode="companion",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.01"),
        price_table_version="deepseek-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=datetime(2026, 7, 1, tzinfo=UTC),
    )
    failed = await service.fail(reservation.record.id)
    assert failed.status == "failed"
    assert failed.usage_known is False
    assert failed.cost_cny == Decimal("0")
    assert failed.reserved_cost_cny == Decimal("0.01")
    assert failed.estimated_input_tokens == 100
    assert failed.requested_output_tokens == 100
    assert failed.total_tokens == 0
    assert await service.monthly_total(
        datetime(2026, 7, 2, tzinfo=UTC)
    ) == Decimal("0.01")
    assert not hasattr(failed, "prompt")
    assert not hasattr(failed, "response")
    assert not hasattr(failed, "api_key")

    cancelled_reservation = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="cancelled-request",
        provider="deepseek",
        model="deepseek-v4-flash",
        resolved_mode="companion",
        cache_miss_input_tokens=50,
        requested_completion_tokens=50,
        estimated_cost_cny=Decimal("0.005"),
        price_table_version="deepseek-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=datetime(2026, 7, 1, tzinfo=UTC),
    )
    cancelled = await service.cancel(cancelled_reservation.record.id)
    assert cancelled.status == "cancelled"
    assert cancelled.usage_known is False
    assert cancelled.reserved_cost_cny == Decimal("0.005")
    assert cancelled.estimated_input_tokens == 50
    assert cancelled.requested_output_tokens == 50
    assert await service.monthly_total(
        datetime(2026, 7, 2, tzinfo=UTC)
    ) == Decimal("0.015")


@pytest.mark.asyncio
async def test_repeated_unknown_cancellation_cannot_bypass_hard_limit(
    session,
) -> None:
    service = BudgetService(session, user_timezone="UTC")
    await service.update_policy(
        soft_limit_cny=Decimal("0.50"),
        hard_limit_cny=Decimal("1.00"),
        enabled=True,
        hard_override=False,
        actor="user",
    )
    conversation = await ChatStore(session).create_conversation(mode="work")
    at = datetime(2026, 7, 1, tzinfo=UTC)
    first = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="unknown-cancel-first",
        provider="deepseek",
        model="deepseek-v4-pro",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.60"),
        price_table_version="deepseek-cny-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=at,
    )
    await service.cancel(first.record.id)

    with pytest.raises(HTTPException) as blocked:
        await service.reserve(
            conversation_id=conversation.id,
            provider_request_id="unknown-cancel-second",
            provider="deepseek",
            model="deepseek-v4-pro",
            resolved_mode="work",
            cache_miss_input_tokens=100,
            requested_completion_tokens=100,
            estimated_cost_cny=Decimal("0.50"),
            price_table_version="deepseek-cny-2026-07-22",
            price_effective_date=date(2026, 7, 22),
            at=at + timedelta(hours=1),
        )

    assert blocked.value.status_code == 402
    assert await service.monthly_total(
        at + timedelta(hours=1)
    ) == Decimal("0.60")


@pytest.mark.asyncio
async def test_cloud_budget_exhaustion_does_not_block_zero_cost_local_usage(
    session,
) -> None:
    service = BudgetService(session, user_timezone="UTC")
    await service.update_policy(
        soft_limit_cny=Decimal("0.50"),
        hard_limit_cny=Decimal("1.00"),
        enabled=True,
        hard_override=True,
        actor="user",
    )
    conversation = await ChatStore(session).create_conversation(mode="work")
    at = datetime(2026, 7, 1, tzinfo=UTC)
    cloud = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="cloud-over-limit",
        provider="deepseek",
        model="deepseek-v4-pro",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("2.00"),
        price_table_version="deepseek-cny-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=at,
    )
    await service.reconcile(
        cloud.record.id,
        cache_hit_input_tokens=0,
        cache_miss_input_tokens=100,
        completion_tokens=100,
        reasoning_tokens=0,
        total_tokens=200,
        actual_cost_cny=Decimal("2.00"),
    )
    await service.update_policy(hard_override=False, actor="user")

    local = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="local-after-cloud-limit",
        provider="local_llama",
        model="local-qwen3-8b",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0"),
        price_table_version="local-zero-cny-2026-07-26",
        price_effective_date=date(2026, 7, 26),
        at=at,
        enforce_cloud_limit=False,
    )

    assert local.record.status == "reserved"
    assert local.soft_warning is False
    assert await service.monthly_total(at) == Decimal("2.00")

    with pytest.raises(HTTPException) as forged_local:
        await service.reserve(
            conversation_id=conversation.id,
            provider_request_id="cloud-forged-local-trust",
            provider="deepseek",
            model="deepseek-v4-flash",
            resolved_mode="work",
            cache_miss_input_tokens=1,
            requested_completion_tokens=1,
            estimated_cost_cny=Decimal("0.01"),
            price_table_version="deepseek-cny-2026-07-22",
            price_effective_date=date(2026, 7, 22),
            at=at,
            enforce_cloud_limit=False,
        )
    assert forged_local.value.status_code == 422

    with pytest.raises(HTTPException) as blocked:
        await service.reserve(
            conversation_id=conversation.id,
            provider_request_id="cloud-still-blocked",
            provider="deepseek",
            model="deepseek-v4-flash",
            resolved_mode="work",
            cache_miss_input_tokens=1,
            requested_completion_tokens=1,
            estimated_cost_cny=Decimal("0.01"),
            price_table_version="deepseek-cny-2026-07-22",
            price_effective_date=date(2026, 7, 22),
            at=at,
        )
    assert blocked.value.status_code == 402


@pytest.mark.asyncio
async def test_known_failed_and_cancelled_usage_counts_exact_cost(session) -> None:
    service = BudgetService(session, user_timezone="UTC")
    conversation = await ChatStore(session).create_conversation(mode="work")
    at = datetime(2026, 7, 1, tzinfo=UTC)

    failed_reservation = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="known-failed-request",
        provider="deepseek",
        model="deepseek-v4-pro",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.50"),
        price_table_version="deepseek-cny-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=at,
    )
    failed = await service.reconcile(
        failed_reservation.record.id,
        cache_hit_input_tokens=10,
        cache_miss_input_tokens=20,
        completion_tokens=30,
        reasoning_tokens=5,
        total_tokens=60,
        actual_cost_cny=Decimal("0.20"),
        status="failed",
    )

    cancelled_reservation = await service.reserve(
        conversation_id=conversation.id,
        provider_request_id="known-cancelled-request",
        provider="deepseek",
        model="deepseek-v4-pro",
        resolved_mode="work",
        cache_miss_input_tokens=100,
        requested_completion_tokens=100,
        estimated_cost_cny=Decimal("0.50"),
        price_table_version="deepseek-cny-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=at,
    )
    cancelled = await service.reconcile(
        cancelled_reservation.record.id,
        cache_hit_input_tokens=5,
        cache_miss_input_tokens=15,
        completion_tokens=20,
        reasoning_tokens=0,
        total_tokens=40,
        actual_cost_cny=Decimal("0.10"),
        status="cancelled",
    )

    assert failed.status == "failed"
    assert failed.usage_known is True
    assert failed.cost_cny == Decimal("0.20")
    assert cancelled.status == "cancelled"
    assert cancelled.usage_known is True
    assert cancelled.cost_cny == Decimal("0.10")
    assert await service.monthly_total(at + timedelta(minutes=1)) == Decimal("0.30")


def test_usage_and_budget_models_declare_database_constraints() -> None:
    usage_constraints = {
        constraint.name for constraint in UsageRecord.__table__.constraints
    }
    policy_constraints = {
        constraint.name for constraint in BudgetPolicy.__table__.constraints
    }
    assert {
        "ck_usage_record_tokens_nonnegative",
        "ck_usage_record_estimate_nonnegative",
        "ck_usage_record_total_tokens",
        "ck_usage_record_reasoning_tokens",
        "ck_usage_record_cost_nonnegative",
        "ck_usage_record_unknown_has_no_actual",
        "ck_usage_record_succeeded_known",
        "ck_usage_record_status",
        "ck_usage_record_mode",
        "ck_usage_record_provider_request_id_nonblank",
        "ck_usage_record_provider_nonblank",
        "ck_usage_record_model_nonblank",
        "ck_usage_record_price_table_version_nonblank",
    } <= usage_constraints
    assert UsageRecord.__table__.c.usage_known.nullable is False
    assert {
        "ck_budget_policy_singleton",
        "ck_budget_policy_limits_nonnegative",
        "ck_budget_policy_limit_order",
        "ck_budget_policy_updated_by_nonblank",
    } <= policy_constraints


@pytest.mark.asyncio
async def test_postgresql_reservation_call_chain_takes_month_lock_and_row_locks() -> None:
    fake_session = MagicMock()
    fake_session.bind = SimpleNamespace(
        dialect=SimpleNamespace(name="postgresql")
    )
    fake_session.execute = AsyncMock()
    fake_session.flush = AsyncMock()
    policy = BudgetPolicy(
        id=1,
        soft_limit_cny=Decimal("50"),
        hard_limit_cny=Decimal("100"),
        enabled=True,
        hard_override=False,
        updated_by="system",
    )
    fake_session.scalar = AsyncMock(
        side_effect=[policy, None, Decimal("0")]
    )
    service = BudgetService(fake_session, user_timezone="UTC")

    await service.reserve(
        conversation_id=uuid4(),
        provider_request_id="pg-lock-chain",
        provider="deepseek",
        model="deepseek-v4-flash",
        resolved_mode="mixed",
        cache_miss_input_tokens=1,
        requested_completion_tokens=1,
        estimated_cost_cny=Decimal("0.01"),
        price_table_version="deepseek-cny-2026-07-22",
        price_effective_date=date(2026, 7, 22),
        at=datetime(2026, 7, 23, tzinfo=UTC),
    )

    lock_statement, lock_parameters = (
        fake_session.execute.await_args_list[0].args
    )
    assert "pg_advisory_xact_lock" in str(lock_statement)
    assert lock_parameters == {"key": "budget:2026-07:UTC"}
    scalar_statements = [call.args[0] for call in fake_session.scalar.await_args_list]
    assert "FOR UPDATE" in str(scalar_statements[0]).upper()
    assert "FOR UPDATE" in str(scalar_statements[1]).upper()
    terminal_statement = service._usage_statement(uuid4(), for_update=True)
    assert "FOR UPDATE" in str(terminal_statement).upper()

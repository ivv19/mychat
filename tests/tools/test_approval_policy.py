"""Tool approval policy: one-shot, expiry, tamper, concurrency, no leakage."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from mychat.db import Base
from mychat.tools.models import ToolApproval
from mychat.tools.registry import (
    ToolDefinition,
    ToolRegistry,
    build_current_time_tool,
)
from mychat.tools.service import (
    ToolApprovalUnavailableError,
    ToolArgumentError,
    ToolExecutionResult,
    ToolNotFoundError,
    ToolService,
)
from mychat.tools.types import ToolRequestOrigin, ToolRisk


class WriteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str = Field(min_length=1, max_length=64)


class CountingHandler:
    def __init__(self) -> None:
        self.calls = 0
        self.gate: asyncio.Event | None = None

    def __call__(self, _: BaseModel) -> dict[str, object]:
        self.calls += 1
        if self.gate is not None:
            self.gate.set()
        return {"handled": True}


def make_registry(
    *,
    write_handler: CountingHandler | None = None,
    destructive_handler: CountingHandler | None = None,
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(build_current_time_tool())
    registry.register(
        ToolDefinition(
            name="write_file",
            description="demo write",
            risk=ToolRisk.WRITE,
            arguments_model=WriteArgs,
            handler=write_handler or CountingHandler(),
        )
    )
    registry.register(
        ToolDefinition(
            name="destroy",
            description="demo destructive",
            risk=ToolRisk.DESTRUCTIVE,
            arguments_model=WriteArgs,
            handler=destructive_handler or CountingHandler(),
        )
    )
    return registry


@pytest.fixture
async def environment(tmp_path):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'tools.db'}"
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    registry = make_registry()
    service = ToolService(factory, registry)
    yield factory, registry, service
    await engine.dispose()


async def pending_approval(factory, *, tool_name: str = "write_file") -> ToolApproval:
    service = ToolService(factory, make_registry())
    result = await service.request(
        tool_name, {"target": "x"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert result.approval_id is not None
    async with factory() as session:
        return await session.get(ToolApproval, result.approval_id)


@pytest.mark.asyncio
async def test_read_tool_executes_immediately_without_approval(
    environment,
) -> None:
    _, _, service = environment
    result = await service.request(
        "current_time",
        {"timezone": "UTC"},
        trusted_origin=ToolRequestOrigin.USER,
    )
    assert result.executed is True
    assert result.approval_id is None
    assert result.result is not None


@pytest.mark.asyncio
async def test_higher_risks_are_pending_and_never_execute(environment) -> None:
    factory, registry, service = environment
    write_handler = registry.resolve("write_file").handler
    assert isinstance(write_handler, CountingHandler)

    result = await service.request(
        "write_file", {"target": "a"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert result.executed is False
    assert result.approval_id is not None
    assert write_handler.calls == 0

    result = await service.request(
        "destroy", {"target": "a"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert result.executed is False
    assert result.approval_id is not None


@pytest.mark.asyncio
async def test_every_request_creates_a_fresh_approval(environment) -> None:
    factory, _, service = environment
    first = await service.request(
        "write_file", {"target": "same"}, trusted_origin=ToolRequestOrigin.USER
    )
    second = await service.request(
        "write_file", {"target": "same"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert first.approval_id != second.approval_id
    async with factory() as session:
        rows = (
            await session.scalars(
                select(ToolApproval).where(ToolApproval.state == "pending")
            )
        ).all()
    assert len(rows) == 2


@pytest.mark.asyncio
async def test_unknown_tool_and_invalid_arguments_are_safe(environment) -> None:
    _, _, service = environment
    with pytest.raises(ToolNotFoundError):
        await service.request(
            "missing", {}, trusted_origin=ToolRequestOrigin.USER
        )
    with pytest.raises(ToolArgumentError):
        await service.request(
            "write_file",
            {"target": ""},
            trusted_origin=ToolRequestOrigin.USER,
        )
    with pytest.raises(ToolArgumentError):
        await service.request(
            "write_file",
            {"target": "x", "secret": "sk-RAW"},
            trusted_origin=ToolRequestOrigin.USER,
        )


@pytest.mark.asyncio
async def test_approve_runs_handler_once_and_consumes(environment) -> None:
    factory, registry, service = environment
    handler = registry.resolve("write_file").handler
    assert isinstance(handler, CountingHandler)

    result = await service.request(
        "write_file", {"target": "a"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert result.approval_id is not None
    executed = await service.approve(result.approval_id)
    assert executed.executed is True
    assert executed.state == "consumed"
    assert handler.calls == 1

    # One-shot: a second approve cannot execute again.
    with pytest.raises(ToolApprovalUnavailableError):
        await service.approve(result.approval_id)
    assert handler.calls == 1


@pytest.mark.asyncio
async def test_approval_expires_after_fifteen_minutes(environment) -> None:
    factory, registry, service = environment
    now = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
    clock = [now]

    def tick() -> datetime:
        return clock[0]

    service = ToolService(factory, registry, now=tick)
    result = await service.request(
        "write_file", {"target": "a"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert result.approval_id is not None
    async with factory() as session:
        row = await session.get(ToolApproval, result.approval_id)
        assert row is not None
        assert row.expires_at - row.created_at == timedelta(minutes=15)

    clock[0] = now + timedelta(minutes=15, seconds=1)
    with pytest.raises(ToolApprovalUnavailableError):
        await service.approve(result.approval_id)
    async with factory() as session:
        row = await session.get(ToolApproval, result.approval_id)
        assert row.state == "expired"
        assert row.completed_at is not None


@pytest.mark.asyncio
async def test_reject_only_transitions_pending(environment) -> None:
    factory, registry, service = environment
    result = await service.request(
        "write_file", {"target": "a"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert result.approval_id is not None
    rejected = await service.reject(result.approval_id)
    assert rejected.state == "rejected"

    with pytest.raises(ToolApprovalUnavailableError):
        await service.reject(result.approval_id)

    handler = registry.resolve("write_file").handler
    assert isinstance(handler, CountingHandler)
    with pytest.raises(ToolApprovalUnavailableError):
        await service.approve(result.approval_id)
    assert handler.calls == 0


@pytest.mark.asyncio
async def test_tampered_canonical_arguments_never_execute(environment) -> None:
    factory, registry, service = environment
    result = await service.request(
        "write_file", {"target": "safe"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert result.approval_id is not None
    async with factory() as session:
        row = await session.get(ToolApproval, result.approval_id)
        assert row is not None
        row.canonical_arguments_json = json.dumps({"target": "EVIL"})
        await session.commit()

    handler = registry.resolve("write_file").handler
    assert isinstance(handler, CountingHandler)
    with pytest.raises(ToolApprovalUnavailableError):
        await service.approve(result.approval_id)
    assert handler.calls == 0


@pytest.mark.asyncio
async def test_definition_drift_fails_closed(environment) -> None:
    factory, _, service = environment
    result = await service.request(
        "write_file", {"target": "a"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert result.approval_id is not None

    # A registry whose write_file schema changed cannot execute the old approval.
    class DifferentArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")

        other: int = 1

    drifted = ToolRegistry()
    drifted.register(build_current_time_tool())
    drifted.register(
        ToolDefinition(
            name="write_file",
            description="changed",
            risk=ToolRisk.WRITE,
            arguments_model=DifferentArgs,
            handler=CountingHandler(),
        )
    )
    drifted_service = ToolService(factory, drifted)
    with pytest.raises(ToolApprovalUnavailableError):
        await drifted_service.approve(result.approval_id)
    async with factory() as session:
        row = await session.get(ToolApproval, result.approval_id)
        assert row.state == "failed"
        assert row.error_category == "definition_changed"


@pytest.mark.asyncio
async def test_handler_failure_records_safe_category_without_secret(
    environment,
) -> None:
    factory, registry, service = environment

    def exploding(_: BaseModel) -> object:
        raise RuntimeError("sk-RAW-SECRET exploded")

    registry.register(
        ToolDefinition(
            name="exploder",
            description="demo",
            risk=ToolRisk.WRITE,
            arguments_model=WriteArgs,
            handler=exploding,
        )
    )
    result = await service.request(
        "exploder", {"target": "a"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert result.approval_id is not None
    executed = await service.approve(result.approval_id)
    assert executed.executed is False
    assert executed.state == "failed"
    assert executed.error_category == "handler_failed"

    async with factory() as session:
        row = await session.get(ToolApproval, result.approval_id)
        assert row.error_category == "handler_failed"
        assert "sk-" not in (row.error_category or "")
        assert "sk-" not in (row.result_code or "")
        assert "RAW-SECRET" not in (
            row.canonical_arguments_json or ""
        )


@pytest.mark.asyncio
async def test_concurrent_approvals_execute_handler_exactly_once(
    environment,
) -> None:
    factory, registry, service = environment
    handler = registry.resolve("write_file").handler
    assert isinstance(handler, CountingHandler)
    gate = asyncio.Event()
    handler.gate = gate

    result = await service.request(
        "write_file", {"target": "a"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert result.approval_id is not None
    approval_id = result.approval_id

    async def approve_once() -> str:
        try:
            await service.approve(approval_id)
            return "ok"
        except ToolApprovalUnavailableError:
            return "conflict"

    first = asyncio.create_task(approve_once())
    await asyncio.wait_for(gate.wait(), timeout=5)
    second = asyncio.create_task(approve_once())
    second_result = await asyncio.wait_for(second, timeout=5)
    assert second_result == "conflict"
    handler.gate = None
    first_result = await asyncio.wait_for(first, timeout=5)
    assert first_result == "ok"
    assert handler.calls == 1

    async with factory() as session:
        row = await session.get(ToolApproval, approval_id)
        assert row.state == "consumed"


@pytest.mark.asyncio
async def test_handler_sees_committed_executing_claim(environment) -> None:
    factory, registry, service = environment
    seen: list[str] = []

    async def verifying(_: BaseModel) -> dict[str, object]:
        async with factory() as session:
            row = await session.get(ToolApproval, approval_id)
            seen.append(row.state if row is not None else "missing")
        return {"ok": True}

    registry.register(
        ToolDefinition(
            name="verifier",
            description="demo",
            risk=ToolRisk.WRITE,
            arguments_model=WriteArgs,
            handler=verifying,
        )
    )
    result = await service.request(
        "verifier", {"target": "a"}, trusted_origin=ToolRequestOrigin.USER
    )
    assert result.approval_id is not None
    approval_id = result.approval_id
    executed = await service.approve(approval_id)
    assert executed.executed is True
    assert seen == ["executing"]

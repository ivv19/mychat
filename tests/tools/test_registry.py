"""Closed tool registry and canonical argument tests."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mychat.tools.registry import (
    CurrentTimeArguments,
    ToolDefinition,
    ToolRegistry,
    arguments_digest,
    build_current_time_tool,
    canonical_arguments,
    default_registry,
    definition_digest,
)
from mychat.tools.types import ToolRisk


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: str = "auto"
    limit: int = 10


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(strict=True)
    count: int = Field(strict=True)
    ratio: float = Field(strict=True)


def handler(_: BaseModel) -> object:
    return {"ok": True}


def make_tool(name: str = "demo_tool", risk: ToolRisk = ToolRisk.READ) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description="demo",
        risk=risk,
        arguments_model=Args,
        handler=handler,
    )


def test_registry_rejects_duplicate_and_invalid_definitions() -> None:
    registry = ToolRegistry()
    registry.register(make_tool())

    with pytest.raises(ValueError, match="already registered"):
        registry.register(make_tool())

    with pytest.raises(ValueError, match="tool name"):
        registry.register(make_tool(name="Bad-Name"))

    class LooseModel(BaseModel):
        x: int = 1

    with pytest.raises(ValueError, match="forbid extra"):
        registry.register(
            ToolDefinition(
                name="loose",
                description="x",
                risk=ToolRisk.READ,
                arguments_model=LooseModel,
                handler=handler,
            )
        )

    with pytest.raises(ValueError, match="callable"):
        registry.register(
            ToolDefinition(
                name="bad_handler",
                description="x",
                risk=ToolRisk.READ,
                arguments_model=Args,
                handler="not-callable",  # type: ignore[arg-type]
            )
        )

    assert registry.resolve("demo_tool") is not None
    assert registry.resolve("missing") is None
    assert [item.name for item in registry.list()] == ["demo_tool"]


def test_canonical_arguments_are_order_and_default_stable() -> None:
    first = canonical_arguments(Args, {"limit": 5, "mode": "fast"})
    second = canonical_arguments(Args, {"mode": "fast", "limit": 5})
    third = canonical_arguments(Args, {"limit": 5})
    assert first == second
    assert first == '{"limit":5,"mode":"fast"}'
    assert third == '{"limit":5,"mode":"auto"}'
    assert arguments_digest(first) == arguments_digest(second)
    assert arguments_digest(first) != arguments_digest(third)


def test_canonical_arguments_preserve_json_type_distinctions() -> None:
    strict = canonical_arguments(StrictArgs, {"kind": "k", "count": 1, "ratio": 1.0})
    assert canonical_arguments(
        StrictArgs, {"kind": "k", "count": 1, "ratio": 1.0}
    ) == strict
    with pytest.raises(ValidationError):
        canonical_arguments(StrictArgs, {"kind": "k", "count": "1", "ratio": 1.0})
    with pytest.raises(ValidationError):
        canonical_arguments(StrictArgs, {"kind": "k", "count": True, "ratio": 1.0})
    with pytest.raises(ValidationError):
        canonical_arguments(StrictArgs, {"kind": "k", "count": 1, "ratio": True})


def test_canonical_arguments_reject_extra_nan_and_oversize() -> None:
    with pytest.raises(ValidationError):
        canonical_arguments(Args, {"limit": 5, "extra_field": 1})
    with pytest.raises(ValueError, match="finite JSON"):
        canonical_arguments(StrictArgs, {"kind": "k", "count": 1, "ratio": float("nan")})
    with pytest.raises(ValueError, match="size limit"):
        canonical_arguments(Args, {"mode": "x" * (256 * 1024)})


def test_unicode_digest_is_stable_across_encodings() -> None:
    first = canonical_arguments(Args, {"mode": "????", "limit": 7})
    second = canonical_arguments(Args, {"mode": "????", "limit": 7})
    assert first == second
    assert arguments_digest(first) == arguments_digest(second)


def test_definition_digest_detects_risk_and_schema_drift() -> None:
    base = make_tool()
    base_digest = definition_digest(base)

    risky = make_tool(risk=ToolRisk.WRITE)
    assert definition_digest(risky) != base_digest

    class ChangedArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")

        limit: int = 20

    changed = ToolDefinition(
        name="demo_tool",
        description="demo",
        risk=ToolRisk.READ,
        arguments_model=ChangedArgs,
        handler=handler,
    )
    assert definition_digest(changed) != base_digest


def test_current_time_tool_is_read_only_with_injected_clock() -> None:
    instant = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
    tool = build_current_time_tool(now=lambda: instant)
    assert tool.risk == ToolRisk.READ
    assert tool.name == "current_time"
    assert tool.handler(CurrentTimeArguments(timezone="Asia/Shanghai")) == {
        "timezone": "Asia/Shanghai",
        "local_time": "2026-07-01T20:00:00+08:00",
        "utc_time": "2026-07-01T12:00:00+00:00",
    }

    with pytest.raises(ValidationError):
        CurrentTimeArguments(timezone="Not/AZone")


def test_default_registry_contains_only_closed_read_tools() -> None:
    registry = default_registry()
    assert [item.name for item in registry.list()] == ["current_time"]
    assert all(item.risk == ToolRisk.READ for item in registry.list())

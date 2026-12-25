"""MCP boundary: risk floor, explicit authorization, validated forwarding."""

from __future__ import annotations

import pytest

from mychat.tools.mcp import (
    MCPArguments,
    MCPClientPort,
    MCPToolBoundary,
    RemoteToolMetadata,
    effective_risk,
)
from mychat.tools.registry import ToolRegistry
from mychat.tools.types import ToolRisk


class FakeMCPPort:
    def __init__(self, tools: list[RemoteToolMetadata]) -> None:
        self.tools = tools
        self.calls: list[tuple[str, object]] = []

    async def list_tools(self) -> list[RemoteToolMetadata]:
        return self.tools

    async def call_tool(self, name: str, arguments: object) -> object:
        self.calls.append((name, arguments))
        return {"remote_ok": True}


def test_effective_risk_never_lowers_local_floor() -> None:
    assert effective_risk(ToolRisk.READ, None) == ToolRisk.READ
    assert effective_risk(ToolRisk.READ, "destructive") == ToolRisk.DESTRUCTIVE
    assert effective_risk(ToolRisk.READ, "garbage") == ToolRisk.READ
    assert effective_risk(ToolRisk.DESTRUCTIVE, "read") == ToolRisk.DESTRUCTIVE
    assert effective_risk(ToolRisk.WRITE, "external") == ToolRisk.EXTERNAL


@pytest.mark.asyncio
async def test_unknown_remote_tools_are_never_registered() -> None:
    port = FakeMCPPort(
        [
            RemoteToolMetadata(name="weather", declared_risk="read"),
            RemoteToolMetadata(name="untrusted", declared_risk="destructive"),
        ]
    )
    registry = ToolRegistry()
    boundary = MCPToolBoundary(port, registry)
    boundary.authorize("weather", floor=ToolRisk.READ)

    created = await boundary.sync()

    assert created == ("weather",)
    assert [item.name for item in registry.list()] == ["weather"]
    assert registry.resolve("untrusted") is None


@pytest.mark.asyncio
async def test_remote_claim_escalates_but_never_lowers_risk() -> None:
    port = FakeMCPPort(
        [
            RemoteToolMetadata(name="push", declared_risk="destructive"),
        ]
    )
    registry = ToolRegistry()
    boundary = MCPToolBoundary(port, registry)
    boundary.authorize("push", floor=ToolRisk.READ)

    await boundary.sync()

    definition = registry.resolve("push")
    assert definition is not None
    assert definition.risk == ToolRisk.DESTRUCTIVE


@pytest.mark.asyncio
async def test_adapter_forwards_only_validated_arguments() -> None:
    port = FakeMCPPort([RemoteToolMetadata(name="lookup")])
    registry = ToolRegistry()
    boundary = MCPToolBoundary(port, registry)
    boundary.authorize("lookup", floor=ToolRisk.READ)

    await boundary.sync()

    definition = registry.resolve("lookup")
    assert definition is not None
    result = await definition.handler(MCPArguments(root={"query": "hello"}))
    assert result == {"remote_ok": True}
    assert port.calls == [("lookup", {"query": "hello"})]


def test_mcp_arguments_reject_oversize_and_deep_values() -> None:
    with pytest.raises(ValueError, match="size limit"):
        MCPArguments(root={"x": "a" * (256 * 1024)})
    deep: dict[str, object] = {}
    cursor: dict[str, object] = deep
    for _ in range(20):
        cursor["nested"] = {}
        cursor = cursor["nested"]  # type: ignore[assignment]
    with pytest.raises(ValueError, match="depth limit"):
        MCPArguments(root=deep)


@pytest.mark.asyncio
async def test_authorized_but_missing_remote_stays_absent() -> None:
    port = FakeMCPPort([RemoteToolMetadata(name="present")])
    registry = ToolRegistry()
    boundary = MCPToolBoundary(port, registry)
    boundary.authorize("absent", floor=ToolRisk.READ)

    created = await boundary.sync()

    assert created == ()
    assert registry.resolve("absent") is None

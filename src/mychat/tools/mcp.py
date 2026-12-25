"""Policy-bound MCP boundary: remote tools never lower local risk."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from pydantic import RootModel, field_validator

from mychat.chat.estimation import (
    SerializedJSONTooLarge,
    serialized_json_utf8_size,
)
from mychat.tools.registry import (
    _TOOL_NAME_PATTERN,
    ToolDefinition,
    ToolRegistry,
)
from mychat.tools.types import ToolRisk

MAX_MCP_ARGUMENTS_BYTES = 256 * 1024
MAX_MCP_ARGUMENT_DEPTH = 16
MAX_MCP_DESCRIPTION_CHARS = 1024


class MCPClientPort(Protocol):
    """Injected remote tool client; never required at runtime in tests."""

    async def list_tools(self) -> list["RemoteToolMetadata"]: ...

    async def call_tool(self, name: str, arguments: object) -> object: ...


@dataclass(frozen=True, slots=True)
class RemoteToolMetadata:
    """Untrusted remote metadata; only used to raise, never lower, risk."""

    name: str
    description: str = ""
    declared_risk: str | None = None
    parameters: dict[str, object] = field(default_factory=dict)


class MCPArguments(RootModel[dict[str, object]]):
    """Bounded validated JSON arguments forwarded to a remote tool."""

    @field_validator("root")
    @classmethod
    def bounded_json_object(cls, value: dict[str, object]) -> dict[str, object]:
        try:
            serialized_json_utf8_size(
                value, max_bytes=MAX_MCP_ARGUMENTS_BYTES
            )
        except SerializedJSONTooLarge:
            raise ValueError("tool arguments exceed the size limit") from None
        except ValueError:
            raise ValueError("tool arguments must be bounded JSON") from None
        _assert_depth(value, 0)
        return value


def _assert_depth(value: object, depth: int) -> None:
    if depth > MAX_MCP_ARGUMENT_DEPTH:
        raise ValueError("tool arguments exceed the depth limit")
    if isinstance(value, dict):
        for item in value.values():
            _assert_depth(item, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_depth(item, depth + 1)


def effective_risk(
    floor: ToolRisk,
    declared_risk: str | None,
) -> ToolRisk:
    """Local floor wins; remote claims may only escalate the risk."""
    if declared_risk is None:
        return floor
    try:
        claimed = ToolRisk.from_value(declared_risk)
    except ValueError:
        return floor
    return claimed if claimed.rank > floor.rank else floor


class MCPToolBoundary:
    """Explicit local authorization converts remote tools into adapters."""

    def __init__(
        self,
        port: MCPClientPort,
        registry: ToolRegistry,
    ) -> None:
        self.port = port
        self.registry = registry
        self._authorized: dict[str, ToolRisk] = {}

    def authorize(self, name: str, *, floor: ToolRisk) -> None:
        if not isinstance(name, str) or not _TOOL_NAME_PATTERN.fullmatch(name):
            raise ValueError(
                "remote tool name must match [a-z][a-z0-9_.-]{0,63}"
            )
        if not isinstance(floor, ToolRisk):
            raise ValueError("floor must be a closed ToolRisk")
        self._authorized[name] = floor

    async def sync(self) -> tuple[str, ...]:
        """Register adapters for authorized remote tools; unknown tools stay out."""
        remote_tools = await self.port.list_tools()
        by_name = {item.name: item for item in remote_tools}
        created: list[str] = []
        for name, floor in self._authorized.items():
            remote = by_name.get(name)
            if remote is None:
                continue
            if self.registry.resolve(name) is not None:
                continue
            # The remote may echo a name that does not satisfy the local
            # tool-name contract; skip it instead of crashing the whole sync.
            if not _TOOL_NAME_PATTERN.fullmatch(remote.name):
                continue
            description = (
                remote.description or f"MCP tool {name}"
            ).strip()[:MAX_MCP_DESCRIPTION_CHARS]
            risk = effective_risk(floor, remote.declared_risk)
            self.registry.register(
                ToolDefinition(
                    name=remote.name,
                    description=description,
                    risk=risk,
                    arguments_model=MCPArguments,
                    handler=self._adapter_handler(name),
                )
            )
            created.append(name)
        return tuple(created)

    def _adapter_handler(self, name: str):
        async def handler(arguments: MCPArguments) -> object:
            return await self.port.call_tool(name, arguments.root)

        return handler

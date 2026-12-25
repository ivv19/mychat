"""Closed tool risk, approval state, and result types."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import TypeAlias

from pydantic import BaseModel


class ToolRisk(StrEnum):
    READ = "read"
    WRITE = "write"
    EXTERNAL = "external"
    DESTRUCTIVE = "destructive"

    @property
    def rank(self) -> int:
        return {
            ToolRisk.READ: 0,
            ToolRisk.WRITE: 1,
            ToolRisk.EXTERNAL: 2,
            ToolRisk.DESTRUCTIVE: 3,
        }[self]

    @classmethod
    def from_value(cls, value: object) -> "ToolRisk":
        try:
            return cls(str(value))
        except (TypeError, ValueError):
            raise ValueError("unsupported tool risk") from None


class ToolApprovalState(StrEnum):
    PENDING = "pending"
    EXECUTING = "executing"
    CONSUMED = "consumed"
    REJECTED = "rejected"
    EXPIRED = "expired"
    FAILED = "failed"


class ToolRequestOrigin(StrEnum):
    USER = "user"
    PROACTIVE = "proactive"
    INTERNAL = "internal"


class ToolErrorCategory(StrEnum):
    HANDLER_FAILED = "handler_failed"
    DEFINITION_CHANGED = "definition_changed"
    INVALID_ARGUMENTS = "invalid_arguments"
    NOT_FOUND = "not_found"
    EXPIRED = "expired"
    REJECTED = "rejected"
    ALREADY_CLAIMED = "already_claimed"


ToolResult: TypeAlias = object
ToolHandler: TypeAlias = Callable[[BaseModel], object | Awaitable[object]]

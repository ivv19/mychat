"""Metadata-only tool listing, request, and one-shot approval endpoints."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from mychat.tools.registry import ToolDefinition
from mychat.tools.service import (
    ToolApprovalUnavailableError,
    ToolArgumentError,
    ToolExecutionResult,
    ToolNotFoundError,
    ToolService,
)
from mychat.tools.types import ToolRequestOrigin

router = APIRouter(prefix="/v1", tags=["tools"])


class ToolRequestInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arguments: object = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ApprovalView:
    approval: object

    def payload(self) -> dict[str, object]:
        item = self.approval
        return {
            "id": str(item.id),
            "tool_name": item.tool_name,
            "declared_risk": item.declared_risk,
            "arguments": json.loads(item.canonical_arguments_json),
            "request_origin": item.request_origin,
            "state": item.state,
            "created_at": item.created_at.isoformat(),
            "expires_at": item.expires_at.isoformat(),
            "claimed_at": (
                item.claimed_at.isoformat() if item.claimed_at else None
            ),
            "completed_at": (
                item.completed_at.isoformat() if item.completed_at else None
            ),
            "result_code": item.result_code,
            "error_category": item.error_category,
        }


def _definition_payload(definition: ToolDefinition) -> dict[str, object]:
    return {
        "name": definition.name,
        "description": definition.description,
        "risk": definition.risk.value,
        "parameters": definition.arguments_model.model_json_schema(),
    }


def _service(request: Request) -> ToolService:
    return request.app.state.tool_service


def _execution_response(result: ToolExecutionResult) -> dict[str, object]:
    if result.executed:
        return {"executed": True, "result": result.result}
    assert result.approval_id is not None
    return {
        "executed": False,
        "approval": {
            "id": str(result.approval_id),
            "state": result.state,
            "result_code": result.result_code,
        },
    }


@router.get("/tools")
async def list_tools(request: Request) -> dict[str, object]:
    registry = request.app.state.tool_registry
    return {
        "object": "list",
        "data": [_definition_payload(item) for item in registry.list()],
    }


@router.post("/tools/{name}/requests")
async def request_tool(
    name: str,
    data: ToolRequestInput,
    request: Request,
) -> dict[str, object]:
    service = _service(request)
    try:
        result = await service.request(
            name,
            data.arguments,
            trusted_origin=ToolRequestOrigin.USER,
        )
    except ToolNotFoundError:
        raise HTTPException(status_code=404, detail="tool not found") from None
    except ToolArgumentError:
        raise HTTPException(
            status_code=422, detail="invalid tool arguments"
        ) from None
    return _execution_response(result)


@router.get("/tool-approvals")
async def list_approvals(
    request: Request,
    state: str | None = None,
    limit: int = 100,
) -> dict[str, object]:
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=422, detail="limit must be 1..100")
    items = await _service(request).list(state=state, limit=limit)
    return {
        "object": "list",
        "data": [ApprovalView(item).payload() for item in items],
    }


@router.get("/tool-approvals/{approval_id}")
async def get_approval(
    approval_id: UUID,
    request: Request,
) -> dict[str, object]:
    item = await _service(request).get(approval_id)
    if item is None:
        raise HTTPException(status_code=404, detail="approval not found")
    return ApprovalView(item).payload()


@router.post("/tool-approvals/{approval_id}/approve")
async def approve_tool(
    approval_id: UUID,
    request: Request,
) -> dict[str, object]:
    try:
        result = await _service(request).approve(approval_id)
    except ToolNotFoundError:
        raise HTTPException(status_code=404, detail="approval not found") from None
    except ToolApprovalUnavailableError as exc:
        raise HTTPException(
            status_code=409, detail="approval is not executable"
        ) from None
    return _execution_response(result)


@router.post("/tool-approvals/{approval_id}/reject")
async def reject_tool(
    approval_id: UUID,
    request: Request,
) -> dict[str, object]:
    try:
        result = await _service(request).reject(approval_id)
    except ToolNotFoundError:
        raise HTTPException(status_code=404, detail="approval not found") from None
    except ToolApprovalUnavailableError:
        raise HTTPException(
            status_code=409, detail="approval is not rejectable"
        ) from None
    return _execution_response(result)

"""Passive public metadata for the closed model catalog."""

from __future__ import annotations

from fastapi import APIRouter, Request

from .catalog import MODEL_CATALOG


router = APIRouter(prefix="/v1", tags=["models"])


@router.get("/models")
async def list_models(request: Request) -> dict[str, object]:
    registry = request.app.state.provider_registry
    availability = registry.list_model_availability()
    any_available = bool(registry.available_models)
    data: list[dict[str, object]] = []
    for model_id in MODEL_CATALOG.model_ids:
        spec = MODEL_CATALOG.get(model_id)
        if model_id == "mychat-auto":
            available = any_available
            health = "derived"
        else:
            available = availability[model_id]
            health = "unknown" if available else "unavailable"
        data.append(
            {
                "id": spec.model_id,
                "object": "model",
                "owned_by": "mychat",
                "provider": spec.provider,
                "trust": spec.trust,
                "context_window_tokens": spec.context_window_tokens,
                "supports_tools": spec.supports_tools,
                "thinking_policy": spec.thinking_policy,
                "available": available,
                "health": health,
            }
        )
    return {"object": "list", "data": data}

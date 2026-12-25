"""HTTP boundary for versioned persona operations."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.db import get_session
from mychat.persona.models import (
    PersonaAuditEvent,
    PersonaCoreVersion,
    PersonaOverlayVersion,
    PersonaTraitPolicy,
)
from mychat.persona.schemas import (
    ActivateInput,
    CoreUpdate,
    OverlayProposalInput,
    RollbackInput,
    TraitLockInput,
)
from mychat.persona.service import PersonaService, as_utc

router = APIRouter(prefix="/v1/persona", tags=["persona"])


def serialize_core(item: PersonaCoreVersion) -> dict[str, object]:
    return {
        "id": str(item.id),
        "version": item.version,
        "is_current": item.is_current,
        "parent_id": str(item.parent_id) if item.parent_id else None,
        "document": item.document,
        "diff": item.diff,
        "reason": item.reason,
        "actor": item.actor,
        "created_at": as_utc(item.created_at),
    }


def serialize_overlay(item: PersonaOverlayVersion) -> dict[str, object]:
    return {
        "id": str(item.id),
        "trait": item.trait,
        "version": item.version,
        "parent_id": str(item.parent_id) if item.parent_id else None,
        "target": item.target,
        "delta": item.delta,
        "state": item.state,
        "evidence_ids": item.evidence_message_ids,
        "reason": item.reason,
        "actor": item.actor,
        "valid_from": as_utc(item.valid_from),
        "valid_to": as_utc(item.valid_to),
        "created_at": as_utc(item.created_at),
        "updated_at": as_utc(item.updated_at),
    }


def serialize_policy(item: PersonaTraitPolicy) -> dict[str, object]:
    return {"trait": item.trait, "locked": item.locked}


def serialize_audit(item: PersonaAuditEvent) -> dict[str, object]:
    return {
        "id": str(item.id),
        "action": item.action,
        "actor": item.actor,
        "core_version_id": (
            str(item.core_version_id) if item.core_version_id else None
        ),
        "overlay_version_id": (
            str(item.overlay_version_id) if item.overlay_version_id else None
        ),
        "trait": item.trait,
        "created_at": as_utc(item.created_at),
    }


@router.get("")
async def current_persona(
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    service = PersonaService(session)
    core = await service.current_core()
    return {
        "core": serialize_core(core) if core is not None else None,
        "overlays": [
            serialize_overlay(item) for item in await service.active_overlays()
        ],
        "policies": [
            serialize_policy(item) for item in await service.policies()
        ],
    }


@router.get("/core/history")
async def core_history(
    session: AsyncSession = Depends(get_session),
) -> list[dict[str, object]]:
    return [
        serialize_core(item)
        for item in await PersonaService(session).core_history()
    ]


@router.put("/core", status_code=201)
async def update_core(
    data: CoreUpdate,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    item = await PersonaService(session).update_core(
        data.document,
        diff=data.diff,
        reason=data.reason,
        actor=data.actor,
    )
    return serialize_core(item)


@router.post("/overlays/proposals", status_code=201)
async def propose_overlay(
    data: OverlayProposalInput,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    item = await PersonaService(session).propose_overlay(
        data.trait,
        data.target,
        data.evidence_ids,
        data.reason,
        actor=data.actor,
    )
    return serialize_overlay(item)


@router.post("/overlays/{proposal_id}/activate")
async def activate_overlay(
    proposal_id: UUID,
    data: ActivateInput | None = None,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    payload = data or ActivateInput()
    item = await PersonaService(session).activate(
        proposal_id,
        actor=payload.actor,
    )
    return serialize_overlay(item)


@router.post("/overlays/{trait}/rollback", status_code=201)
async def rollback_overlay(
    trait: str,
    data: RollbackInput,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    item = await PersonaService(session).rollback(
        trait,
        data.target_version,
        actor=data.actor,
    )
    return serialize_overlay(item)


@router.put("/overlays/{trait}/lock")
async def set_trait_lock(
    trait: str,
    data: TraitLockInput,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    item = await PersonaService(session).set_lock(
        trait, data.locked, actor=data.actor
    )
    return serialize_policy(item)


@router.get("/audit")
async def persona_audit(
    session: AsyncSession = Depends(get_session),
) -> list[dict[str, object]]:
    return [
        serialize_audit(item) for item in await PersonaService(session).audit()
    ]

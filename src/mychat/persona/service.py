"""Authorization and transition rules for the versioned persona."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.persona.models import (
    PersonaAuditEvent,
    PersonaCoreVersion,
    PersonaOverlayVersion,
    PersonaTraitPolicy,
)

PERSONA_ADVISORY_LOCK = "SELECT pg_advisory_xact_lock(hashtext(:key))"
CORE_LOCK_KEY = "persona:core"
TRAIT_LOCK_PREFIX = "persona:trait:"
OVERLAY_MAX_DELTA = 0.10
AUTO_OVERLAY_MAX_DELTA = 0.05
ACTIVATION_COOLDOWN = timedelta(hours=24)


def as_utc(value: datetime | None) -> datetime | None:
    """Interpret SQLite's naive datetime reads as UTC and normalize aware values."""

    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _now() -> datetime:
    return datetime.now(UTC)


def _http_error(status: int, detail: str) -> HTTPException:
    return HTTPException(status_code=status, detail=detail)


def _normalize_trait(trait: str) -> str:
    if not isinstance(trait, str):
        raise _http_error(422, "trait must be a string")
    normalized = trait.strip()
    if not normalized or len(normalized) > 100:
        raise _http_error(422, "trait must be non-empty and at most 100 characters")
    return normalized


def _normalize_evidence(evidence_ids: list[str], *, status: int) -> list[str]:
    if not isinstance(evidence_ids, list):
        raise _http_error(status, "evidence IDs must be a list")
    if any(not isinstance(item, str) for item in evidence_ids):
        raise _http_error(status, "evidence IDs must be strings")
    normalized = [item.strip() for item in evidence_ids]
    if (
        any(not item for item in normalized)
        or len(normalized) < 3
        or len(set(normalized)) != len(normalized)
    ):
        raise _http_error(
            status,
            "at least three distinct non-empty evidence message IDs are required",
        )
    return normalized


def _validate_target(target: float) -> float:
    if isinstance(target, bool) or not isinstance(target, (int, float)):
        raise _http_error(422, "target must be numeric")
    numeric = float(target)
    if not math.isfinite(numeric) or numeric < -1 or numeric > 1:
        raise _http_error(422, "target must be between -1 and 1")
    return numeric


def _transition_time(value: datetime | None) -> datetime:
    resolved = value or _now()
    if resolved.tzinfo is None or resolved.utcoffset() is None:
        raise _http_error(422, "transition time must be timezone-aware")
    return resolved.astimezone(UTC)


class PersonaService:
    """Coordinates persona heads while preserving every historical version."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    @property
    def _is_postgresql(self) -> bool:
        return bool(
            self.session.bind and self.session.bind.dialect.name == "postgresql"
        )

    def _for_update(self, statement):
        if self._is_postgresql:
            statement = statement.with_for_update()
        return statement.execution_options(populate_existing=True)

    async def _lock(self, key: str) -> None:
        if self._is_postgresql:
            await self.session.execute(text(PERSONA_ADVISORY_LOCK), {"key": key})

    async def _lock_core(self) -> None:
        await self._lock(CORE_LOCK_KEY)

    async def _lock_trait(self, trait: str) -> None:
        await self._lock(f"{TRAIT_LOCK_PREFIX}{trait}")

    def _current_core_statement(self):
        return self._for_update(
            select(PersonaCoreVersion).where(
                PersonaCoreVersion.is_current.is_(True)
            )
        )

    def _policy_statement(self, trait: str):
        return self._for_update(
            select(PersonaTraitPolicy).where(PersonaTraitPolicy.trait == trait)
        )

    def _active_statement(self, trait: str):
        return self._for_update(
            select(PersonaOverlayVersion).where(
                PersonaOverlayVersion.trait == trait,
                PersonaOverlayVersion.state == "active",
                PersonaOverlayVersion.valid_to.is_(None),
            )
        )

    def _latest_statement(self, trait: str):
        return self._for_update(
            select(PersonaOverlayVersion)
            .where(PersonaOverlayVersion.trait == trait)
            .order_by(PersonaOverlayVersion.version.desc())
            .limit(1)
        )

    def _overlay_by_id_statement(self, version_id: UUID):
        return self._for_update(
            select(PersonaOverlayVersion).where(
                PersonaOverlayVersion.id == version_id
            )
        )

    async def _audit(
        self,
        action: str,
        actor: str,
        *,
        core_version_id: UUID | None = None,
        overlay_version_id: UUID | None = None,
        trait: str | None = None,
    ) -> PersonaAuditEvent:
        event = PersonaAuditEvent(
            action=action,
            actor=actor,
            core_version_id=core_version_id,
            overlay_version_id=overlay_version_id,
            trait=trait,
            created_at=_now(),
        )
        self.session.add(event)
        await self.session.flush()
        return event

    async def current_core(self) -> PersonaCoreVersion | None:
        return await self.session.scalar(
            select(PersonaCoreVersion).where(
                PersonaCoreVersion.is_current.is_(True)
            )
        )

    async def core_history(self) -> list[PersonaCoreVersion]:
        return list(
            (
                await self.session.scalars(
                    select(PersonaCoreVersion).order_by(
                        PersonaCoreVersion.version
                    )
                )
            ).all()
        )

    async def update_core(
        self,
        document: dict[str, object],
        *,
        diff: dict[str, object] | None = None,
        reason: str | None = None,
        actor: str,
    ) -> PersonaCoreVersion:
        if actor != "user":
            raise _http_error(403, "only the user may update the core persona")
        if not isinstance(document, dict) or not isinstance(diff or {}, dict):
            raise _http_error(422, "persona document and diff must be JSON objects")

        await self._lock_core()
        current = await self.session.scalar(self._current_core_statement())
        version = 1
        parent_id = None
        if current is not None:
            current.is_current = False
            version = current.version + 1
            parent_id = current.id
            await self.session.flush()

        new_version = PersonaCoreVersion(
            version=version,
            is_current=True,
            parent_id=parent_id,
            document=document,
            diff=diff or {},
            reason=reason,
            actor=actor,
        )
        self.session.add(new_version)
        await self.session.flush()
        await self._audit(
            "core_updated", actor, core_version_id=new_version.id
        )
        return new_version

    async def policies(self) -> list[PersonaTraitPolicy]:
        return list(
            (
                await self.session.scalars(
                    select(PersonaTraitPolicy).order_by(
                        PersonaTraitPolicy.trait
                    )
                )
            ).all()
        )

    async def policy(self, trait: str) -> PersonaTraitPolicy | None:
        normalized = _normalize_trait(trait)
        return await self.session.get(PersonaTraitPolicy, normalized)

    async def set_lock(
        self, trait: str, locked: bool, *, actor: str
    ) -> PersonaTraitPolicy:
        if actor != "user":
            raise _http_error(403, "only the user may change a trait lock")
        normalized = _normalize_trait(trait)
        if not isinstance(locked, bool):
            raise _http_error(422, "locked must be boolean")

        await self._lock_trait(normalized)
        policy = await self.session.scalar(self._policy_statement(normalized))
        if policy is None:
            policy = PersonaTraitPolicy(trait=normalized, locked=locked)
            self.session.add(policy)
            await self.session.flush()
        elif policy.locked != locked:
            policy.locked = locked
            await self.session.flush()
        else:
            return policy

        action = "trait_locked" if locked else "trait_unlocked"
        await self._audit(action, actor, trait=normalized)
        return policy

    async def active_overlays(self) -> list[PersonaOverlayVersion]:
        return list(
            (
                await self.session.scalars(
                    select(PersonaOverlayVersion)
                    .where(
                        PersonaOverlayVersion.state == "active",
                        PersonaOverlayVersion.valid_to.is_(None),
                    )
                    .order_by(PersonaOverlayVersion.trait)
                )
            ).all()
        )

    async def overlay_history(self, trait: str) -> list[PersonaOverlayVersion]:
        normalized = _normalize_trait(trait)
        return list(
            (
                await self.session.scalars(
                    select(PersonaOverlayVersion)
                    .where(PersonaOverlayVersion.trait == normalized)
                    .order_by(PersonaOverlayVersion.version)
                )
            ).all()
        )

    async def propose_overlay(
        self,
        trait: str,
        target: float,
        evidence_ids: list[str],
        reason: str | None = None,
        *,
        actor: str = "adaptive",
    ) -> PersonaOverlayVersion:
        if actor != "adaptive":
            raise _http_error(403, "only the adaptive engine may propose an overlay")
        normalized_trait = _normalize_trait(trait)
        normalized_evidence = _normalize_evidence(evidence_ids, status=422)
        normalized_target = _validate_target(target)

        await self._lock_trait(normalized_trait)
        policy = await self.session.scalar(
            self._policy_statement(normalized_trait)
        )
        if policy is not None and policy.locked:
            raise _http_error(409, "persona trait is locked")
        active = await self.session.scalar(
            self._active_statement(normalized_trait)
        )
        latest_activation = await self.session.scalar(
            self._for_update(
                select(PersonaOverlayVersion)
                .where(
                    PersonaOverlayVersion.trait == normalized_trait,
                    PersonaOverlayVersion.valid_from.is_not(None),
                )
                .order_by(PersonaOverlayVersion.valid_from.desc())
                .limit(1)
            )
        )
        if latest_activation is not None:
            previous_start = as_utc(latest_activation.valid_from)
            assert previous_start is not None
            if _now() - previous_start < ACTIVATION_COOLDOWN:
                raise _http_error(409, "persona trait is in its 24-hour cooldown")
        baseline = active.target if active is not None else 0.0
        delta = normalized_target - baseline
        if abs(delta) > OVERLAY_MAX_DELTA:
            raise _http_error(409, "overlay delta exceeds 0.10")
        latest = await self.session.scalar(
            self._latest_statement(normalized_trait)
        )

        proposal = PersonaOverlayVersion(
            trait=normalized_trait,
            version=1 if latest is None else latest.version + 1,
            parent_id=latest.id if latest is not None else None,
            target=normalized_target,
            delta=delta,
            state="proposed",
            evidence_message_ids=normalized_evidence,
            reason=reason,
            actor=actor,
        )
        self.session.add(proposal)
        await self.session.flush()
        await self._audit(
            "overlay_proposed",
            actor,
            overlay_version_id=proposal.id,
            trait=normalized_trait,
        )
        return proposal

    async def _commit_activation(
        self,
        proposal: PersonaOverlayVersion,
        active: PersonaOverlayVersion | None,
        when: datetime,
        *,
        actor: str,
        audit_action: str,
        delta: float,
    ) -> PersonaOverlayVersion:
        if active is not None:
            active.valid_to = when
            await self.session.flush()
        proposal.state = "active"
        proposal.valid_from = when
        proposal.valid_to = None
        proposal.delta = delta
        proposal.parent_id = active.id if active is not None else proposal.parent_id
        await self.session.flush()
        await self._audit(
            audit_action,
            actor,
            overlay_version_id=proposal.id,
            trait=proposal.trait,
        )
        return proposal

    async def _check_activation(
        self, proposal_id: UUID, when: datetime
    ) -> tuple[PersonaOverlayVersion, PersonaOverlayVersion | None, float]:
        """Lock the trait and validate state, evidence, lock, delta, cooldown."""
        hint = await self.session.get(PersonaOverlayVersion, proposal_id)
        if hint is None:
            raise _http_error(404, "overlay proposal not found")
        await self._lock_trait(hint.trait)
        proposal = await self.session.scalar(
            self._overlay_by_id_statement(proposal_id)
        )
        if proposal is None:
            raise _http_error(404, "overlay proposal not found")
        if proposal.state != "proposed":
            raise _http_error(409, "overlay version is not a proposal")
        _normalize_evidence(proposal.evidence_message_ids, status=409)
        policy = await self.session.scalar(
            self._policy_statement(proposal.trait)
        )
        if policy is not None and policy.locked:
            raise _http_error(409, "persona trait is locked")
        active = await self.session.scalar(
            self._active_statement(proposal.trait)
        )
        baseline = active.target if active is not None else 0.0
        delta = proposal.target - baseline
        if abs(delta) > OVERLAY_MAX_DELTA:
            raise _http_error(409, "overlay delta exceeds 0.10")
        latest_activation = await self.session.scalar(
            self._for_update(
                select(PersonaOverlayVersion)
                .where(
                    PersonaOverlayVersion.trait == proposal.trait,
                    PersonaOverlayVersion.valid_from.is_not(None),
                )
                .order_by(PersonaOverlayVersion.valid_from.desc())
                .limit(1)
            )
        )
        if latest_activation is not None:
            previous_start = as_utc(latest_activation.valid_from)
            assert previous_start is not None
            if when - previous_start < ACTIVATION_COOLDOWN:
                raise _http_error(409, "persona trait is in its 24-hour cooldown")
        return proposal, active, delta

    async def activate(
        self,
        proposal_id: UUID,
        *,
        actor: str = "user",
        at: datetime | None = None,
    ) -> PersonaOverlayVersion:
        if actor != "user":
            raise _http_error(403, "only the user may activate an overlay")
        when = _transition_time(at)
        proposal, active, delta = await self._check_activation(proposal_id, when)
        return await self._commit_activation(
            proposal,
            active,
            when,
            actor=actor,
            audit_action="overlay_activated",
            delta=delta,
        )

    async def auto_activate(
        self,
        proposal_id: UUID,
        *,
        at: datetime | None = None,
    ) -> PersonaOverlayVersion:
        """Activate a small adaptive proposal without a user click.

        Only proposals created by the adaptive engine with an absolute delta
        no larger than AUTO_OVERLAY_MAX_DELTA may auto-activate; the change
        stays versioned, audited, and fully reversible through rollback.
        """
        hint = await self.session.get(PersonaOverlayVersion, proposal_id)
        if hint is None:
            raise _http_error(404, "overlay proposal not found")
        if hint.actor != "adaptive":
            raise _http_error(403, "only adaptive proposals may auto-activate")
        when = _transition_time(at)
        proposal, active, delta = await self._check_activation(proposal_id, when)
        if abs(delta) > AUTO_OVERLAY_MAX_DELTA:
            raise _http_error(409, "adaptive auto-activation is limited to 0.05")
        return await self._commit_activation(
            proposal,
            active,
            when,
            actor="adaptive",
            audit_action="overlay_auto_activated",
            delta=delta,
        )

    async def rollback(
        self,
        trait: str,
        target_version: int,
        *,
        actor: str = "user",
        at: datetime | None = None,
    ) -> PersonaOverlayVersion:
        if actor != "user":
            raise _http_error(403, "only the user may roll back an overlay")
        normalized = _normalize_trait(trait)
        when = _transition_time(at)
        if isinstance(target_version, bool) or target_version < 1:
            raise _http_error(422, "target_version must be positive")

        await self._lock_trait(normalized)
        policy = await self.session.scalar(self._policy_statement(normalized))
        if policy is not None and policy.locked:
            raise _http_error(409, "persona trait is locked")
        target = await self.session.scalar(
            self._for_update(
                select(PersonaOverlayVersion).where(
                    PersonaOverlayVersion.trait == normalized,
                    PersonaOverlayVersion.version == target_version,
                )
            )
        )
        if target is None:
            raise _http_error(404, "historical overlay version not found")
        if target.valid_from is None:
            raise _http_error(409, "rollback target was never active")
        _normalize_evidence(target.evidence_message_ids, status=409)
        active = await self.session.scalar(self._active_statement(normalized))
        latest = await self.session.scalar(self._latest_statement(normalized))
        if active is not None:
            active_start = as_utc(active.valid_from)
            if active_start is not None and when < active_start:
                raise _http_error(
                    409, "rollback time is earlier than the active interval"
                )
            active.valid_to = when
            active.state = "rolled_back"
            await self.session.flush()

        baseline = active.target if active is not None else 0.0
        restored = PersonaOverlayVersion(
            trait=normalized,
            version=1 if latest is None else latest.version + 1,
            parent_id=active.id if active is not None else None,
            target=target.target,
            delta=target.target - baseline,
            state="active",
            evidence_message_ids=list(target.evidence_message_ids),
            reason=f"rollback to version {target_version}",
            actor=actor,
            valid_from=when,
        )
        self.session.add(restored)
        await self.session.flush()
        await self._audit(
            "overlay_rolled_back",
            actor,
            overlay_version_id=restored.id,
            trait=normalized,
        )
        return restored

    async def audit(self) -> list[PersonaAuditEvent]:
        return list(
            (
                await self.session.scalars(
                    select(PersonaAuditEvent).order_by(
                        PersonaAuditEvent.created_at,
                        PersonaAuditEvent.id,
                    )
                )
            ).all()
        )

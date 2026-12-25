"""Append-preserving records for the core persona and adaptive overlays."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Uuid,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from mychat.db import Base


class PersonaCoreVersion(Base):
    """One complete, user-authored version of the immutable core persona."""

    __tablename__ = "persona_core_versions"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint("version > 0", name="ck_persona_core_version_positive"),
        CheckConstraint("actor = 'user'", name="ck_persona_core_actor_user"),
        UniqueConstraint("version", name="uq_persona_core_version"),
        Index(
            "uq_current_persona_core",
            "is_current",
            unique=True,
            sqlite_where=text("is_current"),
            postgresql_where=text("is_current"),
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    is_current: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True
    )
    parent_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("persona_core_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    document: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
    diff: Mapped[dict[str, object]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    reason: Mapped[str | None] = mapped_column(String(500), nullable=True)
    actor: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class PersonaOverlayVersion(Base):
    """A proposed or historically active value for one adaptive trait."""

    __tablename__ = "persona_overlay_versions"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "length(trim(trait)) > 0",
            name="ck_persona_overlay_trait_nonblank",
        ),
        CheckConstraint(
            "target >= -1 AND target <= 1",
            name="ck_persona_overlay_target",
        ),
        CheckConstraint(
            "actor = 'user' OR (delta >= -0.10 AND delta <= 0.10)",
            name="ck_persona_overlay_adaptive_delta",
        ),
        CheckConstraint(
            "valid_to IS NULL OR (valid_from IS NOT NULL AND valid_to >= valid_from)",
            name="ck_persona_overlay_valid_interval",
        ),
        CheckConstraint(
            "version > 0", name="ck_persona_overlay_version_positive"
        ),
        CheckConstraint(
            "state IN ('proposed', 'active', 'rolled_back', 'rejected')",
            name="ck_persona_overlay_state",
        ),
        CheckConstraint(
            "length(trim(actor)) > 0",
            name="ck_persona_overlay_actor_nonblank",
        ),
        UniqueConstraint(
            "trait", "version", name="uq_persona_overlay_trait_version"
        ),
        Index(
            "uq_current_persona_overlay_trait",
            "trait",
            unique=True,
            sqlite_where=text("state = 'active' AND valid_to IS NULL"),
            postgresql_where=text("state = 'active' AND valid_to IS NULL"),
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    trait: Mapped[str] = mapped_column(String(100), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("persona_overlay_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    target: Mapped[float] = mapped_column(Float, nullable=False)
    delta: Mapped[float] = mapped_column(Float, nullable=False)
    state: Mapped[str] = mapped_column(String(24), nullable=False)
    evidence_message_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    reason: Mapped[str | None] = mapped_column(String(500), nullable=True)
    actor: Mapped[str] = mapped_column(String(64), nullable=False)
    valid_from: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    valid_to: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class PersonaTraitPolicy(Base):
    """The user-controlled lock for one trait."""

    __tablename__ = "persona_trait_policies"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "length(trim(trait)) > 0",
            name="ck_persona_trait_policy_trait_nonblank",
        ),
    )

    trait: Mapped[str] = mapped_column(String(100), primary_key=True)
    locked: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class PersonaAuditEvent(Base):
    """An allowlisted, content-free record of a persona transition."""

    __tablename__ = "persona_audit_events"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "length(trim(action)) > 0",
            name="ck_persona_audit_action_nonblank",
        ),
        CheckConstraint(
            "length(trim(actor)) > 0",
            name="ck_persona_audit_actor_nonblank",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    actor: Mapped[str] = mapped_column(String(64), nullable=False)
    core_version_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("persona_core_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    overlay_version_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("persona_overlay_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    trait: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

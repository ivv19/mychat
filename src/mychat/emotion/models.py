"""Persistent emotion baseline and append-only state snapshots."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import CheckConstraint, DateTime, Float, Integer, String, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from mychat.db import Base


class EmotionBaseline(Base):
    """Singleton coordinates and decay rates for emotional state."""

    __tablename__ = "emotion_baselines"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_emotion_baseline_singleton"),
        CheckConstraint(
            "valence >= -1 AND valence <= 1",
            name="ck_emotion_baseline_valence",
        ),
        CheckConstraint(
            "arousal >= 0 AND arousal <= 1",
            name="ck_emotion_baseline_arousal",
        ),
        CheckConstraint(
            "trust >= 0 AND trust <= 1",
            name="ck_emotion_baseline_trust",
        ),
        CheckConstraint(
            "intimacy >= 0 AND intimacy <= 1",
            name="ck_emotion_baseline_intimacy",
        ),
        CheckConstraint(
            "concern >= 0 AND concern <= 1",
            name="ck_emotion_baseline_concern",
        ),
        CheckConstraint(
            "curiosity >= 0 AND curiosity <= 1",
            name="ck_emotion_baseline_curiosity",
        ),
        CheckConstraint(
            "fear >= 0 AND fear <= 1",
            name="ck_emotion_baseline_fear",
        ),
        CheckConstraint(
            "valence_half_life_seconds > 0",
            name="ck_emotion_baseline_valence_half_life",
        ),
        CheckConstraint(
            "arousal_half_life_seconds > 0",
            name="ck_emotion_baseline_arousal_half_life",
        ),
        CheckConstraint(
            "trust_half_life_seconds > 0",
            name="ck_emotion_baseline_trust_half_life",
        ),
        CheckConstraint(
            "intimacy_half_life_seconds > 0",
            name="ck_emotion_baseline_intimacy_half_life",
        ),
        CheckConstraint(
            "concern_half_life_seconds > 0",
            name="ck_emotion_baseline_concern_half_life",
        ),
        CheckConstraint(
            "curiosity_half_life_seconds > 0",
            name="ck_emotion_baseline_curiosity_half_life",
        ),
        CheckConstraint(
            "fear_half_life_seconds > 0",
            name="ck_emotion_baseline_fear_half_life",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    valence: Mapped[float] = mapped_column(Float, nullable=False)
    arousal: Mapped[float] = mapped_column(Float, nullable=False)
    trust: Mapped[float] = mapped_column(Float, nullable=False)
    intimacy: Mapped[float] = mapped_column(Float, nullable=False)
    concern: Mapped[float] = mapped_column(Float, nullable=False)
    curiosity: Mapped[float] = mapped_column(Float, nullable=False)
    fear: Mapped[float] = mapped_column(Float, nullable=False)
    valence_half_life_seconds: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    arousal_half_life_seconds: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    trust_half_life_seconds: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    intimacy_half_life_seconds: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    concern_half_life_seconds: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    curiosity_half_life_seconds: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    fear_half_life_seconds: Mapped[float] = mapped_column(
        Float, nullable=False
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


class EmotionSnapshot(Base):
    """One immutable emotional state produced by an opaque event reference."""

    __tablename__ = "emotion_snapshots"
    __mapper_args__ = {"eager_defaults": True}
    __table_args__ = (
        CheckConstraint(
            "valence >= -1 AND valence <= 1",
            name="ck_emotion_snapshot_valence",
        ),
        CheckConstraint(
            "arousal >= 0 AND arousal <= 1",
            name="ck_emotion_snapshot_arousal",
        ),
        CheckConstraint(
            "trust >= 0 AND trust <= 1",
            name="ck_emotion_snapshot_trust",
        ),
        CheckConstraint(
            "intimacy >= 0 AND intimacy <= 1",
            name="ck_emotion_snapshot_intimacy",
        ),
        CheckConstraint(
            "concern >= 0 AND concern <= 1",
            name="ck_emotion_snapshot_concern",
        ),
        CheckConstraint(
            "curiosity >= 0 AND curiosity <= 1",
            name="ck_emotion_snapshot_curiosity",
        ),
        CheckConstraint(
            "fear >= 0 AND fear <= 1",
            name="ck_emotion_snapshot_fear",
        ),
        CheckConstraint(
            "length(trim(trigger_ref)) > 0 AND length(trigger_ref) <= 255",
            name="ck_emotion_snapshot_trigger_ref",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    valence: Mapped[float] = mapped_column(Float, nullable=False)
    arousal: Mapped[float] = mapped_column(Float, nullable=False)
    trust: Mapped[float] = mapped_column(Float, nullable=False)
    intimacy: Mapped[float] = mapped_column(Float, nullable=False)
    concern: Mapped[float] = mapped_column(Float, nullable=False)
    curiosity: Mapped[float] = mapped_column(Float, nullable=False)
    fear: Mapped[float] = mapped_column(Float, nullable=False)
    trigger_ref: Mapped[str] = mapped_column(String(255), nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


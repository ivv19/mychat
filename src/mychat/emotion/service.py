"""Bounded emotional-state updates with half-life decay."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.emotion.models import EmotionBaseline, EmotionSnapshot

COORDINATE_BOUNDS: dict[str, tuple[float, float]] = {
    "valence": (-1.0, 1.0),
    "arousal": (0.0, 1.0),
    "trust": (0.0, 1.0),
    "intimacy": (0.0, 1.0),
    "concern": (0.0, 1.0),
    "curiosity": (0.0, 1.0),
    "fear": (0.0, 1.0),
}
DEFAULT_BASELINE: dict[str, float] = {
    "valence": 0.15,
    "arousal": 0.25,
    "trust": 0.75,
    "intimacy": 0.6,
    "concern": 0.5,
    "curiosity": 0.3,
    "fear": 0.12,
}
DEFAULT_HALF_LIFE_SECONDS: dict[str, float] = {
    "valence": 21_600.0,
    "arousal": 3_600.0,
    "trust": 86_400.0,
    "intimacy": 172_800.0,
    "concern": 7_200.0,
    "curiosity": 7_200.0,
    "fear": 21_600.0,
}
# Per-event jump cap. Bumped from 0.15 to ~1.5x so the mood visibly swings
# (more "alive") without letting a single event slam any coordinate.
MAX_EVENT_DELTA = 0.22
MAX_TRIGGER_REF_LENGTH = 255
EMOTION_ADVISORY_LOCK = "SELECT pg_advisory_xact_lock(hashtext(:key))"
EMOTION_HEAD_LOCK_KEY = "emotion:head"


def as_utc(value: datetime | None) -> datetime | None:
    """Normalize aware values and SQLite's naive UTC round-trips."""

    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _now() -> datetime:
    return datetime.now(UTC)


def _error(status: int, detail: str) -> HTTPException:
    return HTTPException(status_code=status, detail=detail)


def _event_time(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise _error(422, "emotion time must be timezone-aware")
    return value.astimezone(UTC)


def _trigger_ref(value: str) -> str:
    if not isinstance(value, str):
        raise _error(422, "trigger_ref must be a string")
    normalized = value.strip()
    if not normalized or len(normalized) > MAX_TRIGGER_REF_LENGTH:
        raise _error(
            422, "trigger_ref must be non-empty and at most 255 characters"
        )
    return normalized


def _deltas(values: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(values, Mapping):
        raise _error(422, "deltas must be an object")
    unknown = set(values) - set(COORDINATE_BOUNDS)
    if unknown:
        raise _error(422, "unknown emotion coordinate")
    normalized: dict[str, float] = {}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _error(422, "emotion deltas must be numeric")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise _error(422, "emotion deltas must be finite")
        normalized[name] = numeric
    return normalized


def _default_baseline() -> EmotionBaseline:
    return EmotionBaseline(
        id=1,
        **DEFAULT_BASELINE,
        **{
            f"{name}_half_life_seconds": value
            for name, value in DEFAULT_HALF_LIFE_SECONDS.items()
        },
    )


def _coordinate_values(record: EmotionBaseline | EmotionSnapshot) -> dict[str, float]:
    return {name: float(getattr(record, name)) for name in COORDINATE_BOUNDS}


def _half_lives(baseline: EmotionBaseline) -> dict[str, float]:
    values = {
        name: float(getattr(baseline, f"{name}_half_life_seconds"))
        for name in COORDINATE_BOUNDS
    }
    if any(not math.isfinite(value) or value <= 0 for value in values.values()):
        raise _error(409, "emotion half-life configuration is invalid")
    return values


@dataclass(frozen=True, slots=True)
class EmotionView:
    valence: float
    arousal: float
    trust: float
    intimacy: float
    concern: float
    curiosity: float
    fear: float
    snapshot_id: UUID | None
    trigger_ref: str | None
    occurred_at: datetime | None
    decayed_at: datetime
    baseline: dict[str, float]
    half_life_seconds: dict[str, float]

    @property
    def coordinates(self) -> dict[str, float]:
        return {
            name: float(getattr(self, name)) for name in COORDINATE_BOUNDS
        }


class EmotionService:
    """Appends serialized emotion snapshots and computes read-only decay views."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    @property
    def _is_postgresql(self) -> bool:
        return bool(
            self.session.bind and self.session.bind.dialect.name == "postgresql"
        )

    async def _lock_head(self) -> None:
        if self._is_postgresql:
            await self.session.execute(
                text(EMOTION_ADVISORY_LOCK), {"key": EMOTION_HEAD_LOCK_KEY}
            )

    def _baseline_statement(self, *, for_update: bool):
        statement = select(EmotionBaseline).where(EmotionBaseline.id == 1)
        if for_update and self._is_postgresql:
            statement = statement.with_for_update()
        return statement.execution_options(populate_existing=True)

    def _latest_statement(self, *, for_update: bool):
        statement = (
            select(EmotionSnapshot)
            .order_by(
                EmotionSnapshot.occurred_at.desc(),
                EmotionSnapshot.created_at.desc(),
                EmotionSnapshot.id.desc(),
            )
            .limit(1)
        )
        if for_update and self._is_postgresql:
            statement = statement.with_for_update()
        return statement.execution_options(populate_existing=True)

    async def _baseline(self, *, persist: bool) -> EmotionBaseline:
        baseline = await self.session.scalar(
            self._baseline_statement(for_update=persist)
        )
        if baseline is not None:
            _half_lives(baseline)
            return baseline
        baseline = _default_baseline()
        if persist:
            self.session.add(baseline)
            await self.session.flush()
        return baseline

    async def baseline(self) -> EmotionBaseline:
        """Return persisted config or a transient default without writing."""

        return await self._baseline(persist=False)

    async def _latest(self, *, for_update: bool) -> EmotionSnapshot | None:
        return await self.session.scalar(
            self._latest_statement(for_update=for_update)
        )

    def _decay(
        self,
        snapshot: EmotionSnapshot | None,
        baseline: EmotionBaseline,
        at: datetime,
    ) -> dict[str, float]:
        baseline_values = _coordinate_values(baseline)
        if snapshot is None:
            return baseline_values
        snapshot_time = as_utc(snapshot.occurred_at)
        assert snapshot_time is not None
        elapsed = (at - snapshot_time).total_seconds()
        if elapsed < 0:
            raise _error(409, "emotion time is earlier than the latest snapshot")
        half_lives = _half_lives(baseline)
        return {
            name: baseline_values[name]
            + (float(getattr(snapshot, name)) - baseline_values[name])
            * 2 ** (-elapsed / half_lives[name])
            for name in COORDINATE_BOUNDS
        }

    async def apply(
        self,
        deltas: Mapping[str, float],
        trigger_ref: str,
        at: datetime,
        *,
        clamp_to_head: bool = False,
    ) -> EmotionSnapshot:
        normalized_deltas = _deltas(deltas)
        reference = _trigger_ref(trigger_ref)
        when = _event_time(at)
        await self._lock_head()
        baseline = await self._baseline(persist=True)
        latest = await self._latest(for_update=True)
        if clamp_to_head and latest is not None:
            latest_time = as_utc(latest.occurred_at)
            assert latest_time is not None
            # Background jobs may finish long after they captured their
            # "now"; attach to the emotion head instead of rejecting the
            # event as out-of-order (same rule as EmotionService.get).
            if when < latest_time:
                when = latest_time
        coordinates = self._decay(latest, baseline, when)

        for name, requested in normalized_deltas.items():
            bounded_delta = max(-MAX_EVENT_DELTA, min(MAX_EVENT_DELTA, requested))
            lower, upper = COORDINATE_BOUNDS[name]
            coordinates[name] = max(
                lower, min(upper, coordinates[name] + bounded_delta)
            )

        snapshot = EmotionSnapshot(
            **coordinates,
            trigger_ref=reference,
            occurred_at=when,
            created_at=_now(),
        )
        self.session.add(snapshot)
        await self.session.flush()
        return snapshot

    async def get(
        self, at: datetime, *, clamp_to_head: bool = False
    ) -> EmotionView:
        when = _event_time(at)
        baseline = await self._baseline(persist=False)
        latest = await self._latest(for_update=False)
        if clamp_to_head and latest is not None:
            latest_time = as_utc(latest.occurred_at)
            assert latest_time is not None
            # Never query before the head: a client-clock-skewed snapshot
            # must not block chat preparation with a 409.
            if when < latest_time:
                when = latest_time
        coordinates = self._decay(latest, baseline, when)
        occurred_at = as_utc(latest.occurred_at) if latest is not None else None
        return EmotionView(
            **coordinates,
            snapshot_id=latest.id if latest is not None else None,
            trigger_ref=latest.trigger_ref if latest is not None else None,
            occurred_at=occurred_at,
            decayed_at=when,
            baseline=_coordinate_values(baseline),
            half_life_seconds=_half_lives(baseline),
        )

    async def reset(self, trigger_ref: str, at: datetime) -> EmotionSnapshot:
        reference = _trigger_ref(trigger_ref)
        when = _event_time(at)
        await self._lock_head()
        baseline = await self._baseline(persist=True)
        latest = await self._latest(for_update=True)
        if latest is not None:
            latest_time = as_utc(latest.occurred_at)
            assert latest_time is not None
            if when < latest_time:
                raise _error(
                    409, "emotion time is earlier than the latest snapshot"
                )
        snapshot = EmotionSnapshot(
            **_coordinate_values(baseline),
            trigger_ref=reference,
            occurred_at=when,
            created_at=_now(),
        )
        self.session.add(snapshot)
        await self.session.flush()
        return snapshot

    async def history(self) -> list[EmotionSnapshot]:
        return list(
            (
                await self.session.scalars(
                    select(EmotionSnapshot).order_by(
                        EmotionSnapshot.occurred_at,
                        EmotionSnapshot.created_at,
                        EmotionSnapshot.id,
                    )
                )
            ).all()
        )


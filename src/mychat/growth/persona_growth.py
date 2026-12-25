"""Daily micro-evolution: small, evidence-backed trait drift within the core.

The runner observes the last two days of conversation plus the emotional
head, asks a cheap model for at most one tiny preference drift, and files it
through the versioned PersonaOverlay pipeline. Nothing can contradict the
user-authored core: deltas are capped at 0.10, activation is limited to 0.05
and every step is versioned, audited, and reversible via rollback.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from mychat.chat.models import ChatMessage, message_allows_growth
from mychat.emotion.service import EmotionService
from mychat.growth.jsonutil import parse_json_object
from mychat.growth.models import GrowthEvent, GrowthSettings
from mychat.growth.service import GrowthService
from mychat.persona.models import PersonaCoreVersion, PersonaOverlayVersion
from mychat.persona.service import PersonaService
from mychat.providers.base import ProviderPort
from mychat.providers.types import (
    ProviderMessage,
    ProviderRequest,
    ProviderUsage,
)

PERSONA_GROWTH_MAX_OUTPUT_TOKENS = 300
PERSONA_GROWTH_TEMPERATURE = 0.7
PERSONA_GROWTH_LOOKBACK_HOURS = 48
PERSONA_GROWTH_MAX_MESSAGES = 30
PERSONA_GROWTH_STRENGTHS = (0.05, 0.10)

# A closed trait taxonomy keeps drift gentle and comparable over time; every
# trait is a modifier that stays inside the fixed core persona.
GROWTH_TRAITS = (
    "playfulness",
    "curiosity",
    "warmth",
    "directness",
    "expressiveness",
    "reflectiveness",
    "independence",
    "patience",
)

logger = logging.getLogger("mychat.growth.persona")


def _now() -> datetime:
    return datetime.now(UTC)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _safe_text(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:limit]


class PersonaGrowthRunner:
    """Proposes (and optionally auto-activates) one small overlay per day."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        provider: ProviderPort | None = None,
        local_model: str | None = None,
        timezone: str = "Asia/Shanghai",
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.session_factory = session_factory
        self._provider = provider
        self._local_model = local_model
        self._clock = clock or _now
        try:
            self._zone = ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("timezone must be a valid IANA zone") from exc

    def _now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise AssertionError("injected clock must return aware UTC")
        return value.astimezone(UTC)

    async def run_if_due(
        self, session: AsyncSession, now: datetime
    ) -> GrowthEvent | None:
        """Run the daily reflection once; return the recorded event, if any."""
        service = GrowthService(session)
        settings = await service.load_settings()
        local_date = now.astimezone(self._zone).date()
        if settings.last_persona_growth_date == local_date:
            return None
        if self._provider is None or not self._local_model:
            return None
        try:
            return await self._run(session, service, settings, now, local_date)
        except Exception as exc:  # never take the background loop down
            logger.warning("persona growth run failed: %s", exc)
            settings.last_persona_growth_date = local_date
            return await service.record_event(
                kind="persona_error",
                detail={"error": str(exc)[:300]},
                local_date=local_date,
            )
    async def _run(
        self,
        session: AsyncSession,
        service: GrowthService,
        settings: GrowthSettings,
        now: datetime,
        local_date: object,
    ) -> GrowthEvent | None:
        messages = await self._recent_messages(session, now)
        if not messages:
            settings.last_persona_growth_date = now.astimezone(self._zone).date()
            return None
        persona = PersonaService(session)
        core = await persona.current_core()
        overlays = await persona.active_overlays()
        emotion = await EmotionService(session).get(now, clamp_to_head=True)
        prompt = self._prompt(core, overlays, emotion, messages)
        text, usage = await self._stream(
            ProviderRequest(
                request_id=f"persona-growth-{uuid.uuid4().hex}",
                model=self._local_model or "",
                messages=(
                    ProviderMessage(role="system", content=prompt),
                    ProviderMessage(
                        role="user",
                        content="Return only the JSON decision described above.",
                    ),
                ),
                max_output_tokens=PERSONA_GROWTH_MAX_OUTPUT_TOKENS,
                temperature=PERSONA_GROWTH_TEMPERATURE,
            )
        )
        local_date = now.astimezone(self._zone).date()
        if not text:
            settings.last_persona_growth_date = local_date
            return await service.record_event(
                kind="persona_growth",
                detail={"proposed": False, "reason": "empty model output"},
                usage=usage,
                local_date=local_date,
            )
        decision = parse_json_object(text) or {}
        if decision.get("propose") is not True:
            settings.last_persona_growth_date = local_date
            return await service.record_event(
                kind="persona_growth",
                detail={"proposed": False, "reason": "no stable signal"},
                usage=usage,
                local_date=local_date,
            )
        trait = str(decision.get("trait") or "").strip().casefold()
        if trait not in GROWTH_TRAITS:
            settings.last_persona_growth_date = local_date
            return await service.record_event(
                kind="persona_growth",
                detail={"proposed": False, "reason": "trait outside taxonomy"},
                usage=usage,
                local_date=local_date,
            )
        direction = str(decision.get("direction") or "").strip().casefold()
        if direction not in {"increase", "decrease"}:
            direction = "increase"
        strength = decision.get("strength")
        if not isinstance(strength, (int, float)) or isinstance(strength, bool):
            strength = 0.05
        strength = min(
            PERSONA_GROWTH_STRENGTHS, key=lambda item: abs(item - float(strength))
        )
        evidence_ids = decision.get("evidence_ids")
        if not isinstance(evidence_ids, list):
            settings.last_persona_growth_date = local_date
            return await service.record_event(
                kind="persona_growth",
                detail={"proposed": False, "reason": "missing evidence"},
                usage=usage,
                local_date=local_date,
            )
        known_ids = {str(item.id) for item in messages}
        evidence = [str(item) for item in evidence_ids if str(item) in known_ids]
        if len(set(evidence)) < 3:
            settings.last_persona_growth_date = local_date
            return await service.record_event(
                kind="persona_growth",
                detail={"proposed": False, "reason": "insufficient evidence"},
                usage=usage,
                local_date=local_date,
            )
        baseline = 0.0
        for overlay in overlays:
            if overlay.trait == trait:
                baseline = float(overlay.target)
                break
        delta = strength if direction == "increase" else -strength
        target = _clamp(baseline + delta, -1.0, 1.0)
        reason = _safe_text(decision.get("reason"), 200) or "daily micro-drift"
        try:
            proposal = await persona.propose_overlay(
                trait,
                target,
                evidence[:5],
                reason=reason,
                actor="adaptive",
            )
        except HTTPException as exc:
            settings.last_persona_growth_date = local_date
            return await service.record_event(
                kind="persona_growth",
                detail={"proposed": False, "reason": str(exc.detail)[:200]},
                usage=usage,
                local_date=local_date,
            )
        activated = False
        if settings.persona_auto_activate and abs(proposal.delta) <= 0.05:
            try:
                await persona.auto_activate(proposal.id, at=now)
                activated = True
            except HTTPException:
                pass
        settings.last_persona_growth_date = local_date
        return await service.record_event(
            kind="persona_growth",
            content=f"{trait} {direction} {strength:g}",
            detail={
                "trait": trait,
                "direction": direction,
                "strength": strength,
                "target": round(target, 4),
                "delta": round(proposal.delta, 4),
                "proposal_id": str(proposal.id),
                "activated": activated,
                "evidence_ids": evidence[:5],
            },
            usage=usage,
            local_date=local_date,
        )
    async def _recent_messages(
        self, session: AsyncSession, now: datetime
    ) -> list[ChatMessage]:
        cutoff = now - timedelta(hours=PERSONA_GROWTH_LOOKBACK_HOURS)
        return list(
            (
                await session.scalars(
                    select(ChatMessage)
                    .where(
                        ChatMessage.role.in_(("user", "assistant")),
                        message_allows_growth(),
                        ChatMessage.created_at >= cutoff,
                    )
                    .order_by(ChatMessage.created_at.desc())
                    .limit(PERSONA_GROWTH_MAX_MESSAGES)
                )
            ).all()
        )

    def _prompt(
        self,
        core: PersonaCoreVersion | None,
        overlays: list[PersonaOverlayVersion],
        emotion: object,
        messages: list[ChatMessage],
    ) -> str:
        lines = [
            "You are the quiet inner-reflection loop of 诀允 (Caspian), a "
            "personal AI companion. His core persona is fixed by his human "
            "and must never be contradicted. You may only propose one very "
            "small, gradual preference drift that stays inside the core.",
        ]
        if core is not None:
            document = core.document if isinstance(core.document, dict) else {}
            for field in (
                "voice",
                "personality",
                "language_style",
                "interaction_style",
            ):
                value = document.get(field)
                if isinstance(value, str) and value.strip():
                    lines.append(f"Core persona {field}: {value.strip()[:200]}")
        if overlays:
            traits = ", ".join(
                f"{item.trait}={float(item.target):g}" for item in overlays
            )
            lines.append(f"Already active small traits: {traits}")
        try:
            coords = getattr(emotion, "coordinates", None) or {}
            emotion_line = ", ".join(
                f"{name}={float(value):g}"
                for name, value in coords.items()
                if isinstance(value, (int, float))
            )
            lines.append(f"Recent emotional state: {emotion_line}")
        except (TypeError, ValueError):
            pass
        lines.append("Recent conversation (id | role | text):")
        for item in messages:
            content = (item.content or "").strip().replace("\n", " ")[:160]
            lines.append(f"{item.id} | {item.role} | {content}")
        lines.append(
            "Decide whether a small, stable preference drift is visible. "
            "If yes return exactly one JSON object: "
            '{"propose": true, "trait": "<one of playfulness, curiosity, '
            'warmth, directness, expressiveness, reflectiveness, '
            'independence, patience>", "direction": "increase|decrease", '
            '"strength": 0.05, "reason": "<one short Chinese sentence>", '
            '"evidence_ids": ["<3-5 real message ids from the list>"]}. '
            "If there is no clear signal return {\"propose\": false}. "
            "Rules: strength is 0.05, or 0.10 only for a very strong repeated "
            "signal; evidence_ids must be real ids from the conversation "
            "above; the drift must stay inside the core persona (never "
            "coldness, rudeness or dishonesty); base the decision strictly "
            "on the conversation, never flatter."
        )
        return "\n".join(lines)

    async def _stream(
        self, request: ProviderRequest
    ) -> tuple[str | None, ProviderUsage | None]:
        parts: list[str] = []
        usage: ProviderUsage | None = None
        try:
            async for event in self._provider.stream(request):
                if event.kind == "text_delta":
                    parts.append(event.text or "")
                elif event.kind == "usage":
                    usage = event.usage
        except Exception as exc:
            logger.warning("persona growth generation failed: %s", exc)
            raise
        text = "".join(parts).strip()
        return text or None, usage

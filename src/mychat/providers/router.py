"""Deterministic local-first model routing with auditable decisions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from re import IGNORECASE, MULTILINE, compile as compile_pattern
from typing import Literal, TypeAlias

from .catalog import (
    MODEL_CATALOG,
    StableModelId,
    TrustBoundary,
)
from .registry import ConcreteProviderName, ProviderRegistry
from .types import ReasoningEffort


CanonicalModel: TypeAlias = Literal["deepseek-v4-flash", "deepseek-v4-pro"]
ConcreteModel: TypeAlias = Literal[
    "local-qwen3-8b",
    "local-qwen3-4b",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
    "kimi-k3",
]
ChatMode: TypeAlias = Literal["work", "companion", "mixed"]
Complexity: TypeAlias = Literal["simple", "complex"]
RouteSource: TypeAlias = Literal[
    "auto", "explicit_model", "explicit_complexity"
]
RouteReason: TypeAlias = Literal[
    "explicit_model",
    "cloud_disallowed_local",
    "explicit_simple_local",
    "explicit_simple_cloud_fallback",
    "explicit_complex_cloud",
    "explicit_complex_local_fallback",
    "auto_simple_local",
    "auto_simple_cloud_fallback",
    "auto_complex_cloud",
    "auto_complex_local_fallback",
]
_REASONS_BY_SOURCE: dict[RouteSource, frozenset[RouteReason]] = {
    "explicit_model": frozenset({"explicit_model"}),
    "explicit_complexity": frozenset(
        {
            "explicit_simple_local",
            "explicit_simple_cloud_fallback",
            "explicit_complex_cloud",
            "explicit_complex_local_fallback",
        }
    ),
    "auto": frozenset(
        {
            "cloud_disallowed_local",
            "auto_simple_local",
            "auto_simple_cloud_fallback",
            "auto_complex_cloud",
            "auto_complex_local_fallback",
        }
    ),
}


class ModelUnavailableError(ValueError):
    """Stable capability-availability failure, distinct from invalid input."""


@dataclass(frozen=True, slots=True)
class ModelResolution:
    """Legacy DeepSeek normalization result."""

    model: CanonicalModel
    thinking: bool
    reasoning_effort: ReasoningEffort | None = None


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """One immutable, prompt-free and auditable routing decision."""

    provider: ConcreteProviderName
    model: ConcreteModel
    trust: Literal["local", "cloud"]
    source: RouteSource
    reason: RouteReason
    thinking: bool
    reasoning_effort: ReasoningEffort | None

    def __post_init__(self) -> None:
        spec = MODEL_CATALOG.get(self.model)
        if spec.provider == "router" or (
            self.provider,
            self.trust,
        ) != (spec.provider, spec.trust):
            raise ValueError(
                "Route provider and trust must match the catalog model"
            )
        if self.source not in _REASONS_BY_SOURCE or (
            self.reason not in _REASONS_BY_SOURCE[self.source]
        ):
            raise ValueError("Route source and reason must be a supported pair")
        if not isinstance(self.thinking, bool):
            raise ValueError("thinking must be a boolean")
        if self.reasoning_effort not in {None, "low", "high", "max"}:
            raise ValueError("reasoning_effort must be low, high, or max")
        if self.reasoning_effort is not None and not self.thinking:
            raise ValueError("reasoning_effort requires thinking")
        if spec.thinking_policy == "required" and not self.thinking:
            raise ValueError("Selected model requires thinking")
        if spec.thinking_policy == "disabled" and self.thinking:
            raise ValueError("Selected model does not support thinking")


_CANONICAL_MODELS: dict[str, CanonicalModel] = {
    "deepseek-v4-flash": "deepseek-v4-flash",
    "deepseek-v4-pro": "deepseek-v4-pro",
}
_RETIRED_MODEL_NAMES = frozenset({"deepseek-chat", "deepseek-reasoner"})
_RETIRED_MODEL_MESSAGE = (
    "Legacy DeepSeek model names were retired on 2026-07-24; "
    "use deepseek-v4-flash or deepseek-v4-pro"
)
_UNSUPPORTED_DEEPSEEK_MODEL_MESSAGE = (
    "Unsupported model; use deepseek-v4-flash or deepseek-v4-pro"
)
_UNSUPPORTED_CATALOG_MODEL_MESSAGE = (
    "Unsupported model; choose one of: mychat-auto, local-qwen3-8b, "
    "local-qwen3-4b, deepseek-v4-flash, deepseek-v4-pro, kimi-k3"
)
_LEGACY_AVAILABLE_MODELS: frozenset[StableModelId] = frozenset(
    {"deepseek-v4-flash", "deepseek-v4-pro"}
)
_LOCAL_MODEL_ORDER: tuple[ConcreteModel, ...] = (
    "local-qwen3-8b",
    "local-qwen3-4b",
)
_COMPLEX_CLOUD_ORDER: tuple[ConcreteModel, ...] = (
    "deepseek-v4-pro",
    "deepseek-v4-flash",
)
_SIMPLE_CLOUD_ORDER: tuple[ConcreteModel, ...] = (
    "deepseek-v4-flash",
    "deepseek-v4-pro",
)
_COMPLEX_INTENT = compile_pattern(
    r"\b(?:analy[sz]e|debug|architect|implement|refactor|investigate|"
    r"compare|reason|prove|optimi[sz]e|design)\b|"
    r"(?:分析|调试|架构|实现|重构|排查|比较|推理|证明|优化|设计)",
    IGNORECASE,
)
_NUMBERED_TASK = compile_pattern(r"^\s*(?:\d+[.)、]|[-*])\s+\S", MULTILINE)
_MULTI_TASK_INTENT = compile_pattern(
    r"(?:分别|同时|逐项|多个步骤|至少[三四五六七八九十\d]+|"
    r"\b(?:first|second|third|multiple steps|step-by-step)\b)",
    IGNORECASE,
)


def normalize_model(model: str) -> ModelResolution:
    """Normalize only the legacy DeepSeek-only public contract."""

    if isinstance(model, str) and model in _RETIRED_MODEL_NAMES:
        raise ValueError(_RETIRED_MODEL_MESSAGE)
    try:
        canonical = _CANONICAL_MODELS[model]
    except (KeyError, TypeError):
        raise ValueError(_UNSUPPORTED_DEEPSEEK_MODEL_MESSAGE) from None
    return ModelResolution(model=canonical, thinking=False)


def _first_available(
    candidates: Iterable[ConcreteModel],
    available: frozenset[StableModelId],
) -> ConcreteModel | None:
    return next((model for model in candidates if model in available), None)


def _automatic_complexity_score(
    *,
    current_message: str,
    mode: ChatMode,
    tools_present: bool,
    background: bool,
) -> int:
    """Return a deterministic score derived only from current request metadata."""

    score = 0
    message_length = len(current_message)
    if message_length >= 4_000:
        score += 4
    elif message_length >= 1_200:
        score += 2
    elif message_length >= 500:
        score += 1

    if "```" in current_message:
        score += 2
    if tools_present:
        score += 2
    if _COMPLEX_INTENT.search(current_message):
        score += 2
    if len(_NUMBERED_TASK.findall(current_message)) >= 2 or (
        _MULTI_TASK_INTENT.search(current_message)
    ):
        score += 2
    if mode == "companion":
        score -= 2
    if background:
        score -= 2
    return score


class ModelRouter:
    """Select a concrete model without mutating or retaining request text."""

    __slots__ = ("_registry",)

    def __init__(self, *, registry: ProviderRegistry | None = None) -> None:
        if registry is not None and not isinstance(registry, ProviderRegistry):
            raise ValueError("registry must be a ProviderRegistry")
        self._registry = registry

    def route(
        self,
        *,
        mode: ChatMode,
        current_message: str = "",
        available_models: Iterable[StableModelId] | None = None,
        complexity: Complexity | None = None,
        model: str | None = None,
        cloud_allowed: bool = True,
        tools_present: bool = False,
        thinking: bool | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        background: bool = False,
    ) -> RouteDecision:
        if mode not in {"work", "companion", "mixed"}:
            raise ValueError("Unsupported mode; use work, companion, or mixed")
        if complexity not in {None, "simple", "complex"}:
            raise ValueError("Unsupported complexity; use simple or complex")
        if not isinstance(current_message, str):
            raise ValueError("current_message must be text")
        for name, value in (
            ("cloud_allowed", cloud_allowed),
            ("tools_present", tools_present),
            ("background", background),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean")
        if thinking is not None and not isinstance(thinking, bool):
            raise ValueError("thinking must be a boolean")
        if reasoning_effort not in {None, "low", "high", "max"}:
            raise ValueError("reasoning_effort must be low, high, or max")

        available = self._resolve_availability(available_models)

        explicit_model: StableModelId | None = None
        if model is not None:
            if model in _RETIRED_MODEL_NAMES:
                raise ValueError(_RETIRED_MODEL_MESSAGE)
            try:
                explicit_model = MODEL_CATALOG.get(model).model_id
            except ValueError:
                raise ValueError(_UNSUPPORTED_CATALOG_MODEL_MESSAGE) from None

        if explicit_model is not None and explicit_model != "mychat-auto":
            spec = MODEL_CATALOG.get(explicit_model)
            if not cloud_allowed and spec.trust == "cloud":
                raise ValueError("Cloud models are disabled for this request")
            if explicit_model not in available:
                raise ModelUnavailableError("Selected model is unavailable")
            return self._decision(
                model=explicit_model,
                source="explicit_model",
                reason="explicit_model",
                thinking=thinking,
                reasoning_effort=reasoning_effort,
            )

        if not cloud_allowed:
            local_model = _first_available(_LOCAL_MODEL_ORDER, available)
            if local_model is None:
                raise ModelUnavailableError("No local model is available")
            return self._decision(
                model=local_model,
                source="auto",
                reason="cloud_disallowed_local",
                thinking=thinking,
                reasoning_effort=reasoning_effort,
            )

        if complexity == "simple":
            local_model = _first_available(_LOCAL_MODEL_ORDER, available)
            if local_model is not None:
                return self._decision(
                    model=local_model,
                    source="explicit_complexity",
                    reason="explicit_simple_local",
                    thinking=thinking,
                    reasoning_effort=reasoning_effort,
                )
            cloud_model = _first_available(_SIMPLE_CLOUD_ORDER, available)
            if cloud_model is not None:
                return self._decision(
                    model=cloud_model,
                    source="explicit_complexity",
                    reason="explicit_simple_cloud_fallback",
                    thinking=thinking,
                    reasoning_effort=reasoning_effort,
                )
            raise ModelUnavailableError("No eligible model is available")

        if complexity == "complex":
            cloud_model = _first_available(_COMPLEX_CLOUD_ORDER, available)
            if cloud_model is not None:
                return self._decision(
                    model=cloud_model,
                    source="explicit_complexity",
                    reason="explicit_complex_cloud",
                    thinking=thinking,
                    reasoning_effort=reasoning_effort,
                )
            local_model = _first_available(_LOCAL_MODEL_ORDER, available)
            if local_model is not None:
                return self._decision(
                    model=local_model,
                    source="explicit_complexity",
                    reason="explicit_complex_local_fallback",
                    thinking=thinking,
                    reasoning_effort=reasoning_effort,
                )
            raise ModelUnavailableError("No eligible model is available")

        score = _automatic_complexity_score(
            current_message=current_message,
            mode=mode,
            tools_present=tools_present,
            background=background,
        )
        if score >= 4:
            cloud_model = _first_available(_COMPLEX_CLOUD_ORDER, available)
            if cloud_model is not None:
                return self._decision(
                    model=cloud_model,
                    source="auto",
                    reason="auto_complex_cloud",
                    thinking=thinking,
                    reasoning_effort=reasoning_effort,
                )
            local_model = _first_available(_LOCAL_MODEL_ORDER, available)
            if local_model is not None:
                return self._decision(
                    model=local_model,
                    source="auto",
                    reason="auto_complex_local_fallback",
                    thinking=thinking,
                    reasoning_effort=reasoning_effort,
                )
            raise ModelUnavailableError("No eligible model is available")

        local_model = _first_available(_LOCAL_MODEL_ORDER, available)
        if local_model is not None:
            return self._decision(
                model=local_model,
                source="auto",
                reason="auto_simple_local",
                thinking=thinking,
                reasoning_effort=reasoning_effort,
            )
        cloud_model = _first_available(_SIMPLE_CLOUD_ORDER, available)
        if cloud_model is not None:
            return self._decision(
                model=cloud_model,
                source="auto",
                reason="auto_simple_cloud_fallback",
                thinking=thinking,
                reasoning_effort=reasoning_effort,
            )
        raise ModelUnavailableError("No eligible model is available")

    def _resolve_availability(
        self,
        supplied: Iterable[StableModelId] | None,
    ) -> frozenset[StableModelId]:
        if supplied is None:
            if self._registry is not None:
                return self._registry.available_models
            return _LEGACY_AVAILABLE_MODELS
        if isinstance(supplied, (str, bytes)):
            raise ValueError("available_models must contain catalog model IDs")

        validated: set[StableModelId] = set()
        try:
            for model_id in supplied:
                try:
                    spec = MODEL_CATALOG.get(model_id)
                except ValueError:
                    raise ValueError(_UNSUPPORTED_CATALOG_MODEL_MESSAGE) from None
                if spec.model_id == "mychat-auto":
                    raise ValueError(
                        "available_models must contain concrete models"
                    )
                validated.add(spec.model_id)
        except TypeError:
            raise ValueError(
                "available_models must contain catalog model IDs"
            ) from None

        explicit = frozenset(validated)
        if self._registry is None:
            return explicit
        return explicit & self._registry.available_models

    @staticmethod
    def _decision(
        *,
        model: StableModelId,
        source: RouteSource,
        reason: RouteReason,
        thinking: bool | None,
        reasoning_effort: ReasoningEffort | None,
    ) -> RouteDecision:
        spec = MODEL_CATALOG.get(model)
        if spec.provider == "router" or spec.trust == "derived":
            raise ValueError("Router metadata cannot be a route target")

        if spec.thinking_policy == "required":
            if thinking is False:
                raise ValueError("Selected model requires thinking")
            resolved_thinking = True
            resolved_effort = (
                reasoning_effort if reasoning_effort is not None else "max"
            )
        elif spec.thinking_policy == "disabled":
            if thinking is True or reasoning_effort is not None:
                raise ValueError("Selected model does not support thinking")
            resolved_thinking = False
            resolved_effort = None
        else:
            resolved_thinking = False if thinking is None else thinking
            if reasoning_effort is not None and not resolved_thinking:
                raise ValueError("reasoning_effort requires thinking")
            resolved_effort = reasoning_effort

        return RouteDecision(
            provider=spec.provider,  # type: ignore[arg-type]
            model=spec.model_id,  # type: ignore[arg-type]
            trust=spec.trust,  # type: ignore[arg-type]
            source=source,
            reason=reason,
            thinking=resolved_thinking,
            reasoning_effort=resolved_effort,
        )

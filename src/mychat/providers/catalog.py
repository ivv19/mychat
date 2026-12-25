"""Closed, immutable public model catalog."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping, TypeAlias


StableModelId: TypeAlias = Literal[
    "mychat-auto",
    "local-qwen3-8b",
    "local-qwen3-4b",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
    "kimi-k3",
]
CatalogProviderName: TypeAlias = Literal[
    "router", "local_llama", "deepseek", "kimi"
]
TrustBoundary: TypeAlias = Literal["derived", "local", "cloud"]
ThinkingPolicy: TypeAlias = Literal["disabled", "optional", "required"]

_MODEL_ORDER: tuple[StableModelId, ...] = (
    "mychat-auto",
    "local-qwen3-8b",
    "local-qwen3-4b",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
    "kimi-k3",
)
_STABLE_MODEL_IDS = frozenset(_MODEL_ORDER)
_PROVIDERS = frozenset({"router", "local_llama", "deepseek", "kimi"})
_TRUST_BOUNDARIES = frozenset({"derived", "local", "cloud"})
_THINKING_POLICIES = frozenset({"disabled", "optional", "required"})
_EXPECTED_BOUNDARY: Mapping[
    StableModelId, tuple[CatalogProviderName, TrustBoundary]
] = MappingProxyType(
    {
        "mychat-auto": ("router", "derived"),
        "local-qwen3-8b": ("local_llama", "local"),
        "local-qwen3-4b": ("local_llama", "local"),
        "deepseek-v4-flash": ("deepseek", "cloud"),
        "deepseek-v4-pro": ("deepseek", "cloud"),
        "kimi-k3": ("kimi", "cloud"),
    }
)
_UNSUPPORTED_MODEL_MESSAGE = "Unsupported model; choose a model from the catalog"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Public capabilities for one stable model ID."""

    model_id: StableModelId
    provider: CatalogProviderName
    trust: TrustBoundary
    context_window_tokens: int | None
    supports_tools: bool
    thinking_policy: ThinkingPolicy
    availability_required: bool

    def __post_init__(self) -> None:
        if self.model_id not in _STABLE_MODEL_IDS:
            raise ValueError("model_id must be a stable catalog ID")
        if self.provider not in _PROVIDERS:
            raise ValueError("provider must be a closed catalog provider")
        if self.trust not in _TRUST_BOUNDARIES:
            raise ValueError("trust must be a supported trust boundary")
        if self.thinking_policy not in _THINKING_POLICIES:
            raise ValueError("thinking_policy must be disabled, optional, or required")
        if not isinstance(self.supports_tools, bool):
            raise ValueError("supports_tools must be a boolean")
        if not isinstance(self.availability_required, bool):
            raise ValueError("availability_required must be a boolean")

        expected_provider, expected_trust = _EXPECTED_BOUNDARY[self.model_id]
        if (self.provider, self.trust) != (expected_provider, expected_trust):
            if self.model_id == "mychat-auto":
                raise ValueError("mychat-auto must use the router derived boundary")
            raise ValueError("model provider and trust boundary do not match the catalog")

        if self.context_window_tokens is not None and (
            isinstance(self.context_window_tokens, bool)
            or not isinstance(self.context_window_tokens, int)
            or self.context_window_tokens <= 0
        ):
            raise ValueError("context_window_tokens must be a positive integer or null")
        if self.model_id == "mychat-auto":
            if self.context_window_tokens is not None:
                raise ValueError("router context_window_tokens must be derived")
            if self.availability_required:
                raise ValueError("router availability is derived")
        else:
            if self.context_window_tokens is None:
                raise ValueError("concrete models require context_window_tokens")
            if not self.availability_required:
                raise ValueError("concrete models require provider availability")

    def to_public_dict(self) -> dict[str, object]:
        """Return detached, endpoint- and credential-free metadata."""

        return {
            "id": self.model_id,
            "provider": self.provider,
            "trust": self.trust,
            "context_window_tokens": self.context_window_tokens,
            "supports_tools": self.supports_tools,
            "thinking_policy": self.thinking_policy,
            "availability_required": self.availability_required,
        }


@dataclass(frozen=True, slots=True, init=False)
class ModelCatalog:
    """Immutable lookup over the exact supported model set."""

    _specs: Mapping[StableModelId, ModelSpec]

    def __init__(self, specs: tuple[ModelSpec, ...]) -> None:
        by_id: dict[StableModelId, ModelSpec] = {}
        for spec in specs:
            if not isinstance(spec, ModelSpec):
                raise ValueError("catalog entries must be ModelSpec values")
            if spec.model_id in by_id:
                raise ValueError("catalog model IDs must be unique")
            by_id[spec.model_id] = spec
        if set(by_id) != _STABLE_MODEL_IDS:
            raise ValueError("catalog must contain the complete stable model set")
        ordered = {model_id: by_id[model_id] for model_id in _MODEL_ORDER}
        object.__setattr__(self, "_specs", MappingProxyType(ordered))

    @property
    def specs(self) -> Mapping[StableModelId, ModelSpec]:
        return self._specs

    @property
    def model_ids(self) -> tuple[StableModelId, ...]:
        return _MODEL_ORDER

    def get(self, model_id: object) -> ModelSpec:
        try:
            return self._specs[model_id]  # type: ignore[index]
        except (KeyError, TypeError):
            raise ValueError(_UNSUPPORTED_MODEL_MESSAGE) from None

    def list_public(self) -> list[dict[str, object]]:
        return [self._specs[model_id].to_public_dict() for model_id in _MODEL_ORDER]


MODEL_CATALOG = ModelCatalog(
    (
        ModelSpec(
            model_id="mychat-auto",
            provider="router",
            trust="derived",
            context_window_tokens=None,
            supports_tools=True,
            thinking_policy="optional",
            availability_required=False,
        ),
        ModelSpec(
            model_id="local-qwen3-8b",
            provider="local_llama",
            trust="local",
            context_window_tokens=8192,
            supports_tools=True,
            thinking_policy="optional",
            availability_required=True,
        ),
        ModelSpec(
            model_id="local-qwen3-4b",
            provider="local_llama",
            trust="local",
            context_window_tokens=8192,
            supports_tools=True,
            thinking_policy="optional",
            availability_required=True,
        ),
        ModelSpec(
            model_id="deepseek-v4-flash",
            provider="deepseek",
            trust="cloud",
            context_window_tokens=131_072,
            supports_tools=True,
            thinking_policy="optional",
            availability_required=True,
        ),
        ModelSpec(
            model_id="deepseek-v4-pro",
            provider="deepseek",
            trust="cloud",
            context_window_tokens=131_072,
            supports_tools=True,
            thinking_policy="optional",
            availability_required=True,
        ),
        ModelSpec(
            model_id="kimi-k3",
            provider="kimi",
            trust="cloud",
            context_window_tokens=1_048_576,
            supports_tools=True,
            thinking_policy="required",
            availability_required=True,
        ),
    )
)

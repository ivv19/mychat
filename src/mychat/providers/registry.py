"""Closed provider registry with explicit concrete-model bindings."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, TypeAlias

from .base import ProviderPort
from .catalog import MODEL_CATALOG, StableModelId


ConcreteProviderName: TypeAlias = Literal["local_llama", "deepseek", "kimi"]

_PROVIDER_ORDER: tuple[ConcreteProviderName, ...] = (
    "local_llama",
    "deepseek",
    "kimi",
)
_CONCRETE_PROVIDER_NAMES = frozenset(_PROVIDER_ORDER)
_UNSUPPORTED_PROVIDER_MESSAGE = (
    "Unsupported provider; use a concrete provider from the catalog"
)
_ROUTER_PROVIDER_MESSAGE = (
    "router is catalog-only metadata and cannot be registered or resolved"
)
_LOCAL_BINDING_MESSAGE = (
    "local_llama requires exactly one concrete local model binding"
)
_MODEL_OWNERSHIP_MESSAGE = "Selected provider does not own the requested model"
_DEFAULT_MODELS: dict[ConcreteProviderName, tuple[StableModelId, ...]] = {
    "local_llama": (),
    "deepseek": ("deepseek-v4-flash", "deepseek-v4-pro"),
    "kimi": ("kimi-k3",),
}


def _closed_provider_name(name: object) -> ConcreteProviderName:
    if not isinstance(name, str):
        raise ValueError(_UNSUPPORTED_PROVIDER_MESSAGE)
    if name == "router":
        raise ValueError(_ROUTER_PROVIDER_MESSAGE)
    if name not in _CONCRETE_PROVIDER_NAMES:
        raise ValueError(_UNSUPPORTED_PROVIDER_MESSAGE)
    return name  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class ProviderResolution:
    """One immutable provider capability lookup."""

    name: ConcreteProviderName
    available: bool
    provider: ProviderPort | None

    def __post_init__(self) -> None:
        name = _closed_provider_name(self.name)
        if not isinstance(self.available, bool):
            raise ValueError("available must be a boolean")
        if self.available != (self.provider is not None):
            raise ValueError("available must match provider presence")
        if self.provider is not None:
            if not isinstance(self.provider, ProviderPort):
                raise ValueError("provider must implement ProviderPort")
            if self.provider.name != name:
                raise ValueError("provider name must match the resolution")


@dataclass(frozen=True, slots=True)
class ModelProviderResolution:
    """One immutable concrete-model capability lookup."""

    model_id: StableModelId
    name: ConcreteProviderName
    available: bool
    provider: ProviderPort | None

    def __post_init__(self) -> None:
        spec = MODEL_CATALOG.get(self.model_id)
        if spec.provider == "router":
            raise ValueError("mychat-auto cannot resolve to a concrete provider")
        name = _closed_provider_name(self.name)
        if spec.provider != name:
            raise ValueError(_MODEL_OWNERSHIP_MESSAGE)
        if not isinstance(self.available, bool):
            raise ValueError("available must be a boolean")
        if self.available != (self.provider is not None):
            raise ValueError("available must match provider presence")
        if self.provider is not None:
            if not isinstance(self.provider, ProviderPort):
                raise ValueError("provider must implement ProviderPort")
            if self.provider.name != name:
                raise ValueError("provider name must match the resolution")


class ProviderRegistry:
    """Registers concrete providers and the exact models they currently serve."""

    __slots__ = ("_model_providers", "_providers")

    def __init__(self, providers: Iterable[ProviderPort] = ()) -> None:
        self._providers: dict[ConcreteProviderName, ProviderPort] = {}
        self._model_providers: dict[StableModelId, ProviderPort] = {}
        for provider in providers:
            self.register(provider)

    def register(
        self,
        provider: ProviderPort,
        *,
        models: Iterable[StableModelId] | None = None,
    ) -> None:
        if not isinstance(provider, ProviderPort):
            raise ValueError("provider must implement ProviderPort")
        name = _closed_provider_name(provider.name)
        if name in self._providers:
            raise ValueError("Provider is already registered")

        if models is None:
            selected_models = _DEFAULT_MODELS[name]
        else:
            if isinstance(models, (str, bytes)):
                raise ValueError("models must contain concrete catalog model IDs")
            selected_models = tuple(models)

        if name == "local_llama" and (
            len(selected_models) != 1
            or selected_models[0]
            not in {"local-qwen3-8b", "local-qwen3-4b"}
        ):
            raise ValueError(_LOCAL_BINDING_MESSAGE)
        if not selected_models:
            raise ValueError("Provider registration requires at least one model")

        closed_models: list[StableModelId] = []
        for model_id in selected_models:
            spec = MODEL_CATALOG.get(model_id)
            if spec.provider == "router":
                raise ValueError("mychat-auto cannot bind to a concrete provider")
            if spec.provider != name:
                raise ValueError(_MODEL_OWNERSHIP_MESSAGE)
            if model_id in closed_models:
                raise ValueError("Provider model bindings must be unique")
            if model_id in self._model_providers:
                raise ValueError("Model is already registered")
            closed_models.append(model_id)

        self._providers[name] = provider
        for model_id in closed_models:
            self._model_providers[model_id] = provider

    def get(self, name: object) -> ProviderResolution:
        closed_name = _closed_provider_name(name)
        provider = self._providers.get(closed_name)
        return ProviderResolution(
            name=closed_name,
            available=provider is not None,
            provider=provider,
        )

    def resolve(self, name: object) -> ProviderResolution:
        """Alias used by routing code to make capability lookup explicit."""

        return self.get(name)

    @property
    def available_models(self) -> frozenset[StableModelId]:
        """Return the exact immutable concrete-model capability set."""

        return frozenset(self._model_providers)

    def resolve_model(self, model_id: object) -> ModelProviderResolution:
        """Resolve one catalog model without deriving models from an endpoint."""

        spec = MODEL_CATALOG.get(model_id)
        if spec.provider == "router":
            raise ValueError("mychat-auto cannot resolve to a concrete provider")
        name = _closed_provider_name(spec.provider)
        provider = self._model_providers.get(spec.model_id)
        return ModelProviderResolution(
            model_id=spec.model_id,
            name=name,
            available=provider is not None,
            provider=provider,
        )

    def list_model_availability(self) -> dict[StableModelId, bool]:
        """Return detached model availability in stable catalog order."""

        return {
            model_id: model_id in self._model_providers
            for model_id in MODEL_CATALOG.model_ids
            if model_id != "mychat-auto"
        }

    def list_availability(self) -> dict[ConcreteProviderName, bool]:
        """Return detached availability metadata in stable catalog order."""

        return {
            name: name in self._providers
            for name in _PROVIDER_ORDER
        }

"""Replaceable model-provider boundary."""

from .base import ProviderPort
from .catalog import MODEL_CATALOG, ModelSpec
from .deepseek import DeepSeekProvider
from .kimi import KimiProvider
from .local_llama import LocalLlamaProvider
from .offline import OfflineProvider
from .registry import ProviderRegistry
from .router import (
    ModelResolution,
    ModelRouter,
    ModelUnavailableError,
    RouteDecision,
    normalize_model,
)
from .types import (
    ProviderError,
    ProviderErrorCategory,
    ProviderEvent,
    ProviderMessage,
    ProviderRequest,
    ProviderToolCallFragment,
    ProviderToolDefinition,
    ProviderUsage,
)

__all__ = [
    "DeepSeekProvider",
    "KimiProvider",
    "LocalLlamaProvider",
    "MODEL_CATALOG",
    "ModelResolution",
    "ModelRouter",
    "ModelSpec",
    "ModelUnavailableError",
    "OfflineProvider",
    "ProviderError",
    "ProviderErrorCategory",
    "ProviderEvent",
    "ProviderMessage",
    "ProviderPort",
    "ProviderRegistry",
    "ProviderRequest",
    "ProviderToolCallFragment",
    "ProviderToolDefinition",
    "ProviderUsage",
    "RouteDecision",
    "normalize_model",
]

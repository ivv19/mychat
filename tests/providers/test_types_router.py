from __future__ import annotations

import pytest

from mychat.providers.router import ModelRouter, normalize_model
from mychat.providers.types import (
    ProviderError,
    ProviderErrorCategory,
    ProviderMessage,
    ProviderRequest,
    ProviderToolDefinition,
    ProviderUsage,
)


def test_provider_request_is_immutable_and_rejects_invalid_thinking_options() -> None:
    request = ProviderRequest(
        request_id="req-1",
        model="deepseek-v4-flash",
        messages=(ProviderMessage(role="user", content="hello"),),
    )

    with pytest.raises(AttributeError):
        request.model = "deepseek-v4-pro"  # type: ignore[misc]

    with pytest.raises(ValueError, match="reasoning_effort requires thinking"):
        ProviderRequest(
            request_id="req-2",
            model="deepseek-v4-flash",
            messages=(ProviderMessage(role="user", content="hello"),),
            reasoning_effort="high",
        )

    with pytest.raises(ValueError, match="request_id"):
        ProviderRequest(
            request_id=7,  # type: ignore[arg-type]
            model="deepseek-v4-flash",
            messages=(ProviderMessage(role="user", content="hello"),),
        )
    with pytest.raises(ValueError, match="model"):
        ProviderRequest(
            request_id="req-3",
            model=None,  # type: ignore[arg-type]
            messages=(ProviderMessage(role="user", content="hello"),),
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", True),
        ("temperature", float("nan")),
        ("temperature", float("inf")),
        ("temperature", -0.01),
        ("temperature", 2.01),
        ("top_p", True),
        ("top_p", float("nan")),
        ("top_p", float("-inf")),
        ("top_p", -0.01),
        ("top_p", 1.01),
    ],
)
def test_provider_request_rejects_bool_nonfinite_and_out_of_range_sampling(
    field: str, value: object
) -> None:
    values = {field: value}
    with pytest.raises(ValueError, match=field):
        ProviderRequest(
            request_id="req-invalid-sampling",
            model="deepseek-v4-flash",
            messages=(ProviderMessage(role="user", content="hello"),),
            **values,  # type: ignore[arg-type]
        )


def test_provider_messages_and_tools_fail_closed_on_invalid_shapes() -> None:
    with pytest.raises(ValueError, match="role"):
        ProviderMessage(role="developer", content="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tool_call_id"):
        ProviderMessage(role="tool", content="x")
    with pytest.raises(ValueError, match="Tool name"):
        ProviderToolDefinition(name=" ", description="bad", parameters={})
    with pytest.raises(ValueError, match="messages must be a tuple"):
        ProviderRequest(
            request_id="mutable",
            model="deepseek-v4-flash",
            messages=[ProviderMessage(role="user", content="hello")],  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="tools must be a tuple"):
        ProviderRequest(
            request_id="mutable",
            model="deepseek-v4-flash",
            messages=(ProviderMessage(role="user", content="hello"),),
            tools=[],  # type: ignore[arg-type]
        )


def test_tool_schema_is_a_defensive_deeply_immutable_json_copy() -> None:
    original = {
        "type": "object",
        "properties": {"id": {"type": "string"}},
        "required": ["id"],
    }
    tool = ProviderToolDefinition(
        name="read_note", description="Read", parameters=original
    )

    original["properties"]["id"]["type"] = "integer"  # type: ignore[index]
    original["required"].append("attacker")  # type: ignore[union-attr]

    properties = tool.parameters["properties"]
    assert properties["id"]["type"] == "string"  # type: ignore[index]
    assert tool.parameters["required"] == ("id",)
    with pytest.raises(TypeError):
        properties["id"] = {"type": "number"}  # type: ignore[index]


def test_provider_usage_enforces_nonnegative_exact_token_accounting() -> None:
    usage = ProviderUsage(
        cache_hit_input_tokens=2,
        cache_miss_input_tokens=3,
        completion_tokens=5,
        reasoning_tokens=1,
        total_tokens=10,
    )

    assert usage.input_tokens == 5

    with pytest.raises(ValueError, match="total_tokens"):
        ProviderUsage(
            cache_hit_input_tokens=2,
            cache_miss_input_tokens=3,
            completion_tokens=5,
            reasoning_tokens=1,
            total_tokens=11,
        )

    with pytest.raises(ValueError, match="non-negative integer"):
        ProviderUsage(
            cache_hit_input_tokens=True,  # type: ignore[arg-type]
            cache_miss_input_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            total_tokens=1,
        )


@pytest.mark.parametrize(
    ("name", "canonical", "thinking"),
    [
        ("deepseek-v4-flash", "deepseek-v4-flash", False),
        ("deepseek-v4-pro", "deepseek-v4-pro", False),
    ],
)
def test_canonical_model_names_resolve_without_rewriting(
    name: str, canonical: str, thinking: bool
) -> None:
    resolution = normalize_model(name)

    assert resolution.model == canonical
    assert resolution.thinking is thinking


@pytest.mark.parametrize("name", ["deepseek-chat", "deepseek-reasoner"])
def test_retired_model_names_fail_closed_with_static_migration_guidance(
    name: str,
) -> None:
    expected = (
        "Legacy DeepSeek model names were retired on 2026-07-24; "
        "use deepseek-v4-flash or deepseek-v4-pro"
    )

    with pytest.raises(ValueError) as normalized:
        normalize_model(name)
    with pytest.raises(ValueError) as routed:
        ModelRouter().route(mode="work", model=name)

    assert str(normalized.value) == expected
    assert str(routed.value) == expected
    assert name not in str(normalized.value)


def test_router_uses_flash_for_companion_background_and_simple_mixed() -> None:
    router = ModelRouter()

    assert router.route(mode="companion").model == "deepseek-v4-flash"
    assert router.route(mode="work", background=True).model == "deepseek-v4-flash"
    assert router.route(mode="mixed", complexity="simple").model == "deepseek-v4-flash"


def test_router_uses_pro_for_complex_work_or_mixed_and_explicit_controls_win() -> None:
    router = ModelRouter()

    assert router.route(mode="work", complexity="complex").model == "deepseek-v4-pro"
    assert router.route(mode="mixed", complexity="complex").model == "deepseek-v4-pro"

    explicit = router.route(
        mode="companion",
        complexity="simple",
        model="deepseek-v4-pro",
        thinking=True,
        reasoning_effort="max",
    )
    assert explicit.model == "deepseek-v4-pro"
    assert explicit.thinking is True
    assert explicit.reasoning_effort == "max"

    explicit_complexity = router.route(
        mode="work", complexity="complex", background=True
    )
    assert explicit_complexity.model == "deepseek-v4-pro"


def test_thinking_is_disabled_by_default_and_can_be_explicitly_enabled() -> None:
    router = ModelRouter()

    normal = router.route(mode="work", complexity="complex")
    assert normal.thinking is False
    assert normal.reasoning_effort is None

    enabled = router.route(
        mode="work",
        model="deepseek-v4-pro",
        thinking=True,
        reasoning_effort="high",
    )
    assert enabled.thinking is True
    assert enabled.reasoning_effort == "high"

    low = router.route(
        mode="work",
        model="deepseek-v4-flash",
        thinking=True,
        reasoning_effort="low",
    )
    assert low.thinking is True
    assert low.reasoning_effort == "low"

    with pytest.raises(ValueError, match="reasoning_effort requires thinking"):
        router.route(
            mode="work",
            model="deepseek-v4-pro",
            thinking=False,
            reasoning_effort="high",
        )


def test_router_rejects_unknown_models_modes_and_effort_values() -> None:
    router = ModelRouter()

    with pytest.raises(ValueError, match="Unsupported model") as unknown:
        router.route(mode="work", model="attacker-controlled")
    assert "attacker-controlled" not in str(unknown.value)
    assert "deepseek-v4-flash" in str(unknown.value)
    assert "deepseek-v4-pro" in str(unknown.value)
    with pytest.raises(ValueError, match="Unsupported mode"):
        router.route(mode="admin")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reasoning_effort"):
        router.route(
            mode="work",
            thinking=True,
            reasoning_effort="medium",  # type: ignore[arg-type]
        )


def test_provider_error_rejects_unstable_or_potentially_sensitive_codes() -> None:
    with pytest.raises(ValueError, match="code"):
        ProviderError(
            ProviderErrorCategory.UNKNOWN,
            code="raw upstream says sk-secret",
            retryable=False,
        )

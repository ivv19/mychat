"""Tool-call inputs must count toward token estimation."""

from __future__ import annotations

from mychat.chat.estimation import estimate_request_input_tokens
from mychat.providers.types import ProviderMessage, ProviderRequest, ProviderToolCall


def test_estimate_includes_tool_calls_and_results() -> None:
    plain = ProviderRequest(
        request_id="req-plain",
        model="deepseek-v4-flash",
        messages=(
            ProviderMessage(role="user", content="hello"),
            ProviderMessage(
                role="assistant",
                content=None,
                tool_calls=(
                    ProviderToolCall(
                        id="call_1",
                        name="post_note",
                        arguments='{"target":"standup"}',
                    ),
                ),
            ),
            ProviderMessage(role="tool", content="done", tool_call_id="call_1"),
        ),
    )
    without = ProviderRequest(
        request_id="req-without",
        model="deepseek-v4-flash",
        messages=(
            ProviderMessage(role="user", content="hello"),
            ProviderMessage(role="assistant", content="plain"),
            ProviderMessage(role="user", content="done"),
        ),
    )
    with_tools = estimate_request_input_tokens(plain)
    assert with_tools > estimate_request_input_tokens(without)
    # the assistant tool proposal alone must add measurable budget
    assert with_tools > 300
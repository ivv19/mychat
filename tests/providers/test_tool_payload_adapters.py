"""All provider adapters restore assistant tool_calls in OpenAI payload shape."""

from __future__ import annotations

from pydantic import SecretStr

from mychat.providers.deepseek import DeepSeekProvider
from mychat.providers.kimi import KimiProvider
from mychat.providers.local_llama import LocalLlamaProvider
from mychat.providers.types import ProviderMessage, ProviderRequest, ProviderToolCall


def round_trip_request() -> ProviderRequest:
    return ProviderRequest(
        request_id="req-tool",
        model="any-model",
        messages=(
            ProviderMessage(role="user", content="please post"),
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


def payloads() -> list[dict[str, object]]:
    deepseek = DeepSeekProvider(api_key=SecretStr("sk-test"), client=None)
    kimi = KimiProvider(api_key=SecretStr("sk-test"))
    local = LocalLlamaProvider(
        stable_model="local-qwen3-8b",
        upstream_model="private-upstream",
        endpoint="http://172.20.0.8:8080/v1",
        allowed_private_hosts=("172.20.0.8",),
    )
    request = round_trip_request()
    return [
        deepseek._request_payload(request, "deepseek-v4-flash"),
        kimi._request_payload(request),
        local._request_payload(request),
    ]


def test_every_adapter_round_trips_assistant_tool_calls() -> None:
    for payload in payloads():
        messages = payload["messages"]
        assert isinstance(messages, list)
        assert messages[0] == {"role": "user", "content": "please post"}
        assistant = messages[1]
        assert assistant["role"] == "assistant"
        assert assistant["tool_calls"] == [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "post_note",
                    "arguments": '{"target":"standup"}',
                },
            }
        ]
        tool = messages[2]
        assert tool["role"] == "tool"
        assert tool["tool_call_id"] == "call_1"
        assert tool["content"] == "done"


def test_assistant_content_key_is_omitted_when_null() -> None:
    for payload in payloads():
        assistant = payload["messages"][1]
        assert "content" not in assistant
        assert assistant["tool_calls"] is not None


def test_plain_messages_keep_existing_shape_without_tool_calls_key() -> None:
    request = ProviderRequest(
        request_id="req-plain",
        model="any-model",
        messages=(
            ProviderMessage(role="user", content="hi"),
            ProviderMessage(role="assistant", content="hello"),
        ),
    )
    deepseek = DeepSeekProvider(api_key=SecretStr("sk-test"), client=None)
    payload = deepseek._request_payload(request, "deepseek-v4-flash")
    assert payload["messages"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
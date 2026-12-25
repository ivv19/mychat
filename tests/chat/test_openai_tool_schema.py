"""OpenAI tool-call schema state machine and role invariants."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mychat.chat.schemas import OpenAIChatCompletionInput, OpenAIMessage


def message(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {"role": "user", "content": "hello"}
    base.update(overrides)
    return base


def tool_call(*, id: str = "call_1", name: str = "post_note", arguments: str = "{}") -> dict[str, object]:
    return {
        "id": id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def assistant(calls: list[dict[str, object]], content: str | None = None) -> dict[str, object]:
    payload: dict[str, object] = {"role": "assistant", "content": content}
    payload["tool_calls"] = calls
    return payload


def tool(call_id: str, content: str = "ok") -> dict[str, object]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def completion(messages: list[dict[str, object]]) -> OpenAIChatCompletionInput:
    return OpenAIChatCompletionInput.model_validate(
        {"model": "deepseek-v4-flash", "messages": messages}
    )


def test_valid_full_round_trip_with_two_calls_and_results() -> None:
    data = completion(
        [
            message(),
            assistant(
                [
                    tool_call(id="a", name="one", arguments='{"x":1}'),
                    tool_call(id="b", name="two", arguments='{"y":2}'),
                ]
            ),
            tool("a", "first result"),
            tool("b", "second result"),
        ]
    )
    assert data.messages[1].content is None
    assert [item.id for item in data.messages[1].tool_calls] == ["a", "b"]
    assert data.messages[3].tool_call_id == "b"


def test_final_tool_message_resolving_outstanding_set_is_allowed() -> None:
    completion(
        [
            message(),
            assistant([tool_call(id="a")]),
            tool("a"),
        ]
    )


def test_final_user_after_results_is_allowed() -> None:
    completion(
        [
            message(),
            assistant([tool_call(id="a")]),
            tool("a"),
            message(content="thanks"),
        ]
    )


def test_chained_assistant_tool_rounds_are_allowed() -> None:
    completion(
        [
            message(),
            assistant([tool_call(id="a")]),
            tool("a"),
            assistant([tool_call(id="b")]),
            tool("b"),
            message(content="done"),
        ]
    )


def test_unresolved_outstanding_calls_rejected() -> None:
    with pytest.raises(ValidationError, match="outstanding"):
        completion([message(), assistant([tool_call(id="a")])])
    with pytest.raises(ValidationError, match="outstanding"):
        completion(
            [
                message(),
                assistant([tool_call(id="a"), tool_call(id="b")]),
                tool("a"),
            ]
        )


def test_unknown_call_id_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown or already-resolved"):
        completion(
            [
                message(),
                assistant([tool_call(id="a")]),
                tool("b"),
            ]
        )


def test_duplicate_result_for_same_call_id_rejected() -> None:
    with pytest.raises(ValidationError, match="already"):
        completion(
            [
                message(),
                assistant([tool_call(id="a")]),
                tool("a"),
                tool("a"),
            ]
        )


def test_user_or_assistant_while_outstanding_rejected() -> None:
    with pytest.raises(ValidationError, match="outstanding"):
        completion(
            [
                message(),
                assistant([tool_call(id="a")]),
                message(content="interrupt"),
                tool("a"),
            ]
        )
    with pytest.raises(ValidationError, match="outstanding"):
        completion(
            [
                message(),
                assistant([tool_call(id="a")]),
                assistant([tool_call(id="b")]),
                tool("a"),
                tool("b"),
            ]
        )


def test_tool_message_without_prior_call_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown or already-resolved"):
        completion([message(), tool("orphan")])


def test_duplicate_call_ids_within_one_assistant_message_rejected() -> None:
    with pytest.raises(ValidationError, match="unique"):
        completion(
            [
                message(),
                assistant([tool_call(id="a"), tool_call(id="a")]),
                tool("a"),
                tool("a"),
            ]
        )


def test_role_metadata_invariants() -> None:
    with pytest.raises(ValidationError):
        completion([message(role="user", content="x", tool_calls=[tool_call()])])
    with pytest.raises(ValidationError):
        completion([message(role="system", content="x", tool_call_id="t1")])
    with pytest.raises(ValidationError):
        completion(
            [{"role": "tool", "content": "x"}]
        )
    with pytest.raises(ValidationError):
        completion(
            [
                {"role": "tool", "tool_call_id": "a", "content": "x", "tool_calls": [tool_call()]},
            ]
        )
    with pytest.raises(ValidationError):
        completion([{"role": "assistant", "content": None}])
    with pytest.raises(ValidationError):
        completion(
            [{"role": "assistant", "content": "x", "tool_call_id": "t1"}]
        )
    with pytest.raises(ValidationError):
        completion([message(role="assistant", content="x", name="  ")])


def test_arguments_must_be_bounded_json_object_and_errors_do_not_echo() -> None:
    secret = "SUPER_SECRET_RAW"
    # schema-level error is fixed text; the API layer additionally strips
    # pydantic input echoes (asserted in the wire tests)
    with pytest.raises(ValidationError, match="bounded JSON object"):
        completion(
            [
                message(),
                assistant([tool_call(id="a", arguments=f"not json {secret}")]),
            ]
        )
    with pytest.raises(ValidationError, match="bounded JSON object"):
        completion(
            [
                message(),
                assistant([tool_call(id="a", arguments='["array"]')]),
            ]
        )
    with pytest.raises(ValidationError, match="bounded JSON object"):
        completion(
            [
                message(),
                assistant([tool_call(id="a", arguments='"str"')]),
            ]
        )
    oversized = '{"pad":"' + "x" * (280 * 1024) + '"}'
    with pytest.raises(ValidationError, match="exceed"):
        completion(
            [
                message(),
                assistant([tool_call(id="a", arguments=oversized)]),
            ]
        )
    too_deep = '{"a":' * 20 + "1" + "}" * 20
    with pytest.raises(ValidationError, match="depth"):
        completion(
            [
                message(),
                assistant([tool_call(id="a", arguments=too_deep)]),
            ]
        )


def test_extra_fields_rejected_inside_messages_and_calls() -> None:
    with pytest.raises(ValidationError):
        completion([message(role="assistant", content="x", tool_calls=[tool_call()], risk="high")])
    with pytest.raises(ValidationError):
        completion(
            [
                message(),
                assistant([{**tool_call(), "approved": True}]),
            ]
        )
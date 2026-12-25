"""Passive memory-proposal extraction unit tests."""

from __future__ import annotations

import pytest

from mychat.chat.memory_proposals import (
    MAX_PROPOSAL_CONTENT_CHARS,
    extract_durable_facts,
    extract_memory_proposals,
    looks_interrogative,
)


def test_extracts_valid_single_proposal_and_cleans_reply() -> None:
    text = (
        "Sure, I will remember that.\n"
        '[memory_proposals]\n'
        '{"kind": "fact", "content": "User likes dark mode", '
        '"confidence": 0.9}\n'
        "[/memory_proposals]"
    )
    cleaned, proposals = extract_memory_proposals(text)
    assert cleaned == "Sure, I will remember that."
    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal.kind == "fact"
    assert proposal.content == "User likes dark mode"
    assert proposal.confidence == 0.9
    assert proposal.privacy == "cloud"


def test_accepts_list_form_and_ignores_unsupported_entries() -> None:
    text = (
        'reply\n[memory_proposals]\n'
        '[{"kind": "preference", "content": "  prefers tea  ", "confidence": 0.8},'
        ' {"kind": "mystery", "content": "bad kind", "confidence": 0.5},'
        ' {"kind": "fact", "content": "valid", "confidence": "high"}]\n'
        "[/memory_proposals]"
    )
    cleaned, proposals = extract_memory_proposals(text)
    assert cleaned == "reply"
    assert len(proposals) == 1
    assert proposals[0].kind == "preference"
    assert proposals[0].content == "prefers tea"


def test_no_marker_returns_text_unchanged() -> None:
    text = "plain reply without structured block"
    cleaned, proposals = extract_memory_proposals(text)
    assert cleaned == text
    assert proposals == ()


def test_bare_json_object_is_stripped_and_parsed() -> None:
    text = (
        "好的，我记得了。\n"
        '{"kind":"fact","content":"我们之前的互动是模拟测试",'
        '"confidence":0.9,"tier":"long"}'
    )
    cleaned, proposals = extract_memory_proposals(text)
    assert cleaned == "好的，我记得了。"
    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal.kind == "fact"
    assert proposal.content == "我们之前的互动是模拟测试"
    assert proposal.confidence == 0.9
    assert proposal.tier == "long"


def test_bare_json_array_is_stripped_and_parsed() -> None:
    text = (
        "reply\n"
        '[{"kind": "preference", "content": "likes tea", "confidence": 0.8},'
        ' {"kind": "fact", "content": "valid", "confidence": "high"}]'
    )
    cleaned, proposals = extract_memory_proposals(text)
    assert cleaned == "reply"
    assert len(proposals) == 1
    assert proposals[0].kind == "preference"


def test_bare_json_mid_reply_removes_only_the_literal() -> None:
    text = (
        "first line\n"
        '{"kind": "episode", "content": "walk", "confidence": 0.6}\n'
        "second line"
    )
    cleaned, proposals = extract_memory_proposals(text)
    assert "first line" in cleaned
    assert "second line" in cleaned
    assert len(proposals) == 1


def test_non_proposal_json_literals_are_kept() -> None:
    text = 'the payload was {"kind": "json", "content": 42, "confidence": true}'
    cleaned, proposals = extract_memory_proposals(text)
    assert "the payload was" in cleaned
    assert proposals == ()


def test_bare_json_after_tagged_block_is_also_cleaned() -> None:
    text = (
        'reply\n[memory_proposals]\n'
        '{"kind": "fact", "content": "one", "confidence": 0.9}\n'
        "[/memory_proposals]\n"
        '{"kind": "preference", "content": "two", "confidence": 0.8}'
    )
    cleaned, proposals = extract_memory_proposals(text, limit=3)
    assert "one" not in cleaned
    assert "two" not in cleaned
    assert [item.content for item in proposals] == ["one", "two"]


def test_malformed_json_drops_block_without_leaking_raw_output() -> None:
    text = "reply\n[memory_proposals]\nnot json at all\n[/memory_proposals]"
    cleaned, proposals = extract_memory_proposals(text)
    assert cleaned == "reply"
    assert proposals == ()


def test_marker_in_middle_removes_only_the_block() -> None:
    text = (
        "first paragraph\n"
        '[memory_proposals]\n'
        '{"kind": "episode", "content": "walk", "confidence": 0.6}\n'
        "[/memory_proposals]\n"
        "second paragraph"
    )
    cleaned, proposals = extract_memory_proposals(text)
    assert "memory_proposals" not in cleaned
    assert "first paragraph" in cleaned
    assert "second paragraph" in cleaned
    assert len(proposals) == 1


def test_only_first_block_is_parsed() -> None:
    text = (
        '[memory_proposals]\n'
        '{"kind": "fact", "content": "one", "confidence": 0.9}\n'
        "[/memory_proposals]\n"
        '[memory_proposals]\n'
        '{"kind": "fact", "content": "two", "confidence": 0.9}\n'
        "[/memory_proposals]"
    )
    cleaned, proposals = extract_memory_proposals(text)
    assert len(proposals) == 1
    assert proposals[0].content == "one"
    assert "two" in cleaned


def test_limit_bounds_proposal_count() -> None:
    items = ", ".join(
        f'{{"kind": "fact", "content": "item {index}", "confidence": 0.9}}'
        for index in range(5)
    )
    text = f"[memory_proposals]\n[{items}]\n[/memory_proposals]"
    cleaned, proposals = extract_memory_proposals(text, limit=2)
    assert cleaned == ""
    assert [item.content for item in proposals] == ["item 0", "item 1"]


def test_tier_comes_from_model_when_provided() -> None:
    text = (
        '[memory_proposals]\n'
        '{"kind": "fact", "content": "Meeting at 3pm", '
        '"confidence": 0.9, "tier": "short"}\n'
        "[/memory_proposals]"
    )
    _, proposals = extract_memory_proposals(text)
    assert len(proposals) == 1
    assert proposals[0].tier == "short"


def test_malformed_tag_with_bare_object_is_cleaned() -> None:
    text = (
        "了解了，诀允喜欢喝咖啡，这是一个长久以来的习惯。"
        '[memory_proposals]{"kind":"fact",'
        '"content":"诀允喜欢喝咖啡",'
        '"confidence":0.9,"tier":"long"}'
        " 你今天想来点吗？"
    )
    cleaned, proposals = extract_memory_proposals(text)
    assert "memory_proposals" not in cleaned
    assert "{" not in cleaned
    assert "了解了" in cleaned
    assert "你今天想来点吗" in cleaned
    assert len(proposals) == 1
    assert proposals[0].content == "诀允喜欢喝咖啡"


def test_malformed_open_tag_without_quotes_is_cleaned() -> None:
    text = (
        "reply "
        '[memory_proposals]["kind":"fact","content":"walk",'
        '"confidence":0.6,"tier":"short"]'
        " tail"
    )
    cleaned, proposals = extract_memory_proposals(text)
    assert "memory_proposals" not in cleaned
    assert "kind" not in cleaned
    assert cleaned == "reply  tail"
    assert len(proposals) == 0


def test_classify_tier_fallback() -> None:
    from mychat.chat.memory_proposals import classify_tier

    assert classify_tier("boundary", "never mention work") == "long"
    assert classify_tier("relationship", "my sister") == "long"
    assert classify_tier("preference", "likes dark mode") == "long"
    assert classify_tier("fact", "我叫小明，住在上海") == "long"
    assert classify_tier("fact", "user has a laptop") == "medium"
    assert classify_tier("project", "building mychat") == "medium"
    assert classify_tier("fact", "会议安排在明天下午") == "short"
    assert classify_tier("episode", "went for a walk") == "short"


def test_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        extract_memory_proposals(42)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        extract_memory_proposals("text", limit=0)
    with pytest.raises(ValueError):
        extract_memory_proposals("text", limit=True)  # type: ignore[arg-type]


def test_rejects_oversized_content() -> None:
    text = (
        '[memory_proposals]\n'
        f'{{"kind": "fact", "content": "{"x" * (MAX_PROPOSAL_CONTENT_CHARS + 1)}",'
        ' "confidence": 0.9}\n'
        "[/memory_proposals]"
    )
    _, proposals = extract_memory_proposals(text)
    assert proposals == ()


def test_rejects_out_of_range_confidence() -> None:
    text = (
        '[memory_proposals]\n'
        '[{"kind": "fact", "content": "a", "confidence": 1.5},'
        ' {"kind": "fact", "content": "b", "confidence": -0.1},'
        ' {"kind": "fact", "content": "c", "confidence": true}]\n'
        "[/memory_proposals]"
    )
    _, proposals = extract_memory_proposals(text)
    assert proposals == ()


def test_extract_durable_facts_basics() -> None:
    text = "\u6211\u53eb\u4f9d\u6668\uff0c\u6211\u5c5e\u9f99\uff0c\u5e73\u65f6\u559c\u6b22\u53bb\u56fe\u4e66\u9986\u5b66\u4e60\u3002"
    proposals = extract_durable_facts(text)
    contents = [item.content for item in proposals]
    assert "\u7528\u6237\u7684\u540d\u5b57\u662f\u4f9d\u6668" in contents
    assert "\u7528\u6237\u5c5e\u9f99\uff08\u751f\u8096\uff09" in contents
    assert "\u7528\u6237\u559c\u6b22\u53bb\u56fe\u4e66\u9986\u5b66\u4e60" in contents
    for item in proposals:
        assert item.privacy == "cloud"
        assert item.confidence == 0.95
        assert item.tier == "long"


def test_extract_durable_facts_variants() -> None:
    cases = {
        "\u6211\u7684\u540d\u5b57\u662f\u963f\u54f2": "\u7528\u6237\u7684\u540d\u5b57\u662f\u963f\u54f2",
        "My name is Alice": "\u7528\u6237\u7684\u540d\u5b57\u662fAlice",
        "\u6211\u73b0\u5728\u4f4f\u5728\u626c\u5dde": "\u7528\u6237\u4f4f\u5728\u626c\u5dde",
        "\u6211\u6765\u81ea\u82cf\u5dde": "\u7528\u6237\u6765\u81ea\u82cf\u5dde",
        "\u6211\u7684\u751f\u65e5\u662f\u516b\u6708\u5341\u4e94": "\u7528\u6237\u7684\u751f\u65e5\u662f\u516b\u6708\u5341\u4e94",
        "\u6211\u517b\u4e86\u4e00\u53ea\u53eb\u56e2\u56e2\u7684\u732b": "\u7528\u6237\u517b\u4e86\u4e00\u53ea\u53eb\u56e2\u56e2\u7684\u732b",
        "\u6211\u662f\u505a\u4ea7\u54c1\u8bbe\u8ba1\u7684": "\u7528\u6237\u7684\u804c\u4e1a\u662f\u4ea7\u54c1\u8bbe\u8ba1",
        "\u6211\u5728\u94f6\u884c\u5de5\u4f5c": "\u7528\u6237\u5728\u94f6\u884c\u5de5\u4f5c",
        "\u6211\u6700\u559c\u6b22\u84dd\u8272": "\u7528\u6237\u559c\u6b22\u84dd\u8272",
    }
    for text, expected in cases.items():
        proposals = extract_durable_facts(text)
        assert [item.content for item in proposals] == [expected], text


def test_extract_durable_facts_ignores_transient_or_other_person() -> None:
    for text in (
        "\u6211\u559c\u6b22\u4f60\u4eca\u5929\u7a7f\u7684\u8863\u670d",
        "\u6211\u559c\u6b22\u4f60",
        "\u4ed6\u5e73\u65f6\u559c\u6b22\u6253\u6e38\u620f",
        "\u4ed6\u53eb\u6211\u540d\u5b57",
        "\u6211\u4f4f\u5f97\u5f88\u8212\u670d",
        "\u660e\u5929\u8981\u53bb\u5f00\u4f1a",
        "\u4f60\u8fd8\u8bb0\u5f97\u6211\u53eb\u4ec0\u4e48\u540d\u5b57\u5417",
        "\u6211\u53eb\u4ec0\u4e48\u540d\u5b57",
        "\u6211\u6700\u559c\u6b22\u54ea\u4e2a\u989c\u8272",
    ):
        assert extract_durable_facts(text) == (), text


def test_extract_durable_facts_dedupes_and_limits() -> None:
    text = "\u6211\u53eb\u4f9d\u6668\uff0c\u6211\u7684\u540d\u5b57\u53eb\u4f9d\u6668"
    proposals = extract_durable_facts(text, limit=5)
    assert len(proposals) == 1
    limited = extract_durable_facts(
        "\u6211\u53ebA\uff0c\u6211\u53ebB\uff0c\u6211\u53ebC\uff0c\u6211\u53ebD",
        limit=2,
    )
    assert len(limited) == 2


def test_looks_interrogative_filters_question_shaped_proposals() -> None:
    assert looks_interrogative("\u7528\u6237\u7684\u540d\u5b57\u662f\u4ec0\u4e48\u540d\u5b57")
    assert looks_interrogative("\u7528\u6237\u559c\u6b22\u53bb\u54ea\u91cc\u5b66\u4e60\u5417")
    assert looks_interrogative("\u4f60\u662f\u4e0d\u662f\u60f3\u8981\u53bb\u8d85\u5e02")
    assert not looks_interrogative("\u7528\u6237\u7684\u540d\u5b57\u662f\u4f9d\u6668")
    assert not looks_interrogative("\u7528\u6237\u559c\u6b22\u53bb\u56fe\u4e66\u9986\u5b66\u4e60")

from __future__ import annotations

import pytest

from mychat.chat.affect import (
    AffectVerdict,
    analyze_affect,
)
from mychat.emotion.service import COORDINATE_BOUNDS, MAX_EVENT_DELTA


def check(
    message: str, kind: str | None, *, mode: str = "companion"
) -> AffectVerdict:
    verdict = analyze_affect(message, mode=mode)
    assert verdict.kind == kind
    return verdict


def test_self_deprecation_lowers_valence_and_raises_concern() -> None:
    verdict = check("我是不是很懦弱", "self_deprecation")
    assert verdict.deltas["valence"] < 0
    assert verdict.deltas["concern"] > 0
    assert verdict.trigger_ref == "affect_self_deprecation"
    assert verdict.hint and "心疼" in verdict.hint


@pytest.mark.parametrize(
    "message",
    [
        "我是不是很懦弱",
        "我很没用，什么都做不好",
        "我觉得自己就是个废物",
        "我又搞砸了，拖累大家了",
        "我讨厌这样的自己",
        "是不是我太差劲了",
    ],
)
def test_self_deprecation_patterns(message: str) -> None:
    assert analyze_affect(message).kind == "self_deprecation"


def test_ambiguous_self_reference_moves_nothing_and_probes() -> None:
    verdict = check(
        "无法承受别人的痛苦，然后跑掉了，是不是很懦弱",
        "ambiguous_self",
    )
    assert verdict.deltas == {}
    assert verdict.trigger_ref is None
    assert verdict.hint and "说的是你自己" in verdict.hint


@pytest.mark.parametrize(
    "message",
    [
        "被分手了，很难受",
        "是不是很懦弱，是不是很没用",
    ],
)
def test_subjectless_negative_statements_are_ambiguous(message: str) -> None:
    verdict = analyze_affect(message)
    assert verdict.kind == "ambiguous_self"
    assert verdict.deltas == {}


def test_hurt_by_other_when_third_party_present() -> None:
    verdict = check("他把我删了，我好难受", "hurt_by_other")
    assert verdict.deltas["valence"] < 0
    assert verdict.deltas["concern"] > 0
    assert verdict.trigger_ref == "affect_hurt_by_other"


@pytest.mark.parametrize(
    "message",
    [
        "他把我删了，我好难受",
        "我被同事针对了",
        "她总是贬低我",
        "我被他们排挤了",
    ],
)
def test_hurt_by_other_patterns(message: str) -> None:
    assert analyze_affect(message).kind == "hurt_by_other"


@pytest.mark.parametrize(
    "message",
    [
        "我被前任劈腿了",
        "他背着我和别人约会",
        "我喜欢的人把我拉黑了",
    ],
)
def test_romantic_hurt_triggers_jealousy_flavor(message: str) -> None:
    verdict = analyze_affect(message)
    assert verdict.kind == "jealousy_hurt"
    assert verdict.trigger_ref == "affect_jealousy_hurt"
    assert verdict.hint and "吃醋" in verdict.hint


def test_self_hurt_without_third_party() -> None:
    verdict = check("我被删了，很难受", "self_hurt")
    assert verdict.trigger_ref == "affect_self_hurt"
    assert verdict.deltas["valence"] < 0


def test_third_party_hurt_raises_concern_only() -> None:
    verdict = check("她被甩了，哭了一晚上", "third_party_hurt")
    assert verdict.deltas == {"concern": 0.05}
    assert verdict.hint and "别人" in verdict.hint


def test_positive_share_raises_valence() -> None:
    verdict = check("我拿到offer了！", "positive_share")
    assert verdict.deltas["valence"] > 0
    assert verdict.trigger_ref == "affect_positive_share"
    assert verdict.hint and "高兴" in verdict.hint


def test_work_mode_never_analyzes() -> None:
    verdict = analyze_affect("我是不是很懦弱", mode="work")
    assert verdict.kind is None
    assert verdict.deltas == {}


def test_sensitive_messages_never_analyzed() -> None:
    verdict = analyze_affect("我的 api key 是 sk-abc123，我很没用", mode="companion")
    assert verdict.kind is None
    assert verdict.deltas == {}


def test_neutral_and_third_party_positive_are_inert() -> None:
    assert analyze_affect("今天天气不错").kind is None
    assert analyze_affect("他的公司上市了").kind is None
    assert analyze_affect("他考上了清华").kind is None


@pytest.mark.parametrize(
    "message",
    [
        "我是不是很懦弱",
        "他把我删了，我好难受",
        "我被前任劈腿了",
        "我拿到offer了！",
        "无法承受别人的痛苦，然后跑掉了，是不是很懦弱",
    ],
)
def test_all_deltas_stay_within_engine_bounds(message: str) -> None:
    verdict = analyze_affect(message)
    for name, delta in verdict.deltas.items():
        assert name in COORDINATE_BOUNDS
        assert abs(delta) <= MAX_EVENT_DELTA
"""Response direction is per turn, informed only by the selected memories."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from mychat.chat.prompt import PromptAssembler
from mychat.chat.response_style import (
    current_direction,
    explicit_style,
    memory_direction,
    shares_context,
    transforms_source,
)
from mychat.memory.models import Memory

NOW = datetime(2026, 10, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    "message,expected",
    [
        ("今天别提以前的事，聊聊今天吧。", "fresh_start"),
        ("我不想再聊过去。", "fresh_start"),
        ("请不要使用我的长期记忆。", "fresh_start"),
        ("Please don't bring up the past.", "fresh_start"),
        ("我以前总想回去，但现在我已经不想家了。", "update"),
        ("现在我感觉好多了。", "update"),
        ("I don't like this music anymore.", "update"),
        ("我不喜欢什么？", None),
        ("我不想家了吗？", None),
        ("不是说我不想家了。", None),
        ("她说“我已经不想家了”，我不知道该怎么回。", None),
        ("她说「别提上次比赛」。我还是想说说。", None),
        ("我在想她的话。\n> 先听我说，别提以前的事。", None),
        ("她说了这些话\n\x60\x60\x60\n别提上次的事。\n\x60\x60\x60", None),
        ("我有点紧张，但请总结这份会议纪要。", "task"),
        ("请把「我已经不想家了」翻译成英语。", "task"),
    ],
)
def test_current_direction(message, expected):
    assert current_direction(message) == expected


@pytest.mark.parametrize(
    "message,expected",
    [
        ("先听我说。不过现在给我具体计划。", "plan"),
        ("给我一个方案。还是先听我说吧。", "listen"),
        ("别给我建议，我只想说说。", "listen"),
        ("我有点难过，请帮我理清头绪。", "reflect"),
        ("我没说要你给我具体计划。", None),
        ("她说「给我一个方案」。", None),
        ("她说过，别再问她了。", None),
        ("Please just listen.", "listen"),
    ],
)
def test_current_style_overrides_and_negations(message, expected):
    assert explicit_style("auto", message) == expected
    assert explicit_style("reflect", message) == "reflect"


def experience(stamp: datetime | None) -> Memory:
    return Memory(
        id=uuid4(), content="合唱比赛前，我很紧张。", kind="experience",
        status="confirmed", privacy="cloud", valid_from=stamp,
        last_recalled_at=NOW, recall_count=5,
    )


@pytest.mark.parametrize(
    "stamp,expected",
    [
        (NOW - timedelta(days=29, hours=23), "revisit"),
        ((NOW - timedelta(days=30)).replace(tzinfo=None), "historical"),
        (None, "historical"),
        (NOW + timedelta(days=1), "historical"),
    ],
)
def test_save_time_is_distinct_from_recall_heat(stamp, expected):
    row = experience(stamp)
    assert memory_direction("合唱比赛结束了，好开心。", [row], NOW) == expected
    assert memory_direction("合唱比赛是什么时间？", [row], NOW) is None
    assert memory_direction("我觉得「他很紧张」这句话不准确。", [row], NOW) is None
    row.kind = "preference"
    row.profile_key = "response_style"
    assert memory_direction("合唱比赛结束了，好开心。", [row], NOW) is None


def test_shared_mood_is_insufficient_for_lexical_recall():
    row = experience(NOW)
    assert not shares_context("我很紧张，明天要上台答辩。", row, "lexical")
    assert shares_context("你还记得上次紧张是什么时候吗？", row, "lexical")
    assert shares_context("明天是合唱比赛，好紧张。", row, "lexical")
    assert shares_context("明天要登台演唱。", row, "semantic")


@pytest.mark.parametrize("silent", [True, False])
def test_task_metadata_is_not_part_of_source_text(silent):
    text = "请翻译成英语：窗外很安静。"
    messages = PromptAssembler().assemble(
        current_message=text, history=[], persona={}, emotion={"coordinates": {"valence": .8}},
        memories=[], now_utc=NOW, local_timezone="UTC",
        continuity=None if silent else "task", silent=silent,
    )
    assert messages[-1].content == text
    assert ("Continuity for this turn:" in messages[0].content) is not silent


def test_transforming_source_text_is_distinct_from_asking_about_memories():
    assert transforms_source("请把「别提以前的事」翻译成英语。")
    assert transforms_source("Please translate this note into French.")
    assert not transforms_source("请总结这些记忆。")
    assert not transforms_source("Summarize my memories of that day.")


async def test_cross_session_requests_and_historical_context(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from eval_continuity import evaluate

    report = await evaluate(tmp_path / "replay.db")
    assert report["generator"] is None
    checks = report["checks"]
    assert len(checks) == 11 and all(checks.values()), checks


async def test_translation_of_a_familiar_topic_skips_personal_recall(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from eval_memory_lifecycle import library, open_app

    async with open_app(tmp_path / "translation.db", initialize=True) as run:
        await run.send("我喜欢在下雨天听钢琴曲。", local=False)
        music, = (await library(run)).values()
        message = "请翻译成英语：下雨天听到了雷声。"
        turn = await run.send(message, local=False)
        assert turn.context["continuity"] == "task"
        assert turn.excludes(music)
        assert turn.request.messages[-1].content == message
        assert (await library(run))[music["id"]]["recall_count"] == 0
        rain = await run.send("窗外又下雨了，有点想家。", local=False)
        assert rain.includes(music)
        assert rain.context["continuity"] == "revisit"

"""Weather is background context only: no per-turn weather chatter."""

from __future__ import annotations

from datetime import UTC, datetime

from mychat.chat.prompt import PromptAssembler


def assemble(*, geo: object):
    return PromptAssembler().assemble(
        current_message="你好",
        history=[],
        persona={},
        emotion={},
        memories=[],
        now_utc=datetime(2026, 8, 13, 4, 0, tzinfo=UTC),
        local_timezone="Asia/Shanghai",
        trust="cloud",
        geo=geo,
    )


def test_weather_is_injected_but_usage_is_restricted() -> None:
    messages = assemble(geo={"place": "上海", "weather": "晴，27°C"})
    tail = messages[-1].content
    assert "User environment:" in tail
    assert "当前天气：晴，27°C" in tail
    assert "默认不要主动提起" in tail
    assert "最多提一次" in tail
    assert "不要使用'我查了天气'这类表述" in tail


def test_environment_line_is_omitted_without_geo_data() -> None:
    messages = assemble(geo={})
    tail = messages[-1].content
    assert "User environment:" not in tail

"""Rule-based reminder parsing from chat messages."""

from __future__ import annotations

from datetime import UTC, datetime

from mychat.proactive.parsing import parse_reminder

NOW = datetime(2026, 8, 13, 8, 30, tzinfo=UTC)  # 16:30 in Asia/Shanghai


def parse(text: str):
    return parse_reminder(text, now_utc=NOW, timezone="Asia/Shanghai")


def test_care_reminder_rolls_to_tomorrow() -> None:
    spec = parse("10点主动关心我")
    assert spec is not None
    assert spec.care is True
    assert spec.content == "主动关心她"
    assert spec.recurrence_seconds is None
    # 10:00 CST = 02:00 UTC; already passed today, so tomorrow.
    assert spec.next_run_at == datetime(2026, 8, 14, 2, 0, tzinfo=UTC)


def test_tomorrow_morning_reminder() -> None:
    spec = parse("明天上午9点提醒我开会")
    assert spec is not None
    assert spec.care is False
    assert spec.content == "开会"
    assert spec.next_run_at == datetime(2026, 8, 14, 1, 0, tzinfo=UTC)


def test_evening_period_same_day() -> None:
    spec = parse("今晚10点记得提醒我吃药")
    assert spec is not None
    assert spec.care is False
    assert spec.content == "吃药"
    # 22:00 CST = 14:00 UTC on the same day (future at 08:30 UTC).
    assert spec.next_run_at == datetime(2026, 8, 13, 14, 0, tzinfo=UTC)


def test_daily_recurrence() -> None:
    spec = parse("每天下午3点提醒我喝水")
    assert spec is not None
    assert spec.recurrence_seconds == 86400
    assert spec.content == "喝水"
    # 15:00 CST = 07:00 UTC today; already passed, so tomorrow.
    assert spec.next_run_at == datetime(2026, 8, 14, 7, 0, tzinfo=UTC)


def test_half_hour_and_wake_up() -> None:
    spec = parse("明早8点半叫我起床")
    assert spec is not None
    assert spec.care is False
    assert spec.content == "起床"
    assert spec.next_run_at == datetime(2026, 8, 14, 0, 30, tzinfo=UTC)


def test_evening_tonight_adds_twelve_hours() -> None:
    spec = parse("今晚10点关心我")
    assert spec is not None
    assert spec.care is True
    assert spec.next_run_at == datetime(2026, 8, 13, 14, 0, tzinfo=UTC)


def test_no_intent_ignored() -> None:
    assert parse("你觉得几点出发比较好？") is None
    assert parse("10点") is None


def test_negation_ignored() -> None:
    assert parse("不用提醒我，10点我自己来") is None

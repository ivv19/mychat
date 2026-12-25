"""Rule-based extraction of scheduled reminders from chat messages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_TIME_RE = re.compile(
    r"(凌晨|早上|上午|中午|下午|傍晚|晚上|夜里|明早|明晚|今晚|今早)?"
    r"\s*(\d{1,2}|[零一二两三四五六七八九十]{1,3})\s*[点时:：]"
    r"\s*(?:半|一刻|三刻|(\d{1,2}|[零一二两三四五六七八九十]{1,3})\s*分?)?"
)
_INTENT_RE = re.compile(
    r"提醒|记得|叫我|喊我|关心|问候|找我|理理我|想起我|夸夸|抱抱"
)
_NEGATION_RE = re.compile(
    r"别提醒|不要提醒|不用提醒|别叫我|不要叫我|不用叫我|不用管"
)
_CARE_RE = re.compile(r"关心|问候|找我|理理我|想起我|夸夸|抱抱")
_RECUR_RE = re.compile(r"每天|每日|每天早上|每天晚上")
_MORNING_PERIODS = {"凌晨", "早上", "上午", "今早", "明早"}
_NOON_PERIODS = {"中午"}
_EVENING_PERIODS = {"下午", "傍晚", "晚上", "夜里", "今晚", "明晚"}
_CN_DIGITS = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3,
    "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}


def _cn_number(value: str) -> int | None:
    """Convert a Chinese numeral (one to nine, ten, two) to an int."""
    if not value:
        return None
    if value in _CN_DIGITS:
        return _CN_DIGITS[value]
    if "十" in value:
        left, _, right = value.partition("十")
        tens = _CN_DIGITS.get(left, 1) if left else 1
        ones = _CN_DIGITS.get(right, 0) if right else 0
        return tens * 10 + ones
    return None


@dataclass(frozen=True, slots=True)
class ReminderSpec:
    content: str
    next_run_at: datetime
    recurrence_seconds: int | None
    care: bool
    timezone: str


def parse_reminder(
    text: str,
    *,
    now_utc: datetime,
    timezone: str,
) -> ReminderSpec | None:
    """Parse '10点提醒我/明早8点叫我起床/每天下午3点关心我' intents."""
    if not isinstance(text, str) or not text.strip():
        return None
    if _NEGATION_RE.search(text):
        return None
    if not _INTENT_RE.search(text):
        return None
    try:
        zone = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        zone = ZoneInfo("Asia/Shanghai")
    if now_utc.tzinfo is None or now_utc.utcoffset() is None:
        raise ValueError("now_utc must be timezone-aware")
    match = _TIME_RE.search(text)
    if match is None:
        return None
    period = match.group(1) or ""
    hour = _cn_number(match.group(2))
    if hour is None:
        hour = int(match.group(2))
    minute_raw = match.group(3)
    minute = _cn_number(minute_raw) if minute_raw else 0
    if minute is None:
        minute = int(minute_raw or 0)
    if match.group(0).endswith("半"):
        minute = 30
    elif match.group(0).endswith("一刻"):
        minute = 15
    elif match.group(0).endswith("三刻"):
        minute = 45
    if hour == 12 and period in {"凌晨", "早上", "上午", "今早"}:
        hour = 0
    elif period in _EVENING_PERIODS:
        hour += 12
    if hour == 24:
        hour = 0
    if not 0 <= hour <= 23:
        return None
    local_now = now_utc.astimezone(zone)
    day_offset = 0
    if _RECUR_RE.search(text):
        recurrence: int | None = 86400
    else:
        recurrence = None
        if re.search(r"后天", text):
            day_offset = 2
        elif re.search(r"明天|明早|明晚", text):
            day_offset = 1
    target = datetime(
        (local_now + timedelta(days=day_offset)).year,
        (local_now + timedelta(days=day_offset)).month,
        (local_now + timedelta(days=day_offset)).day,
        hour,
        minute,
        tzinfo=zone,
    )
    next_run = target.astimezone(UTC)
    attempts = 0
    while next_run <= now_utc and attempts < 3:
        next_run = next_run + timedelta(
            days=1 if recurrence is not None else 1
        )
        attempts += 1
    care = bool(_CARE_RE.search(text))
    return ReminderSpec(
        content=_clean_content(text, care),
        next_run_at=next_run,
        recurrence_seconds=recurrence,
        care=care,
        timezone=timezone,
    )


_PREFIX_RE = re.compile(
    r"^\s*(?:今天|明天|明早|明晚|今晚|后天|每天早上|每天晚上|每天|每日)?"
    r"\s*(?:请|帮我|麻烦)?\s*"
    r"(?:(?:提醒|记得|叫我|喊我)\s*(?:我|偶)?\s*)*"
)


def _clean_content(text: str, care: bool) -> str:
    if care:
        return "主动关心她"
    cleaned = _TIME_RE.sub("", text)
    cleaned = _PREFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"[，。！!？?、\s]+$", "", cleaned)
    return cleaned.strip() or "提醒"

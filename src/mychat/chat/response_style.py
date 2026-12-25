"""Select a response style from the user's directions and approved memory."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, cast

from mychat.memory.models import Memory
from mychat.memory.retrieval import RecallQuery
from mychat.memory.schemas import RESPONSE_STYLE_KEY, RESPONSE_STYLE_LABELS, SupportStyle
from mychat.temporal.service import as_utc

RequestedStyle = SupportStyle | Literal["auto"]
ResolvedStyle = SupportStyle | Literal["balanced"]
StyleSource = Literal["explicit", "preference", "default"]
Continuity = Literal["fresh_start", "update", "revisit", "historical", "task"]

# Only pre-authored directives go into the system message. No user text, labels
# inferred from the user's mood, or excerpts of remembered events go here.
CONTINUITY_DIRECTIONS: dict[Continuity, str] = {
    "fresh_start": (
        "仅回应用户刚提出的新话题，专心聊眼前的事。不提旧话题、旧偏好或记忆操作。"
    ),
    "update": (
        "以用户这次说的变化为准，不沿用过去的情绪或喜好。"
        "不替用户判断变化是好是坏，也别猜测原因。"
    ),
    "revisit": (
        "先回应用户现在的感受。确实贴切时，可以轻轻提起一条旧记忆。"
        "只提记忆里明说的事实，不添加动机、效果或因果关系。"
        "不能把过去的喜好说成习惯或应对情绪的方法。"
    ),
    "historical": (
        "旧经历仅供理解背景。以用户现在的感受为主，除非用户主动追问，"
        "不复述过去的负面情绪，也不要求对比今昔。至多提一个有用的旧细节。"
        "记录时间不代表事情发生的时间。"
    ),
    "task": (
        "Deliver the requested result directly, in the requested format. Leave personal "
        "recollections and emotional commentary out unless the task asks for them."
    ),
}

_DIRECTIONS = {
    "listen": (
        "Reflect what the user shared in their own terms. Naturally acknowledge one concrete "
        "detail from this message when one is available so the reply feels specific. "
        "Give them space to continue in their own words. Keep advice and next steps for "
        "when the user asks for them. Let the user describe their own feelings and motives. "
        "倾听时用一两句回应，最多问一个问题。不要给建议，也别把引语当成用户的请求。"
    ),
    "reflect": "Help the user sort the situation. Separate what is known from assumptions and ask one focused question if needed.",
    "plan": (
        "Give concrete, manageable next steps. Start with the smallest useful action and "
        "mention important dependencies. Fit every step into the user's stated time budget. "
        "时间有限时先确认时限，按时限分配每一步的用时，每步一句话。"
    ),
}

# Match instructions in the user's own clauses, not reported speech.
_CLAUSE = r"(?:^|[。！？；，\n.!?;,])\s*"
_SENTENCE_START = (
    _CLAUSE + r"(?:(?:但是?|不过|还是|那就|but\b|instead\b)\s*)?"
    r"(?:(?:现在|今天|这次|这回|今晚|这会儿|now\b)\s*)?(?:请你?\s*)?"
)
_EXPLICIT: dict[SupportStyle, re.Pattern[str]] = {
    "listen": re.compile(
        _SENTENCE_START + r"(?:先听我说|听我说就好|我只想(?:说说|倾诉|让你听)|"
        r"(?:先)?(?:别|不要|不用)(?:急着)?给(?:我)?(?:建议|方案|计划)|"
        r"(?:please\s+)?just listen\b|please listen\b|don['’]t give me advice\b)",
        re.IGNORECASE,
    ),
    "reflect": re.compile(
        _SENTENCE_START + r"(?:帮我理清(?:思路|头绪)|帮我一起梳理|help me think (?:it|this) through\b)",
        re.IGNORECASE,
    ),
    "plan": re.compile(
        _SENTENCE_START + r"(?:(?:直接)?给我(?:一个)?(?:行动计划|行动步骤|具体建议|具体计划|具体步骤|计划|方案)|"
        r"给我(?:几个|三[个条])步骤|帮我制定(?:一个)?计划|帮我想(?:想)?下一步|"
        r"(?:please )?give me (?:a plan|next steps)\b)",
        re.IGNORECASE,
    ),
}

_QUOTED_OR_FENCED = re.compile(
    r'^[ \t]*>[^\n]*|\x60{3}[\s\S]*?(?:\x60{3}|\Z)|“[^”]*”|「[^」]*」|"[^"]*"',
    re.MULTILINE,
)
_FRESH_START = re.compile(
    _SENTENCE_START + r"(?:"
    r"(?:我)?(?:先)?(?:别|不要|不用|不想)(?:再)?(?:提起?|聊|回忆|带入|使用|用|参考|翻)(?:我们?|你)?(?:的)?"
    r"(?:过去|以前|往事|旧事|旧账|旧记忆|之前|上次|从前|那件事|这件事|记忆|历史|长期记忆)"
    r"|(?:我们)?(?:换个话题|只聊现在|只聊当下)"
    r"|(?:please )?(?:don['’]t|do not) (?:bring up|mention|use) (?:the past|old memories|our previous|my previous|my memories)\b"
    r"|(?:let['’]s )?(?:change the subject|start fresh)\b)",
    re.IGNORECASE,
)
_UPDATE = re.compile(
    _CLAUSE + r"(?:(?:但是?|不过|其实|可是)\s*)?(?:我)?(?:现在|今天|最近|如今|这次|后来)?(?:我)?"
    r"(?:已经|早就|终于|其实)?(?:"
    r"不(?:再|那么|太)?(?:想家(?!人|里)|紧张|难过|担心|焦虑|害怕|怕了|伤心|生气|喜欢|爱听|想听|想去|想要)"
    r"|(?:心情|感觉|状态)?(?:好多了|好些了|好起来了|恢复了|平静了|放下了|想开了|没事了)"
    r"|(?:现在|已经)?(?:改主意了|改成了|改为|换成了))"
    r"|" + _CLAUSE + r"(?:(?:but|actually|now)\s+)?i(?:['’]m| am)? (?:no longer\b|"
    r"(?:feel(?:ing)? )?(?:much )?better now\b|changed my mind\b|don['’]t .{1,40} anymore\b)",
    re.IGNORECASE,
)
_EMOTIONAL_CONTEXT = re.compile(
    r"想家|紧张|难过|担心|焦虑|害怕|伤心|生气|孤单|孤独|想念|心情|失落|"
    r"压力|失眠|委屈|低落|疲惫|开心|高兴|兴奋|轻松|幸福|好累|很累|有点累|"
    r"陪我|想聊聊|想说说|又想起|还记得那次|"
    r"\b(?:homesick|lonely|anxious|excited|happy|sad|worried|afraid|nervous|miss|stressed|overwhelmed)\b",
    re.IGNORECASE,
)
_FILLERS = re.compile(
    r"我很|我好|我有|有点|现在|这次|今天|昨天|上次|感觉|觉得|真的|特别|有些|还是|有一点|"
    r"\b(?:feel|feeling|so|very|really|am|was|today|again)\b", re.IGNORECASE,
)
_ASKS_ABOUT_PAST = re.compile(
    r"还记得|我上次|之前的我|以前的我|我以前|记忆里|\b(?:remember|last time|previously)\b",
    re.IGNORECASE,
)
_CHINESE_TASK_PREFIX = (
    r"(?:(?:但(?:是)?|不过|然后)\s*)?"
    r"(?:(?:请你?|麻烦你?|能不能|能否|可以|可不可以|我想请你)\s*)?"
    r"(?:帮我\s*)?(?:直接\s*)?"
)
_CODE_OR_DOCUMENT = (
    r"程序|脚本|代码|函数|算法|正则|单元测试|网页|邮件|报告|文案|"
    r"Python|JavaScript|TypeScript|SQL|Bash"
)
_CHINESE_TASK = re.compile(
    _CLAUSE + _CHINESE_TASK_PREFIX
    + rf"(?:"
    rf"(?:写|改写|生成|实现|修改|检查|调试|修复)[^。！？；，\n]{{0,28}}(?:{_CODE_OR_DOCUMENT})"
    rf"|(?:用|以)\s*(?:Python|JavaScript|TypeScript|SQL|Bash|PowerShell)\b\s*(?:写|实现|查询|生成)"
    r"|翻译(?:一?下|成|为|这|下文|以下|附件|上文|[：:])"
    r"|把[^。！？；，\n]{1,48}翻译(?:成|为)"
    r"|(?:总结|概括|摘要)(?:一下)?\s*(?:这[篇段份个封本些里]|上[述文面]|下[列文面]|以下|文档|原文|文章|会议|附件|报告|[：:])"
    r")",
    re.IGNORECASE,
)
_SOURCE_TRANSFORM = re.compile(
    _CLAUSE + _CHINESE_TASK_PREFIX
    + r"(?:翻译|把[^。！？；，\n]{1,48}翻译|总结|概括|摘要|改写)"
    r"|" + _CLAUSE + r"(?:(?:but|then)\s+)?(?:(?:please|can you|could you|would you|help me)\s+)?"
    r"(?:translate|summari[sz]e|rewrite|proofread)\b",
    re.IGNORECASE,
)
_ENGLISH_TASK = re.compile(
    _CLAUSE
    + r"(?:(?:but|then)\s+)?"
    r"(?:(?:please|can you(?: please)?|could you(?: please)?|would you|help me)\s+)?"
    r"(?:"
    r"(?:translate|summari[sz]e|rewrite|proofread)\s+(?:this|that|these|the|my|it|what follows)\b"
    r"|translate\s+[^.!?;,\n]{1,72}\s+into\b"
    r"|(?:translate|summari[sz]e)\s*[:：]"
    r"|(?:write|create|generate|implement|debug|fix|refactor)\s+[^.!?;,\n]{0,48}"
    r"\b(?:code|program|function|script|query|test|regex|python|javascript|typescript|sql|email|report)\b"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ResponseStyle:
    style: ResolvedStyle
    source: StyleSource

    @property
    def instruction(self) -> str | None:
        return _DIRECTIONS.get(self.style)


def explicit_style(requested: RequestedStyle, message: str) -> SupportStyle | None:
    if requested != "auto":
        return requested
    unquoted = _QUOTED_OR_FENCED.sub(" ", message)
    matches = [
        (match.start(), style)
        for style, pattern in _EXPLICIT.items()
        for match in pattern.finditer(unquoted)
    ]
    return max(matches)[1] if matches else None


def requests_task(message: str) -> bool:
    """Match explicit deliverables in the user's own words."""
    unquoted = _QUOTED_OR_FENCED.sub(" ", message)
    return bool(_CHINESE_TASK.search(unquoted) or _ENGLISH_TASK.search(unquoted))


def transforms_source(message: str) -> bool:
    """Avoid inserting personal records into a request to process supplied text."""
    unquoted = _QUOTED_OR_FENCED.sub(" ", message)
    return bool(
        _SOURCE_TRANSFORM.search(unquoted)
        and not re.search(r"记忆|知识库|历史对话|之前的聊天|\b(?:memories|knowledge base|previous chats)\b",
                          unquoted, re.IGNORECASE)
    )


def current_direction(message: str) -> Continuity | None:
    """Resolve explicit boundaries before asking the memory service for records."""
    unquoted = _QUOTED_OR_FENCED.sub(" ", message)
    if _FRESH_START.search(unquoted):
        return "fresh_start"
    if requests_task(message):
        return "task"
    change = _UPDATE.search(unquoted)
    if change and not re.match(r"[^。！；，\n.!;,]{0,48}(?:吗|么|什么|哪些|[?？])", unquoted[change.end():]):
        return "update"
    return None


def memory_direction(
    message: str, memories: Sequence[Memory], now: datetime
) -> Continuity | None:
    """Use save age, never last retrieval, for context about a past experience."""
    personal = [
        item for item in memories
        if item.kind in {"experience", "episode", "relationship", "preference"}
        and item.profile_key != RESPONSE_STYLE_KEY
    ]
    if not personal or not _EMOTIONAL_CONTEXT.search(_QUOTED_OR_FENCED.sub(" ", message)):
        return None
    for item in personal:
        saved = as_utc(item.valid_from or item.created_at)
        if saved is None or not timedelta() <= now - saved < timedelta(days=30):
            return "historical"
    return "revisit"


def shares_context(message: str, item: Memory, reason: str | None) -> bool:
    """A shared feeling alone doesn't link a past event to a new one."""
    if reason != "lexical" or item.kind not in {"experience", "episode", "relationship", "fact"}:
        return True
    if not _EMOTIONAL_CONTEXT.search(item.content) or _ASKS_ABOUT_PAST.search(message):
        return True

    def topic(text: str) -> tuple[str, ...]:
        stripped = _FILLERS.sub(" ", _EMOTIONAL_CONTEXT.sub(" ", text))
        return RecallQuery.parse(stripped.casefold()).terms

    return not set(topic(message)).isdisjoint(topic(item.content))


def resolve_style(explicit: SupportStyle | None, preference: Memory | None) -> ResponseStyle:
    if explicit is not None:
        return ResponseStyle(explicit, "explicit")
    if preference is not None:
        style = preference.profile_value
        if isinstance(style, str) and style in RESPONSE_STYLE_LABELS:
            return ResponseStyle(cast(SupportStyle, style), "preference")
    return ResponseStyle("balanced", "default")

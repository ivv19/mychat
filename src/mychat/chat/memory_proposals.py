"""Passive extraction of local-only structured memory proposals.

The extractor never writes memory/profile truth: it only parses an
optional structured block from a local model reply and returns proposal
metadata plus the cleaned reply text.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Literal

from mychat.chat.prompt import _contains_sensitive_configuration
from mychat.chat.response_style import _QUOTED_OR_FENCED, requests_task

MemoryProposalKind = Literal[
    "fact",
    "preference",
    "experience",
    "relationship",
    "project",
    "boundary",
    "episode",
]
MemoryTier = Literal["long", "medium", "short"]
ProposalPrivacy = Literal["cloud", "private_local"]

_MEMORY_PROPOSAL_KINDS = frozenset(
    {
        "fact",
        "preference",
        "experience",
        "relationship",
        "project",
        "boundary",
        "episode",
    }
)
_MEMORY_TIERS = frozenset({"long", "medium", "short"})
_LONG_TERM_MARKERS = (
    "一直",
    "永远",
    "从来",
    "始终",
    "最喜欢",
    "最讨厌",
    "最爱",
    "最怕",
    "最想要",
    "我叫",
    "我是",
    "我住在",
    "我来自",
    "我出生",
    "生日",
    "职业",
    "习惯",
    "性格",
    "原则",
)
_SHORT_TERM_MARKERS = (
    "今天",
    "昨天",
    "明天",
    "昨晚",
    "本周",
    "下周",
    "上周",
    "最近",
    "临时",
    "暂时",
    "待办",
    "计划",
    "会议",
    "安排",
    "稍后",
)
MAX_PROPOSAL_CONTENT_CHARS = 1000
DEFAULT_PROPOSAL_LIMIT = 3
_OPEN_TAG = "[memory_proposals]"
_CLOSE_TAG = "[/memory_proposals]"
_MARKER_PATTERN = re.compile(
    r"\[memory_proposals\](.*?)\[/memory_proposals\]",
    re.DOTALL,
)
_BARE_START_PATTERN = re.compile(r"[\{\[]\s*\"kind\"\s*:")
_BARE_LITERAL_HINT = re.compile(
    r"[\{\[]\s*\"kind\"\s*:\s*\"[A-Za-z_]+\"[^\n]*?\"content\"\s*:",
    re.DOTALL,
)
_STRAY_TAG_PATTERN = re.compile(r"\[\s*/?\s*memory_proposals\s*\]")
_SKIP_SAVING = re.compile(
    r"(?:不要|不用|不必|别|不许|禁止)(?:再|给我|帮我|把.{0,16})?(?:记|存|保存|保留|写入)"
    r"|(?:忘掉|忘记|删除|清除)(?:刚才|我|这|那|上|有关|关于)"
    r"|\b(?:do not|don['’]t|never)\s+(?:remember|save|store|memorize|record)\b"
    r"|\bforget\s+(?:this|that|what|my|the)\b",
    re.IGNORECASE,
)


def allow_auto_memory(message: str) -> bool:
    """Skip ambiguous attribution and explicit opt-outs across both extractors."""
    return not (
        _SKIP_SAVING.search(message)
        or _QUOTED_OR_FENCED.search(message)
        or requests_task(message)
        or _contains_sensitive_configuration(message)
    )


def classify_tier(kind: str, content: str) -> MemoryTier:
    """Deterministic fallback when the local model omits a tier.

    Boundaries, relationships, preferences and identity-like facts are
    durable; projects and episodes are medium; transient day-level facts
    and experiences are short.
    """

    text = content.casefold()
    if kind in {"boundary", "relationship"}:
        return "long"
    if kind == "preference":
        return "long"
    if any(marker in text for marker in _LONG_TERM_MARKERS):
        return "long"
    if kind in {"experience", "episode"}:
        return "short"
    if any(marker in text for marker in _SHORT_TERM_MARKERS):
        return "short"
    return "medium"


@dataclass(frozen=True, slots=True)
class MemoryProposal:
    """Validated proposal metadata with no database side effects."""

    kind: MemoryProposalKind
    content: str
    confidence: float
    privacy: ProposalPrivacy = "cloud"
    tier: MemoryTier = "medium"

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in _MEMORY_PROPOSAL_KINDS:
            raise ValueError("proposal kind is not supported")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("proposal content must be non-empty")
        if len(self.content) > MAX_PROPOSAL_CONTENT_CHARS:
            raise ValueError("proposal content exceeds the length limit")
        if isinstance(self.confidence, bool) or not isinstance(
            self.confidence, (int, float)
        ):
            raise ValueError("proposal confidence must be numeric")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("proposal confidence must be between 0 and 1")
        if self.tier is None:
            object.__setattr__(
                self, "tier", classify_tier(self.kind, self.content)
            )
        if not isinstance(self.tier, str) or self.tier not in _MEMORY_TIERS:
            raise ValueError("proposal tier is not supported")
        if self.content != self.content.strip():
            object.__setattr__(self, "content", self.content.strip())


def _remove_marker(text: str, match: re.Match[str]) -> str:
    cleaned = text[: match.start()] + text[match.end() :]
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _parse_proposal_items(
    parsed: object,
    *,
    remaining_limit: int,
) -> tuple[MemoryProposal, ...]:
    """Convert a parsed JSON literal into validated proposals."""
    items = parsed if isinstance(parsed, list) else [parsed]
    proposals: list[MemoryProposal] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            proposals.append(
                MemoryProposal(
                    kind=item.get("kind"),
                    content=item.get("content"),
                    confidence=item.get("confidence"),
                    tier=item.get("tier"),
                )
            )
        except (TypeError, ValueError):
            continue
        if len(proposals) >= remaining_limit:
            break
    return tuple(proposals)


def _bare_proposal_span(text: str, start: int) -> tuple[int, int, bool]:
    """Return (span_start, span_end, closed) for a JSON literal at start.

    When the literal is an object inside an array, the span extends back to
    the opening bracket so the whole array is treated as one unit. Brackets
    are counted naively; strings that contain brackets are rare in proposal
    content and a parse failure simply keeps the text as-is.
    """
    scan_start = start
    if text[start] == "{":
        j = start - 1
        while j >= 0 and text[j].isspace():
            j -= 1
        if j >= 0 and text[j] in "[,":
            k = j
            while k >= 0 and text[k].isspace():
                k -= 1
            if k >= 0 and text[k] == "[":
                scan_start = k
    brace = 0
    bracket = 0
    for index in range(scan_start, len(text)):
        ch = text[index]
        if ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
            if brace == 0 and bracket == 0:
                return scan_start, index + 1, True
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
            if brace == 0 and bracket == 0:
                return scan_start, index + 1, True
    return scan_start, len(text), False


def _strip_bare_proposals(
    text: str,
    *,
    limit: int,
) -> tuple[str, tuple[MemoryProposal, ...]]:
    """Strip untagged proposal JSON literals that the model emitted raw.

    Tagged [memory_proposals] blocks are skipped so their contents are only
    handled by the tagged-block parser.
    """
    tagged_spans = [
        (match.start(), match.end()) for match in _MARKER_PATTERN.finditer(text)
    ]
    clean_parts: list[str] = []
    proposals: list[MemoryProposal] = []
    pos = 0
    while True:
        match = _BARE_START_PATTERN.search(text, pos)
        if match is None:
            clean_parts.append(text[pos:])
            break
        skipped = _STRAY_TAG_PATTERN.match(text, pos)
        if skipped is not None:
            pos = skipped.end()
            continue
        tagged_end = next(
            (
                end
                for start, end in tagged_spans
                if start <= match.start() < end
            ),
            None,
        )
        if tagged_end is not None:
            # keep tagged blocks untouched; only their inner JSON must not
            # be re-processed as bare proposals
            clean_parts.append(text[pos:tagged_end])
            pos = tagged_end
            continue
        literal_start = match.start()
        if literal_start > 0 and text[literal_start - 1].isalnum():
            # part of a larger identifier; leave untouched
            clean_parts.append(text[pos : literal_start + 1])
            pos = literal_start + 1
            continue
        span_start, end, closed = _bare_proposal_span(text, literal_start)
        clean_parts.append(text[pos:span_start])
        literal = text[span_start:end]
        if not closed:
            # incomplete JSON: keep it (frontend hides incomplete frames)
            clean_parts.append(literal)
            break
        parsed: object = None
        try:
            parsed = json.loads(literal)
        except (TypeError, ValueError):
            parsed = None
        if parsed is None:
            if _BARE_LITERAL_HINT.search(literal) is not None:
                # malformed model output (e.g. [memory_proposals]["kind":...])
                # that clearly carries proposal fields; drop it with any
                # stray tag that precedes it
                if clean_parts:
                    clean_parts[-1] = _STRAY_TAG_PATTERN.sub(
                        "", clean_parts[-1]
                    )
                pos = end
                continue
            clean_parts.append(literal)
            pos = end
            continue
        parsed_proposals = _parse_proposal_items(
            parsed, remaining_limit=limit - len(proposals)
        )
        if parsed_proposals:
            proposals.extend(parsed_proposals)
            if clean_parts:
                clean_parts[-1] = _STRAY_TAG_PATTERN.sub(
                    "", clean_parts[-1]
                )
        else:
            clean_parts.append(literal)
        pos = end
    cleaned = "".join(clean_parts)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(), tuple(proposals)


_ZODIAC_CHARS = "鼠牛虎兔龙蛇马羊猴鸡狗猪"

_DURABLE_FACT_PATTERNS: tuple[
    tuple[re.Pattern[str], MemoryProposalKind, str, MemoryTier],
    ...,
] = (
    (re.compile(r"我叫(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,12})"), "fact", "用户的名字是{value}", "long"),
    (re.compile(r"我的名字(?:\u662f|\u53eb)(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,12})"), "fact", "用户的名字是{value}", "long"),
    (re.compile(r"\bmy name is (?P<value>[A-Za-z][A-Za-z0-9 _-]{0,19})", re.IGNORECASE), "fact", "用户的名字是{value}", "long"),
    (re.compile(r"我属(?P<value>[" + _ZODIAC_CHARS + r"])"), "fact", "用户属{value}（生肖）", "long"),
    (re.compile(r"我(?:\u7684)?\u751f日(?:\u662f|\u5728)?(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,24})"), "fact", "用户的生日是{value}", "long"),
    (re.compile(r"我(?:\u73b0?\u5728)?\u4f4f(?:\u5728)?(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,20})"), "fact", "用户住在{value}", "long"),
    (re.compile(r"我来自(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,20})"), "fact", "用户来自{value}", "long"),
    (re.compile(r"我的家乡(?:\u662f)?(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,20})"), "fact", "用户的家乡是{value}", "long"),
    (re.compile(r"(?:(?:\u6211(?:\u5e73\u65f6|\u7ecf\u5e38|\u5076\u5c14)?)|(?<![\u4ed6\u5979\u4eba\u65f6])(?:\u5e73\u65f6|\u7ecf\u5e38|\u5076\u5c14))(?:最)?喜欢(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,30})"), "preference", "用户喜欢{value}", "long"),
    (re.compile(r"(?:(?:\u6211(?:\u5e73\u65f6|\u7ecf\u5e38|\u5076\u5c14)?)|(?<![\u4ed6\u5979\u4eba\u65f6])(?:\u5e73\u65f6|\u7ecf\u5e38|\u5076\u5c14))(?:最)?讨厌(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,30})"), "preference", "用户讨厌{value}", "long"),
    (re.compile(r"(?:(?:\u6211)|(?<![\u4ed6\u5979\u4eba\u65f6])(?:\u5e73\u65f6|\u7ecf\u5e38|\u5076\u5c14))不喜欢(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,30})"), "preference", "用户不喜欢{value}", "long"),
    (re.compile(r"我养了(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,20})"), "fact", "用户养了{value}", "long"),
    (re.compile(r"我的职业(?:\u662f)?(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,20})"), "fact", "用户的职业是{value}", "long"),
    (re.compile(r"我是做(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,20})\u7684"), "fact", "用户的职业是{value}", "long"),
    (re.compile(r"我在(?P<value>[^\s\u3002\uff0c,.!?\uff01\uff1f\u3001]{1,20})(?:\u5de5作|\u4e0a班)"), "fact", "用户在{value}工作", "long"),
    (re.compile(r"我的?mbti(?:是)?\s*(?P<value>[A-Za-z]{4})", re.IGNORECASE), "fact", "用户的MBTI是{value}", "long"),
    (re.compile(r"我的?星座(?:(?:是)|(?:为))\s*(?P<value>[^\s，。,.!?！？、]{1,10})"), "fact", "用户的星座是{value}", "long"),
    (re.compile(r"(?<![他她人])(?<![他她]的)绩点(?:是|为|有)?\s*(?P<value>\d(?:\.\d+)?)"), "fact", "用户的绩点是{value}", "long"),
    (re.compile(r"(?<![他她人])(?<![他她]的)gpa(?:是|为|有)?\s*(?P<value>\d(?:\.\d+)?)", re.IGNORECASE), "fact", "用户的绩点是{value}", "long"),
    (re.compile(r"我(?:是|现在|在读)?(?P<value>大[一二三四五六]|研[一二三])"), "fact", "用户是{value}", "long"),
    (re.compile(r"我(?:的)?专业(?:是|为)?(?P<value>[^\s，。,.!?！？、]{1,15})"), "fact", "用户的专业是{value}", "long"),
    (re.compile(r"我想(?P<value>保研|考研|留学|出国)"), "preference", "用户想{value}", "long"),
)

# Prefixes that indicate a transient rather than durable statement.
_DURABLE_SKIP_PREFIXES = (
    "你",  # you
    "这",  # this
    "那",  # that
    "刚",  # just now
    "今",  # today
    "明",  # tomorrow
    "昨",  # yesterday
    "下",  # next
    "上",  # last
    "得",  # "I live very ..." qualifier
    "什",  # shenme (question echo)
    "哈",  # sha (what)
    "谁",  # shei (who)
    "哪",  # na/nei (which)
    "怎",  # zenme (how)
    "为",  # weishenme (why)
    "几",  # ji (how many)
    "多",  # duo (how much)
    "何",  # he (what)
    "吗",  # ma
    "呢",  # ne
)


def extract_durable_facts(
    text: str,
    *,
    limit: int = 5,
) -> tuple[MemoryProposal, ...]:
    """Deterministically capture common durable user facts from a message.

    Works without any model output, so identity/preference basics are
    remembered even when the assistant omits its [memory_proposals] block.
    Only explicit, high-precision patterns are matched; nothing is inferred.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    seen: set[tuple[str, str]] = set()
    proposals: list[MemoryProposal] = []
    for pattern, kind, template, tier in _DURABLE_FACT_PATTERNS:
        for match in pattern.finditer(text):
            value = match.group("value").strip()
            if not value or value[0] in _DURABLE_SKIP_PREFIXES:
                continue
            content = template.format(value=value)
            key = (kind, content.casefold())
            if key in seen:
                continue
            seen.add(key)
            proposals.append(
                MemoryProposal(
                    kind=kind,
                    content=content,
                    confidence=0.95,
                    tier=tier,
                )
            )
            if len(proposals) >= limit:
                return tuple(proposals)
    return tuple(proposals)


_QUESTION_MARKERS = (
    "\u5417",      # ma
    "\u561b",      # me (softener)
    "\u4e48",      # me (what)
    "\u4ec0\u4e48",  # shenme
    "\u54ea",      # na/nei
    "\u600e\u4e48",  # zenme
    "\u4e3a\u4ec0\u4e48",  # weishenme
    "\u662f\u4e0d\u662f",  # shi bu shi
    "\u6709\u6ca1\u6709",  # you mei you
    "\u591a\u5c11",  # duoshao
    "\u8c01",      # shei
    "\uff1f",      # fullwidth ?
    "?",
)


def looks_interrogative(content: str) -> bool:
    """Reject proposal content that is really a question, not a fact.

    Models occasionally echo the user's question back as a proposed fact
    (for example "\u7528\u6237\u7684\u540d\u5b57\u662f\u4ec0\u4e48\u540d\u5b57");
    such entries would pollute long-term memory, so they are filtered out.
    """
    if not isinstance(content, str):
        return False
    return any(marker in content for marker in _QUESTION_MARKERS)


_CONVERSATION_TIME_MARKERS = (
    "近期",
    "上次",
    "本次",
    "这次",
    "刚才",
    "刚刚",
    "之前",
    "这几天",
    "最近",
)
_CONVERSATION_VERB_MARKERS = (
    "讨论",
    "聊天",
    "对话",
    "聊到",
    "说起",
    "谈到",
    "提到",
)


def looks_like_conversation_summary(content: str) -> bool:
    """Reject meta-commentary about the conversation rather than a durable fact.

    Local models sometimes distill a whole turn into a vague "we discussed X"
    or "last chat was about Y" entry; such entries are not facts about the
    user and would clutter long-term memory, so they are filtered out.
    """
    if not isinstance(content, str):
        return False
    text = content.casefold()
    has_time = any(marker in text for marker in _CONVERSATION_TIME_MARKERS)
    has_verb = any(marker in text for marker in _CONVERSATION_VERB_MARKERS)
    return has_time and has_verb


def extract_memory_proposals(
    text: str,
    *,
    limit: int = DEFAULT_PROPOSAL_LIMIT,
) -> tuple[str, tuple[MemoryProposal, ...]]:
    """Return (cleaned reply, proposals) for structured model output.

    Both tagged [memory_proposals] blocks and bare JSON literals emitted by
    local models are recognized. Malformed or unsupported entries are ignored
    individually; a block that cannot be parsed at all is removed without
    leaking raw model output.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    proposals: list[MemoryProposal] = []
    clean_text = text
    match = _MARKER_PATTERN.search(clean_text)
    if match is not None:
        clean_text = _remove_marker(clean_text, match)
        try:
            parsed = json.loads(match.group(1).strip())
        except (TypeError, ValueError):
            parsed = None
        if parsed is not None:
            proposals.extend(
                _parse_proposal_items(parsed, remaining_limit=limit)
            )
    if len(proposals) < limit:
        bare_clean, bare_proposals = _strip_bare_proposals(
            clean_text, limit=limit - len(proposals)
        )
        clean_text = bare_clean
        proposals.extend(bare_proposals)
    return clean_text, tuple(proposals[:limit])

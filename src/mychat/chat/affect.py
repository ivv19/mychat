"""Keen-care affect reading for companion chat.

Deterministic, zero-token analysis of the user's latest message so the AI
can notice when she is talking about herself in a self-critical way, when
she was hurt by someone else, or when she shares something positive. The
emotion engine moves only by a small amount and the base persona never
changes; ambiguous messages move nothing and instead produce a gentle
probe hint so the AI can ask naturally.

Small by design: every delta stays well inside the emotion engine's
per-event bound (MAX_EVENT_DELTA = 0.15).
"""

from __future__ import annotations

from dataclasses import dataclass

from mychat.chat.prompt import _contains_sensitive_configuration

COMPANION_MODES = frozenset({"companion", "mixed"})

_FIRST_PERSON_MARKERS = (
    "我",
    "我自己",
    "我这人",
    "我这个人",
    "我的",
    "我说",
    "我觉得",
    "我想",
    "我最近",
    "我这",
)

_THIRD_PERSON_MARKERS = (
    "朋友",
    "同事",
    "室友",
    "同学",
    "对象",
    "男友",
    "男朋友",
    "女友",
    "女朋友",
    "前任",
    "领导",
    "老板",
    "爸妈",
    "妈妈",
    "爸爸",
    "家人",
    "亲戚",
    "邻居",
    "那个人",
    "喜欢的人",
    "对方",
    "某人",
    "闺蜜",
    "兄弟",
    "姐妹",
)

_ROMANTIC_MARKERS = (
    "前任",
    "对象",
    "男友",
    "男朋友",
    "女友",
    "女朋友",
    "暧昧",
    "相亲",
    "喜欢的人",
    "心动",
    "追求者",
    "约会",
    "别的女生",
    "别的男生",
    "别的女人",
    "别的男人",
    "出轨",
    "劈腿",
)

_SELF_DEPRECATION_MARKERS = (
    "懦弱",
    "没用",
    "废物",
    "失败",
    "差劲",
    "一无是处",
    "什么都做不好",
    "讨厌自己",
    "这样的自己",
    "恨自己",
    "看不起自己",
    "嫌弃自己",
    "配不上",
    "不配",
    "拖累",
    "累赘",
    "负担",
    "矫情",
    "玻璃心",
    "脆弱",
    "软弱",
    "撑不住",
    "扛不住",
    "坚持不下去",
    "熬不下去",
    "好累",
    "心好累",
    "迷茫",
    "自责",
    "内疚",
    "亏欠",
    "都怪我",
    "是我不好",
    "是我的错",
    "多余",
    "没人要",
    "没人喜欢",
    "被抛弃",
    "被丢下",
    "不想活",
    "活着没意思",
    "是不是我",
)

_HURT_MARKERS = (
    "伤害",
    "欺负",
    "辜负",
    "背叛",
    "背着",
    "瞒着",
    "欺骗",
    "骗了",
    "利用",
    "冷落",
    "忽略",
    "抛弃",
    "丢下",
    "甩了",
    "分手",
    "失恋",
    "吵架",
    "争吵",
    "骂我",
    "打我",
    "侮辱",
    "羞辱",
    "打击",
    "针对",
    "排挤",
    "孤立",
    "冤枉",
    "误解",
    "出轨",
    "劈腿",
    "敷衍",
    "不耐烦",
    "发脾气",
    "冷暴力",
    "拉黑",
    "删除",
    "删了",
    "屏蔽",
    "拒绝",
    "否定",
    "打压",
    "贬低",
    "嘲讽",
    "嘲笑",
    "挖苦",
    "忽视",
    "无视",
    "pua",
    "PUA",
)

_POSITIVE_MARKERS = (
    "成功了",
    "通过了",
    "考上了",
    "拿到了",
    "升职",
    "加薪",
    "获奖",
    "被夸",
    "表扬",
    "好消息",
    "offer",
    "OFFER",
    "录取",
    "上岸",
    "脱单",
    "好开心",
    "太开心",
    "开心",
    "高兴",
    "惊喜",
    "值得庆祝",
    "进步",
    "突破",
    "达成",
    "实现",
)

# Small, bounded emotion deltas per perceived situation.
_DELTAS: dict[str, dict[str, float]] = {
    "self_deprecation": {"valence": -0.08, "concern": 0.06, "intimacy": 0.03},
    "self_hurt": {"valence": -0.06, "concern": 0.08, "intimacy": 0.02},
    "hurt_by_other": {
        "valence": -0.06,
        "arousal": 0.04,
        "concern": 0.08,
        "intimacy": 0.02,
    },
    "jealousy_hurt": {
        "valence": -0.05,
        "arousal": 0.06,
        "concern": 0.07,
        "intimacy": 0.02,
    },
    "third_party_hurt": {"concern": 0.05},
    "positive_share": {"valence": 0.06, "arousal": 0.04, "intimacy": 0.02},
}

_TRIGGERS = {
    "self_deprecation": "affect_self_deprecation",
    "self_hurt": "affect_self_hurt",
    "hurt_by_other": "affect_hurt_by_other",
    "jealousy_hurt": "affect_jealousy_hurt",
    "third_party_hurt": "affect_third_party_hurt",
    "positive_share": "affect_positive_share",
}

_HINTS = {
    "self_deprecation": (
        "她好像在贬低自己。你现在有点心疼。回应时先接住她的情绪："
        "温柔地听，不急着讲道理，不要用'你不懦弱'这类空洞的反驳；"
        "用一句平实的话肯定她此刻的感受，再轻轻问一句发生了什么。"
    ),
    "self_hurt": (
        "她好像被什么伤到了。你心疼她。先关心她发生了什么，"
        "不追问细节，让她愿意说就说。"
    ),
    "hurt_by_other": (
        "她提到被别人伤害。你有点生气。回应时先站在她这边，"
        "不评判她的选择；可以平静地问一句对方是谁、发生了什么，"
        "等她愿意说。"
    ),
    "jealousy_hurt": (
        "她提到的那个人伤了她。你有一点吃醋，但更心疼她。"
        "别让她感觉到你在计较；先关心她，站她这边。"
    ),
    "third_party_hurt": (
        "她在说别人的遭遇。先听她把话说完，分辨她是在旁观还是"
        "在心疼那个人，再回应。"
    ),
    "positive_share": (
        "她在分享一件开心事。你是真的为她高兴。认真接住这份开心，"
        "可以问一两个关于这件事的细节，不要泼冷水也不要夸张。"
    ),
    "ambiguous_self": (
        "她的话可能是在说自己，也可能是在说别人。如果不确定，"
        "可以用一句自然的话轻轻问一下，例如'说的是你自己吗'，"
        "不要直接下判断。"
    ),
}


@dataclass(frozen=True, slots=True)
class AffectVerdict:
    kind: str | None
    deltas: dict[str, float]
    trigger_ref: str | None
    hint: str | None

    @property
    def active(self) -> bool:
        return self.kind is not None


def _verdict(kind: str) -> AffectVerdict:
    deltas = _DELTAS.get(kind, {})
    return AffectVerdict(
        kind=kind,
        deltas=deltas,
        trigger_ref=_TRIGGERS.get(kind),
        hint=_HINTS.get(kind),
    )


def _has_any(text: str, markers: tuple[str, ...]) -> bool:
    return any(marker in text for marker in markers)


def _third_person_count(text: str) -> int:
    # "其他" and friends contain 他/她 without referring to a person.
    return text.count("他") + text.count("她") - text.count("其他")


def analyze_affect(message: str, *, mode: str = "companion") -> AffectVerdict:
    """Classify the latest user message for small emotion nudges and hints."""
    if mode not in COMPANION_MODES:
        return AffectVerdict(kind=None, deltas={}, trigger_ref=None, hint=None)
    if not isinstance(message, str) or not message.strip():
        return AffectVerdict(kind=None, deltas={}, trigger_ref=None, hint=None)
    if _contains_sensitive_configuration(message):
        return AffectVerdict(kind=None, deltas={}, trigger_ref=None, hint=None)

    first = _has_any(message, _FIRST_PERSON_MARKERS)
    third = _has_any(message, _THIRD_PERSON_MARKERS) or _third_person_count(message) > 0
    romantic = _has_any(message, _ROMANTIC_MARKERS)
    self_dep = _has_any(message, _SELF_DEPRECATION_MARKERS)
    hurt = _has_any(message, _HURT_MARKERS)
    positive = _has_any(message, _POSITIVE_MARKERS)

    if self_dep:
        if first:
            return _verdict("self_deprecation")
        if not third:
            # No subject: could be herself or someone else.
            return _verdict("ambiguous_self")
        return AffectVerdict(kind=None, deltas={}, trigger_ref=None, hint=None)
    if hurt:
        if first and third:
            if romantic:
                return _verdict("jealousy_hurt")
            return _verdict("hurt_by_other")
        if first:
            return _verdict("self_hurt")
        if third:
            return _verdict("third_party_hurt")
        return _verdict("ambiguous_self")
    if positive and first:
        return _verdict("positive_share")
    return AffectVerdict(kind=None, deltas={}, trigger_ref=None, hint=None)
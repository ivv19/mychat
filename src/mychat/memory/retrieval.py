"""Bounded lexical candidates with optional semantic reranking."""

import re
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import case, false, func, or_, select

from mychat.memory.heat import heat_tier
from mychat.memory.models import Memory

MAX_CANDIDATES = 128
MAX_SEMANTIC = 32
MAX_TERMS = 24
MAX_TERM_LENGTH = 64
MAX_PHRASE_LENGTH = 256
_WORDS = re.compile(r"[a-z0-9_]+|[^\W\d_a-z]+")
_PREFERENCE = re.compile("喜欢|偏好|爱好|偏爱|最爱|讨厌")
_GENERAL_QUESTION = re.compile("多少|怎么|为什么|什么|哪个|哪里|何时")
_COMMON = set(
    "what when which where who how why can do does did my you your are the is and to of a i me it "
    "我 你 他 她 它 的 了 吗 呢 我们 你们 他们 我的 你的 他的 她的 还记 记得 是什 什么 用户 "
    "知道 可以 现在 这个 那个 一个 怎么 哪个 时候 有没有 我喜 你喜 他喜 她喜 最喜".split()
)


def _words(text: str):
    for word in _WORDS.findall(text):
        if word.isascii() or len(word) <= 2:
            yield word
        else:
            for offset in range(len(word) - 1):
                yield word[offset : offset + 2]


@dataclass(frozen=True)
class RecallQuery:
    text: str
    terms: tuple[str, ...]

    @classmethod
    def parse(cls, normalized: str) -> "RecallQuery":
        text = normalized.strip(" \t?.!。，？！、")
        unique = dict.fromkeys(
            t for t in _words(text)
            if t not in _COMMON and len(t) <= MAX_TERM_LENGTH and not t.endswith(("是", "吗"))
        )
        if "喜欢" in unique and not re.fullmatch(r"(?:我|你|他|她)?(?:最)?喜欢(?:什么|哪些)?", text):
            del unique["喜欢"]
        # Preserve the beginning and end of a long message, where the question often sits.
        terms = tuple(unique)
        if len(terms) > MAX_TERMS:
            terms = terms[: MAX_TERMS // 2] + terms[-MAX_TERMS // 2 :]
        # Keep SQLite LIKE patterns bounded even for pasted documents.
        return cls(text if len(text) <= MAX_PHRASE_LENGTH else "", terms)

    def candidates(self, filters):
        # Rank in SQL before LIMIT so an exact match can surface even if very old.
        matches = [Memory.normalized_content.contains(term, autoescape=True) for term in self.terms]
        exact = Memory.normalized_content.contains(self.text, autoescape=True) if self.text else false()
        lexical = sum(case((match, 1), else_=0) for match in matches)
        if _PREFERENCE.search(self.text):
            # Let a preference survive the candidate cut even when many recent
            # activity logs share its only matching topic.
            lexical += case((Memory.kind == "preference", 1), else_=0)
        statement = select(Memory).where(*filters, or_(exact, *matches))
        if self.text:
            statement = statement.order_by(exact.desc())
        return statement.order_by(
            lexical.desc(),
            func.coalesce(Memory.last_recalled_at, Memory.valid_from, Memory.created_at).desc(),
            Memory.id,
        ).limit(MAX_CANDIDATES)

    def score(self, item: Memory, now: datetime, similarity: float, *, clear_lead: bool = False) -> float:
        return self.score_and_reason(item, now, similarity, clear_lead=clear_lead)[0]

    def score_and_reason(
        self, item: Memory, now: datetime, similarity: float, *, clear_lead: bool = False
    ) -> tuple[float, str | None]:
        terms = set(self.terms).intersection(_words(item.normalized_content))
        exact = bool(self.text) and self.text in item.normalized_content
        if exact and self.text.isascii():
            exact = bool(re.search(r"(?<![a-z0-9_])" + re.escape(self.text) + r"(?![a-z0-9_])", item.normalized_content))
        tier = heat_tier(item, now)
        cold = tier == "cold"
        matches_intent = item.kind == "preference" and bool(_PREFERENCE.search(self.text))
        evidence = len(terms) + int(matches_intent and bool(terms))
        coverage = min(1.0, evidence / len(self.terms))
        lexical = bool(terms)
        if cold:
            lexical = evidence >= 2 or any(t.isascii() and len(t) >= 3 for t in terms)
        # Shared background (weather, date, location) alone is weak evidence
        # that a general factual question needs personal context.
        if _GENERAL_QUESTION.search(self.text) and "我" not in self.text and coverage < 1 / 3:
            lexical = False
        semantic_floor = 0.60 if clear_lead else 0.75
        if not exact and not lexical and similarity < semantic_floor:
            return 0.0, None
        heat_bonus = {"hot": 0.08, "warm": 0.03, "cold": 0.0}[tier]
        # Avoid rewarding a weak thematic overlap twice.
        semantic = max(0.0, similarity) if similarity >= semantic_floor else 0.0
        reason = "lexical" if not semantic else ("hybrid" if exact or terms else "semantic")
        return (float(exact) + coverage + semantic) * (1.0 + heat_bonus), reason

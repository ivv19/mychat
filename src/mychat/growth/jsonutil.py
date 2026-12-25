"""Small, defensive JSON extraction for model-generated text."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_PATTERN = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```")


def extract_json_text(text: str) -> str:
    """Return the largest balanced JSON-looking substring of the model text."""
    if not isinstance(text, str):
        return ""
    fences = _FENCE_PATTERN.findall(text)
    if fences:
        return max(fences, key=len).strip()
    start = min(
        (pos for pos in (text.find("{"), text.find("[")) if pos != -1),
        default=-1,
    )
    if start == -1:
        return ""
    # Prefer the largest balanced fragment: when the model emits several JSON
    # literals (or appends prose after one), taking the span from the first
    # brace to the last brace would concatenate them and fail to parse. Walk
    # candidate end positions backward and return the first one that parses.
    for end in range(len(text) - 1, start, -1):
        if text[end] not in "}]":
            continue
        candidate = text[start : end + 1].strip()
        try:
            json.loads(candidate)
        except (TypeError, ValueError):
            continue
        return candidate
    return ""


def parse_json_object(text: str) -> dict[str, Any] | None:
    candidate = extract_json_text(text)
    if not candidate:
        return None
    try:
        parsed = json.loads(candidate)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_json_array(text: str) -> list[Any] | None:
    candidate = extract_json_text(text)
    if not candidate:
        return None
    try:
        parsed = json.loads(candidate)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, list) else None

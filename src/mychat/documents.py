"""Dependency-free text extraction for uploaded documents (PDF, DOCX, text).

PDF and DOCX are parsed with the standard library only: zlib for PDF content
streams, zipfile + XML for DOCX. No third-party packages are required, so
document reading works out of the box. Scanned/image-only PDFs have no text
layer; those need OCR (send a screenshot through the vision path instead).
"""

from __future__ import annotations

import io
import re
import zlib
import zipfile
from xml.etree import ElementTree

_TEXT_MIME_PREFIXES = ("text/", "application/json", "application/xml")


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _pdf_streams(data: bytes) -> list[bytes]:
    return [
        match.group(1)
        for match in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.DOTALL)
    ]


def _pdf_decode(stream: bytes) -> bytes:
    try:
        return zlib.decompress(stream)
    except zlib.error:
        pass
    # Some producers use an ASCII-hex filter; try to undo it when the whole
    # stream is hex text.
    if len(stream) % 2 == 0 and re.fullmatch(rb"[0-9a-fA-F\s<>]*", stream):
        try:
            return bytes.fromhex(stream.decode("ascii"))
        except ValueError:
            pass
    return stream


def _pdf_unescape(literal: str) -> str:
    body = literal[1:-1]
    out: list[str] = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in "()\\":
                out.append(nxt)
                i += 2
                continue
            if nxt in "01234567":
                j = i + 1
                while j < len(body) and j < i + 4 and body[j] in "01234567":
                    j += 1
                try:
                    out.append(chr(int(body[i + 1 : j], 8)))
                except ValueError:
                    out.append(nxt)
                i = j
                continue
            out.append(ch)
            i += 1
            continue
        if ch == "\\":
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _pdf_stream_text(decoded: bytes) -> str:
    try:
        content = decoded.decode("latin-1")
    except Exception:
        return ""
    parts: list[str] = []
    # (text) Tj — the common single-string show operator.
    for match in re.finditer(r"\((?:[^()\\]|\\.)*\)\s*Tj", content):
        literal = match.group(0)[: match.group(0).rfind(")") + 1]
        parts.append(_pdf_unescape(literal))
    # [ ... ] TJ — array show operator; pull each (string) out of the array.
    for match in re.finditer(r"\[[^\]]*\]\s*TJ", content):
        for literal in re.finditer(r"\((?:[^()\\]|\\.)*\)", match.group(0)):
            parts.append(_pdf_unescape(literal.group(0)))
    return "\n".join(part for part in parts if part.strip())


def _extract_pdf(data: bytes) -> str:
    chunks: list[str] = []
    for stream in _pdf_streams(data):
        text = _pdf_stream_text(_pdf_decode(stream))
        if text:
            chunks.append(text)
    return "\n".join(chunks)


def _localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _extract_docx(data: bytes) -> str:
    lines: list[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
            document = "word/document.xml"
            if document not in names:
                raise ValueError("not a .docx document")
            root = ElementTree.fromstring(archive.read(document))
            for paragraph in root.iter():
                if _localname(paragraph.tag) != "p":
                    continue
                texts = [
                    node.text or ""
                    for node in paragraph.iter()
                    if _localname(node.tag) == "t"
                ]
                line = "".join(texts).strip()
                if line:
                    lines.append(line)
    except Exception as exc:
        raise ValueError("无法解析 .docx 文件") from exc
    return "\n".join(lines)


def extract_text(
    *, data: bytes, name: str, mime_type: str, max_chars: int = 24_000
) -> str:
    """Extract plain text from an uploaded document, capped to max_chars."""
    lower = (name or "").lower()
    if mime_type == "application/pdf" or lower.endswith(".pdf"):
        text = _extract_pdf(data)
    elif mime_type.endswith("wordprocessingml") or lower.endswith(".docx"):
        text = _extract_docx(data)
    elif lower.endswith(".doc"):
        raise ValueError(".doc 旧格式暂不支持，请另存为 .docx 后再上传")
    elif mime_type.startswith(_TEXT_MIME_PREFIXES) or lower.endswith(
        (".txt", ".md", ".markdown", ".csv", ".log", ".py", ".js", ".ts")
    ):
        text = _decode_text(data)
    else:
        text = _decode_text(data)
    text = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    return text[:max_chars]

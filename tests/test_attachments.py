"""Tests for attachment handling: document extraction, vision parsing, schema."""

from __future__ import annotations

import io
import zlib
import zipfile
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from mychat.chat.schemas import AttachmentInput, ChatStreamInput
from mychat.documents import _extract_docx, _extract_pdf, extract_text
from mychat.vision import VisionProvider


def _make_docx() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "word/document.xml",
            '<?xml version="1.0"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:t>你好，世界</w:t></w:p>"
            "<w:p><w:t>第二行 42</w:t></w:p></w:body></w:document>",
        )
    return buffer.getvalue()


def _make_pdf() -> bytes:
    stream = b"BT /F1 24 Tf 72 720 Td (Hello PDF) Tj ET"
    compressed = zlib.compress(stream)
    return (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog >>\nendobj\n"
        b"4 0 obj\n<< /Length " + str(len(compressed)).encode() + b" "
        b"/Filter /FlateDecode >>\nstream\n"
        + compressed
        + b"\nendstream\nendobj\n%%EOF"
    )


def test_extract_docx_text() -> None:
    text = _extract_docx(_make_docx())
    assert "你好，世界" in text
    assert "第二行 42" in text


def test_extract_pdf_text() -> None:
    text = _extract_pdf(_make_pdf())
    assert "Hello PDF" in text


def test_extract_plain_text() -> None:
    text = extract_text(
        data="你好".encode("utf-8"), name="a.txt", mime_type="text/plain"
    )
    assert text == "你好"


def test_extract_text_caps_length() -> None:
    long = "字" * 5000
    text = extract_text(
        data=long.encode("utf-8"), name="a.txt", mime_type="text/plain", max_chars=1000
    )
    assert len(text) == 1000


def test_doc_legacy_rejected() -> None:
    with pytest.raises(ValueError):
        extract_text(data=b"x", name="old.doc", mime_type="application/msword")


def test_vision_extract_content_string() -> None:
    provider = VisionProvider(api_key="k", model="qwen-vl-plus")
    text = provider._extract_content(
        {"choices": [{"message": {"content": "一张截图"}}]}
    )
    assert text == "一张截图"


def test_vision_extract_content_list() -> None:
    provider = VisionProvider(api_key="k", model="qwen-vl-plus")
    text = provider._extract_content(
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "片段A"},
                            {"type": "text", "text": "片段B"},
                        ]
                    }
                }
            ]
        }
    )
    assert text == "片段A片段B"


def test_attachment_schema_requires_message_without_attachments() -> None:
    with pytest.raises(ValidationError):
        ChatStreamInput(
            message="", client_at=datetime.now(UTC), timezone="Asia/Shanghai"
        )


def test_attachment_schema_allows_empty_message_with_attachment() -> None:
    data = ChatStreamInput(
        message="",
        client_at=datetime.now(UTC),
        timezone="Asia/Shanghai",
        attachments=[
            AttachmentInput(
                name="a.png", mime_type="image/png", data_base64="aGVsbG8="
            )
        ],
    )
    assert data.attachments[0].name == "a.png"

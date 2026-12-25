"""Security inspection of the shipped PWA assets."""

from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / "src" / "mychat" / "web"

ASSETS = (
    "index.html",
    "app.js",
    "appearance.js",
    "voice.js",
    "styles.css",
    "manifest.webmanifest",
    "service-worker.js",
    "icon.svg",
    "symbols.svg",
)

FORBIDDEN_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{8,}"),
    re.compile(r"api[_-]?key", re.IGNORECASE),
    re.compile(r"\bBearer\b"),
    re.compile(r"Authorization"),
    re.compile(r"postgres", re.IGNORECASE),
    re.compile(r"MYCHAT_"),
    re.compile(r"database[_-]?url", re.IGNORECASE),
    re.compile(r"moonshot|deepseek\.com", re.IGNORECASE),
]


def _read(name: str) -> str:
    return (WEB / name).read_text(encoding="utf-8")


def test_every_asset_exists() -> None:
    for name in ASSETS:
        assert (WEB / name).is_file(), f"missing {name}"


def test_assets_contain_no_secret_or_provider_material() -> None:
    for name in ASSETS:
        if name == "service-worker.js":
            continue  # the worker legitimately names auth headers it must bypass
        text = _read(name)
        for pattern in FORBIDDEN_PATTERNS:
            assert not pattern.search(text), f"{name} matches {pattern.pattern}"


def test_no_external_network_references() -> None:
    for name in ("index.html", "app.js", "appearance.js", "voice.js", "styles.css", "manifest.webmanifest"):
        text = _read(name)
        assert "https://" not in text, name
        assert "http://" not in text, name


def test_service_worker_denies_api_and_auth_traffic() -> None:
    text = _read("service-worker.js")
    assert '"/v1/"' in text or "'/v1/'" in text
    assert '"/health/"' in text or "'/health/'" in text
    assert "Authorization" in text
    assert "Cookie" in text
    match = re.search(r"const SHELL_ASSETS = (\[.*?\]);", text, re.DOTALL)
    assert match is not None, "SHELL_ASSETS constant not found"
    assert "/v1/" not in match.group(1)


def test_api_fetch_is_same_origin_v1_only() -> None:
    text = _read("app.js")
    assert "apiFetch" in text
    assert "startsWith('/v1/')" in text
    assert not re.search(r"apiFetch\(\s*['\"]https?", text)
    assert "AbortController" in text
    assert "localStorage" not in text
    assert "sessionStorage" not in text


def test_no_node_or_build_dependency() -> None:
    assert not (WEB / "package.json").exists()
    assert not (WEB / "node_modules").exists()
    text = _read("app.js")
    assert "require(" not in text
    assert "import " not in text
    assert "fetch('" not in text and 'fetch("' not in text


def test_mutation_controls_prevent_double_submit() -> None:
    text = _read("app.js")
    assert ".disabled" in text
    assert "disabled = true" in text or "disabled=true" in text

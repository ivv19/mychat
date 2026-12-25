"""Manifest, icon, and installability checks for the PWA shell."""

from __future__ import annotations

import json
import re
from pathlib import Path
from xml.etree import ElementTree

WEB = Path(__file__).resolve().parents[2] / "src" / "mychat" / "web"


def test_manifest_is_valid_and_installable() -> None:
    manifest = json.loads((WEB / "manifest.webmanifest").read_text(encoding="utf-8"))
    assert manifest["name"]
    assert manifest["short_name"]
    assert manifest["start_url"] == "/"
    assert manifest["display"] == "standalone"
    assert manifest["background_color"]
    assert manifest["theme_color"]
    assert manifest["lang"]
    icons = manifest["icons"]
    assert any(
        icon["src"] == "/icon.svg"
        and icon["type"] == "image/svg+xml"
        and icon["sizes"] == "any"
        for icon in icons
    )
    for icon in icons:
        assert icon["src"].startswith("/")
        assert "http" not in icon["src"]


def test_icon_is_well_formed_svg() -> None:
    raw = (WEB / "icon.svg").read_text(encoding="utf-8")
    assert 'xmlns="http://www.w3.org/2000/svg"' in raw
    root = ElementTree.parse(WEB / "icon.svg").getroot()
    assert root.tag.endswith("svg")
    assert root.attrib.get("viewBox") or (
        root.attrib.get("width") and root.attrib.get("height")
    )


def test_local_symbols_cover_ui_icons() -> None:
    root = ElementTree.parse(WEB / "symbols.svg").getroot()
    symbols = root.findall("{http://www.w3.org/2000/svg}symbol")
    ids = {symbol.attrib["id"] for symbol in symbols}
    assert len(ids) == len(symbols)
    assert {"book-open", "mic", "arrow-up", "settings-2", "brain"} <= ids
    assert all(symbol.attrib.get("viewBox") and len(symbol) for symbol in symbols)
    for asset in ("index.html", "app.js"):
        text = (WEB / asset).read_text(encoding="utf-8")
        assert set(re.findall(r"/symbols\.svg#([\w-]+)", text)) <= ids


def test_index_references_manifest_sw_and_assets() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert 'rel="manifest"' in html and "/manifest.webmanifest" in html
    assert 'rel="icon"' in html and "/icon.svg" in html
    assert "/app.js" in html and "/styles.css" in html
    assert re.search(r'<script defer src="/voice\.js[^"]*"></script>', html)
    assert "navigator.serviceWorker.register('/service-worker.js')" in html


def test_manifest_and_html_use_the_same_theme_color() -> None:
    manifest = json.loads((WEB / "manifest.webmanifest").read_text(encoding="utf-8"))
    html = (WEB / "index.html").read_text(encoding="utf-8")
    color = re.search(r'<meta name="theme-color" content="([^"]+)">', html)
    assert color and color.group(1) == manifest["theme_color"]


def test_service_worker_registration_is_guarded() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert "'serviceWorker' in navigator" in html or '"serviceWorker" in navigator' in html

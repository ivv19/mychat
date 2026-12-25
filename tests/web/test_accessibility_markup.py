"""Accessibility and keyboard-navigation checks for the PWA shell."""

from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / "src" / "mychat" / "web"
DRAWER_TABS = ("memories", "persona", "events", "tools", "proactive", "usage", "knowledge")


def test_semantic_navigation_and_drawer_tabs() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert "<nav" in html
    assert "aria-label=" in html
    tab_buttons = re.findall(r'role="tab"[^>]*>', html)
    assert len(tab_buttons) == len(DRAWER_TABS) == 7
    for tab in DRAWER_TABS:
        assert f'id="tab-{tab}"' in html
        assert f'aria-controls="panel-{tab}"' in html
        assert f'aria-labelledby="tab-{tab}"' in html
    # Chat stays the always-visible main page; the rest lives in settings.
    assert 'id="panel-chat"' in html
    assert 'id="settings-toggle"' in html
    assert 'id="settings-drawer"' in html
    assert 'id="settings-close"' in html
    assert 'aria-controls="settings-drawer"' in html
    assert re.search(r'<aside[^>]+id="settings-drawer"[^>]+role="dialog"[^>]+aria-modal="true"', html)


def test_tabpanels_are_sections_with_labelledby() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    panels = re.findall(r'<section[^>]*role="tabpanel"[^>]*>', html)
    assert len(panels) == 8
    for panel in panels:
        match = re.search(r'aria-labelledby="([^"]+)"', panel)
        assert match is not None
        target = match.group(1)
        assert target in html, f"panel label target #{target} is missing"


def test_every_form_control_has_a_label() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    controls = list(re.finditer(r'<(input|textarea|select)\b[^>]*id="([^"]+)"[^>]*>', html))
    assert controls, "no form controls found"
    for control in controls:
        tag, control_id = control.groups()
        label = re.search(rf'<label[^>]*for="{re.escape(control_id)}"', html)
        aria_label = re.search(r'\baria-label="[^"]*\S[^"]*"', control.group())
        assert label or aria_label, f"{tag}#{control_id} lacks a label"


def test_aria_live_regions_exist() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert re.search(r'aria-live="polite"', html)


def test_voice_controls_have_accessible_initial_state() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    microphone = re.search(r'<button[^>]*id="voice-input"[^>]*>', html)
    playback = re.search(r'<button[^>]*id="voice-playback"[^>]*>', html)
    status = re.search(r'<p[^>]*id="voice-status"[^>]*>', html)
    assert microphone and 'aria-describedby="voice-status"' in microphone.group()
    assert playback and 'aria-pressed="false"' in playback.group()
    assert "hidden" in microphone.group() and "hidden" in playback.group()
    assert status and 'role="status"' in status.group() and 'aria-live="polite"' in status.group()


def test_keyboard_tab_navigation_hooks() -> None:
    js = (WEB / "app.js").read_text(encoding="utf-8")
    for key in ("ArrowUp", "ArrowDown", "Home", "End"):
        assert key in js
    assert "keydown" in js
    assert "Escape" in js


def test_visible_focus_and_reduced_motion() -> None:
    css = (WEB / "styles.css").read_text(encoding="utf-8")
    assert ":focus-visible" in css
    assert "prefers-reduced-motion" in css
    assert "outline" in css

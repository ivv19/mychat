"""Behavioral service-worker policy tests run with a mocked worker context."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(
    NODE is None, reason="node executable is required for service worker tests"
)

SW_JS = (
    Path(__file__).resolve().parents[2] / "src" / "mychat" / "web" / "service-worker.js"
)
CURRENT_CACHE = "mychat-shell-v7"

HARNESS = r"""
const fs = require('fs');
const swPath = process.argv[2];
const scenario = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));

const listeners = {};
const store = new Map();
const fetchLog = [];

function resolveUrl(input) {
  if (typeof input === 'string') {
    return new URL(input, 'http://test/').href;
  }
  return input.url;
}

for (const [name, urls] of Object.entries(scenario.seed || {})) {
  store.set(name, new Map(urls.map((url) => [
    new URL(url, 'http://test/').href,
    { ok: true, status: 200, body: 'cached body' },
  ])));
}

async function doFetch(input) {
  const url = resolveUrl(input);
  fetchLog.push(url);
  if (scenario.fetchFail && scenario.fetchFail.includes(url)) {
    throw new Error('network offline');
  }
  const spec = (scenario.fetchResults && scenario.fetchResults[url]) || {};
  return {
    ok: spec.ok !== false,
    status: spec.status !== undefined ? spec.status : 200,
    body: spec.body !== undefined ? spec.body : 'network body',
    clone: function () { return this; },
  };
}

global.self = {
  addEventListener: (type, fn) => { listeners[type] = fn; },
  clients: { claim: async () => {} },
  skipWaiting: () => {},
};
global.caches = {
  open: async (name) => {
    if (!store.has(name)) store.set(name, new Map());
    const map = store.get(name);
    return {
      addAll: async (urls) => {
        for (const url of urls) {
          const response = await doFetch(url);
          map.set(new URL(url, 'http://test/').href, response);
        }
      },
      put: async (request, response) => {
        map.set(resolveUrl(request), response);
      },
      match: async (request) => map.get(resolveUrl(request)),
      delete: async (request) => map.delete(resolveUrl(request)),
      keys: async () => Array.from(map.keys()),
    };
  },
  keys: async () => Array.from(store.keys()),
  delete: async (name) => store.delete(name),
};
global.fetch = doFetch;

require(swPath);

async function readBody(response) {
  if (!response) return null;
  if (typeof response.body === 'string') return response.body;
  if (response.body && typeof response.body.getReader === 'function') {
    const reader = response.body.getReader();
    const chunks = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(Buffer.from(value).toString('utf8'));
    }
    return chunks.join('');
  }
  return null;
}

async function serializeResponse(response) {
  if (!response) {
    return { status: null, body: null, headers: {} };
  }
  const headers = response.headers
    ? Object.fromEntries(response.headers.entries())
    : {};
  return { status: response.status, body: await readBody(response), headers };
}

async function main() {
  const result = {};
  if (scenario.install) {
    let wait = null;
    listeners.install({ waitUntil: (promise) => { wait = promise; } });
    await wait;
    result.installFetches = fetchLog.slice();
  }
  if (scenario.activate) {
    let wait = null;
    listeners.activate({ waitUntil: (promise) => { wait = promise; } });
    await wait;
  }
  result.fetchResults = [];
  for (const spec of scenario.fetchEvents || []) {
    const request = {
      url: spec.url,
      method: spec.method || 'GET',
      mode: spec.mode || 'no-cors',
      headers: { has: (name) => (spec.headers || []).includes(name) },
    };
    let respond = null;
    listeners.fetch({
      request,
      respondWith: (promise) => { respond = promise; },
      waitUntil: () => {},
    });
    try {
      const response = await respond;
      result.fetchResults.push({ served: true, ...(await serializeResponse(response)) });
    } catch (error) {
      result.fetchResults.push({ served: false, error: String(error) });
    }
  }
  result.cacheNames = Array.from(store.keys()).sort();
  result.cachedUrls = {};
  for (const [name, map] of store) {
    result.cachedUrls[name] = Array.from(map.keys()).sort();
  }
  result.fetchLog = fetchLog.slice();
  process.stdout.write(JSON.stringify(result));
}

main().catch((error) => {
  process.stderr.write(String(error));
  process.exit(1);
});
"""


@pytest.fixture(scope="module")
def sw_run(tmp_path_factory: pytest.TempPathFactory):
    tmp = tmp_path_factory.mktemp("sw-harness")
    harness = tmp / "harness.cjs"
    harness.write_text(HARNESS, encoding="utf-8")

    def _run(scenario: dict[str, object]) -> dict[str, object]:
        scenario_file = tmp / "scenario.json"
        scenario_file.write_text(json.dumps(scenario), encoding="utf-8")
        completed = subprocess.run(
            [NODE, str(harness), str(SW_JS), str(scenario_file)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)

    return _run


def test_install_precaches_only_shell_assets(sw_run) -> None:
    result = sw_run({"install": True})
    assert result["installFetches"] == [
        "http://test/",
        "http://test/app.js",
        "http://test/appearance.js",
        "http://test/voice.js",
        "http://test/voice-recorder.js",
        "http://test/styles.css",
        "http://test/manifest.webmanifest",
        "http://test/icon.svg",
        "http://test/symbols.svg",
        "http://test/portraits.png",
        "http://test/dream-room.png",
        "http://test/rain-window.png",
    ]
    assert set(result["cachedUrls"][CURRENT_CACHE]) == set(result["installFetches"])
    assert not any("/v1/" in url for url in result["installFetches"])


def test_activate_removes_old_shell_caches_only(sw_run) -> None:
    result = sw_run(
        {
            "activate": True,
            "seed": {
                "mychat-shell-v1": ["http://test/app.js"],
                "mychat-shell-v2": ["http://test/"],
                CURRENT_CACHE: ["http://test/"],
                "other-app-v1": ["http://test/x.js"],
            },
        }
    )
    assert "mychat-shell-v1" not in result["cacheNames"]
    assert "mychat-shell-v2" not in result["cacheNames"]
    assert CURRENT_CACHE in result["cacheNames"]
    assert "other-app-v1" in result["cacheNames"]


def test_shell_get_is_network_first_after_install(sw_run) -> None:
    result = sw_run(
        {
            "install": True,
            "fetchEvents": [{"url": "http://test/app.js", "mode": "no-cors"}],
        }
    )
    assert result["fetchResults"][0]["served"] is True
    assert result["fetchResults"][0]["body"] == "network body"
    # Network-first: the asset is re-fetched and refreshes the cache.
    assert result["fetchLog"].count("http://test/app.js") == 2
    assert "http://test/app.js" in result["cachedUrls"][CURRENT_CACHE]


def test_uncached_shell_get_fetches_then_caches_success(sw_run) -> None:
    result = sw_run(
        {
            "fetchEvents": [{"url": "http://test/app.js", "mode": "no-cors"}],
        }
    )
    assert result["fetchResults"][0]["served"] is True
    assert "http://test/app.js" in result["fetchLog"]
    assert "http://test/app.js" in result["cachedUrls"][CURRENT_CACHE]


def test_error_response_is_never_cached(sw_run) -> None:
    result = sw_run(
        {
            "fetchResults": {"http://test/app.js": {"ok": False, "status": 500}},
            "fetchEvents": [{"url": "http://test/app.js", "mode": "no-cors"}],
        }
    )
    assert result["fetchResults"][0]["status"] == 500
    assert "http://test/app.js" not in result["cachedUrls"].get(CURRENT_CACHE, [])


def test_api_get_is_network_only_and_never_cached(sw_run) -> None:
    result = sw_run(
        {
            "install": True,
            "fetchEvents": [{"url": "http://test/v1/tools", "mode": "no-cors"}],
        }
    )
    assert result["fetchResults"][0]["served"] is True
    assert result["fetchResults"][0]["body"] == "network body"
    assert "http://test/v1/tools" in result["fetchLog"]
    assert "http://test/v1/tools" not in result["cachedUrls"][CURRENT_CACHE]


def test_post_is_network_only_even_for_shell_path(sw_run) -> None:
    result = sw_run(
        {
            "install": True,
            "fetchEvents": [
                {"url": "http://test/app.js", "method": "POST", "mode": "no-cors"}
            ],
        }
    )
    assert result["fetchResults"][0]["body"] == "network body"
    assert "http://test/app.js" in result["fetchLog"]


def test_authorization_bearing_get_is_network_only(sw_run) -> None:
    result = sw_run(
        {
            "install": True,
            "fetchEvents": [
                {
                    "url": "http://test/app.js",
                    "mode": "no-cors",
                    "headers": ["Authorization"],
                }
            ],
        }
    )
    assert result["fetchResults"][0]["body"] == "network body"
    assert "http://test/app.js" in result["fetchLog"]


def test_health_is_network_only(sw_run) -> None:
    result = sw_run(
        {
            "fetchEvents": [{"url": "http://test/health/live", "mode": "no-cors"}],
        }
    )
    assert "http://test/health/live" in result["fetchLog"]
    assert "http://test/health/live" not in result["cachedUrls"].get(CURRENT_CACHE, [])


def test_unknown_static_get_is_network_only_not_cached(sw_run) -> None:
    result = sw_run(
        {
            "fetchEvents": [{"url": "http://test/other.png", "mode": "no-cors"}],
        }
    )
    assert result["fetchResults"][0]["served"] is True
    assert "http://test/other.png" in result["fetchLog"]
    assert "http://test/other.png" not in result["cachedUrls"].get(CURRENT_CACHE, [])


@pytest.mark.parametrize("asset", ["app.js", "symbols.svg", "portraits.png", "dream-room.png"])
def test_offline_shell_asset_serves_cached_fallback(sw_run, asset) -> None:
    url = f"http://test/{asset}"
    result = sw_run(
        {
            "seed": {CURRENT_CACHE: [url]},
            "fetchFail": [url],
            "fetchEvents": [{"url": url, "mode": "no-cors"}],
        }
    )
    assert result["fetchResults"][0]["served"] is True
    assert result["fetchResults"][0]["body"] == "cached body"


def test_navigation_network_first_then_cached_index_fallback(sw_run) -> None:
    result = sw_run(
        {
            "install": True,
            "fetchEvents": [
                {"url": "http://test/any/route", "mode": "navigate"},
                {"url": "http://test/any/route", "mode": "navigate"},
            ],
            "fetchFail": ["http://test/any/route"],
        }
    )
    first, second = result["fetchResults"]
    assert first["served"] is True and first["body"] == "network body"
    assert second["served"] is True and second["body"] == "network body"
    assert second["headers"].get("x-mychat-offline") == "1"
    # The failed attempt hits the network once, then serves the cached shell.
    assert result["fetchLog"].count("http://test/any/route") == 2


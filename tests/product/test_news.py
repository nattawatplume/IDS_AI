"""News tags (ROADMAP 3.2): off without a token, parsing, cache, rate guard, failures, token safety.

Every CryptoPanic call goes to an `httpx.MockTransport`; nothing reaches the network.
"""

import asyncio
import json
import logging
import shutil
import subprocess
import time
import urllib.parse

import httpx
import pytest
from starlette.testclient import TestClient

from idsai.config import load_settings
from idsai.data.store import Store
from idsai.product import news
from idsai.product.api import AppState, create_app
from idsai.product.api.app import WEB_DIR
from idsai.product.news import NewsService, currency_of, parse_posts
from idsai.product.notify import telegram as tg

TOKEN = "fake-cryptopanic-token-0123456789"
SYM = "PEPEUSDT"

POST = {
    "id": 1,
    "title": "PEPE  listed on a new venue",
    "published_at": "2026-12-01T10:00:00Z",
    "url": "https://cryptopanic.com/news/1/pepe-listed",
    "source": {"title": "Some Desk", "domain": "somedesk.example"},
}


def body(*posts):
    return {"next": None, "previous": None, "results": list(posts)}


class Fake:
    """A scripted CryptoPanic: answers in turn (the last repeats); an Exception is raised."""

    def __init__(self, *answers):
        self.answers = list(answers) or [(200, body(POST))]
        self.urls: list[httpx.URL] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.urls.append(request.url)
        a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(a, Exception):
            raise a
        status, payload = a
        return httpx.Response(status, json=payload)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def make():
    made = []

    def _make(fake=None):
        fake = fake or Fake()
        clock = Clock()
        svc = NewsService(TOKEN, transport=httpx.MockTransport(fake), clock=clock)
        made.append(svc)
        return svc, fake, clock

    yield _make
    for svc in made:
        for f in svc._filters:
            tg.remove_redaction(f)


def run(coro):
    return asyncio.run(coro)


# ---- symbol -> currency ----


@pytest.mark.parametrize(
    ("symbol", "cur"),
    [
        ("PEPEUSDT", "PEPE"),
        ("BTCUSDT", "BTC"),
        ("DOGEUSDT", "DOGE"),
        ("ETHBTC", "ETH"),
        ("SOLFDUSD", "SOL"),
        ("XRPUSDC", "XRP"),
        ("1000PEPEUSDT", "PEPE"),
        ("pepeusdt", "PEPE"),
        ("USDT", None),
        ("BTC", None),
        ("", None),
        ("PE-PEUSDT", None),
        ("NOQUOTE", None),
    ],
)
def test_symbol_to_currency(symbol, cur):
    assert currency_of(symbol) == cur


# ---- parsing ----


def test_parse_keeps_title_source_time_and_link():
    items = parse_posts(body(POST))
    assert items == [
        {
            "title": "PEPE listed on a new venue",
            "source": "Some Desk",
            "published_us": 1_796_119_200_000_000,
            "url": "https://cryptopanic.com/news/1/pepe-listed",
        }
    ]


def test_parse_is_defensive():
    posts = [
        {"title": "older", "published_at": "2026-12-01T09:00:00+00:00", "domain": "a.example"},
        {"title": "newer", "published_at": "2026-12-01T11:00:00Z", "url": "javascript:alert(1)"},
        {"title": "", "url": "https://x.example"},  # no title: skipped
        {"published_at": "2026-12-01T11:00:00Z"},
        "not a post",
        {"title": "bad time", "published_at": "yesterday", "original_url": "https://o.example/a"},
        *({"title": f"t{i}", "published_at": "2026-11-01T00:00:00Z"} for i in range(9)),
    ]
    items = parse_posts(body(*posts))
    assert len(items) == news.MAX_ITEMS
    assert [n["title"] for n in items[:2]] == ["newer", "older"]  # newest first
    assert items[0]["url"] is None  # only http(s) links are kept
    assert items[1]["source"] == "a.example"
    assert parse_posts(body(*posts), limit=50)[-1] == {
        "title": "bad time",
        "source": None,
        "published_us": None,
        "url": "https://o.example/a",
    }
    for bad in (None, [], {"results": "x"}, {"nope": 1}):
        assert parse_posts(bad) == []
    assert len(parse_posts(body({"title": "x" * 1000}))[0]["title"]) == news.TITLE_MAX


# ---- service ----


def test_off_without_the_token(monkeypatch):
    monkeypatch.delenv(news.TOKEN_ENV, raising=False)
    assert NewsService.from_env() is None
    assert NewsService.from_env({news.TOKEN_ENV: "  "}) is None
    svc = NewsService.from_env({news.TOKEN_ENV: TOKEN})
    assert isinstance(svc, NewsService)
    for f in svc._filters:
        tg.remove_redaction(f)


def test_fetch_params_and_cache_hit(make):
    svc, fake, clock = make()
    first = run(svc.headlines(SYM))
    assert [n["title"] for n in first] == ["PEPE listed on a new venue"]
    url = fake.urls[0]
    assert str(url).startswith(news.API_URL)
    assert url.params["currencies"] == "PEPE" and url.params["public"] == "true"
    assert url.params["auth_token"] == TOKEN
    clock.t += news.CACHE_TTL_S - 1
    assert run(svc.headlines(SYM)) == first
    assert len(fake.urls) == 1  # served from the cache
    clock.t += 2
    run(svc.headlines(SYM))
    assert len(fake.urls) == 2  # expired: fetched again


def test_unknown_symbol_makes_no_request(make):
    svc, fake, _ = make()
    assert run(svc.headlines("USDT")) == []
    assert fake.urls == []


@pytest.mark.parametrize(
    "answer",
    [
        httpx.ConnectTimeout("timed out"),
        httpx.ReadTimeout("timed out"),
        httpx.ConnectError("refused"),
        (500, {"error": "x"}),
        (401, {"status": "Incomplete", "info": "Token not found"}),
        (200, ["not", "a", "dict"]),
    ],
)
def test_failure_gives_an_empty_list(make, answer):
    svc, fake, clock = make(Fake(answer))
    assert run(svc.headlines(SYM)) == []
    clock.t += news.MIN_GAP_S
    assert run(svc.headlines(SYM)) == []
    assert len(fake.urls) == 1  # a failure is cached for a while too
    clock.t += news.FAIL_TTL_S
    run(svc.headlines(SYM))
    assert len(fake.urls) == 2


def test_failure_keeps_the_last_good_answer(make):
    svc, fake, clock = make(Fake((200, body(POST)), (500, {})))
    good = run(svc.headlines(SYM))
    clock.t += news.CACHE_TTL_S + 1
    assert run(svc.headlines(SYM)) == good
    assert len(fake.urls) == 2


def test_global_rate_guard(make):
    svc, fake, clock = make()
    run(svc.headlines("PEPEUSDT"))
    assert run(svc.headlines("DOGEUSDT")) == []  # within MIN_GAP_S of the last fetch
    assert len(fake.urls) == 1
    for i in range(news.MAX_PER_HOUR + 5):
        clock.t += news.MIN_GAP_S
        run(svc.headlines(f"C{i}XUSDT"))
    assert len(fake.urls) == news.MAX_PER_HOUR
    clock.t += 3600
    run(svc.headlines("ZZZUSDT"))
    assert len(fake.urls) == news.MAX_PER_HOUR + 1


def test_429_pauses_fetching(make):
    svc, fake, clock = make(Fake((429, {}), (200, body(POST))))
    assert run(svc.headlines(SYM)) == []
    clock.t += news.FAIL_TTL_S + 1
    assert run(svc.headlines("DOGEUSDT")) == []
    assert len(fake.urls) == 1
    clock.t += news.BACKOFF_S
    assert run(svc.headlines("DOGEUSDT")) != []


def test_timeout_is_short():
    assert news.TIMEOUT_S <= 5


def test_token_never_in_logs_or_errors(make, caplog):
    caplog.set_level(logging.DEBUG)
    leak = httpx.ConnectError(f"boom {news.API_URL}?auth_token={TOKEN}")
    for answer in (leak, (500, {}), (200, body(POST))):
        svc, _, _ = make(Fake(answer))
        run(svc.headlines(SYM))
    assert "HTTP Request" in caplog.text  # httpx did log the requests ...
    assert TOKEN not in caplog.text  # ... without the token
    assert "<redacted>" in caplog.text
    assert "news: fetch for PEPE failed" in caplog.text


def test_url_encoded_token_is_redacted(caplog):
    token = "tok/with+chars=0123456789"
    svc = NewsService(token, transport=httpx.MockTransport(Fake()), clock=Clock())
    try:
        caplog.set_level(logging.DEBUG)
        run(svc.headlines(SYM))
        encoded = urllib.parse.quote(token, safe="")
        assert "HTTP Request" in caplog.text
        assert token not in caplog.text and encoded not in caplog.text
    finally:
        for f in svc._filters:
            tg.remove_redaction(f)


def test_headlines_returns_a_copy_of_the_cache(make):
    svc, fake, _ = make()
    first = run(svc.headlines(SYM))
    first.clear()
    assert run(svc.headlines(SYM)) == parse_posts(body(POST))
    assert len(fake.urls) == 1


def test_a_slow_server_is_cut_at_the_total_timeout(make, monkeypatch, caplog):
    class Slow(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            await asyncio.sleep(5)  # trickles: no single httpx phase would time out
            return httpx.Response(200, json=body(POST))

    monkeypatch.setattr(news, "TIMEOUT_S", 0.1)
    svc, _, _ = make()
    svc._transport = Slow()
    t0 = time.monotonic()
    assert run(svc.headlines(SYM)) == []
    assert time.monotonic() - t0 < 2
    assert "news: fetch for PEPE failed (TimeoutError)" in caplog.text
    assert TOKEN not in caplog.text


def test_unexpected_error_is_contained(make, monkeypatch, caplog):
    svc, _, _ = make()

    async def broken(cur):
        raise RuntimeError(f"secret {TOKEN}")

    monkeypatch.setattr(svc, "_fetch", broken)
    assert run(svc.headlines(SYM)) == []
    assert TOKEN not in caplog.text


# ---- API ----


@pytest.fixture
def state(tmp_path):
    cfg = load_settings(
        overrides={"paths": {"data_dir": str(tmp_path / "d"), "app_db": str(tmp_path / "a.db")}}
    )
    store = Store(cfg.paths.data_dir, cfg.paths.app_db)
    yield AppState(cfg, store, "replay", None, None, symbols=[SYM, "TESTBTC"])
    store.close()


def test_api_when_off(state):
    with TestClient(create_app(state)) as c:
        r = c.get(f"/api/symbols/{SYM}/news")
        assert r.status_code == 200
        assert r.json() == {"enabled": False, "currency": None, "items": []}
        assert c.get("/api/symbols/NOPE/news").status_code == 404


def test_api_when_on(state, make):
    svc, fake, _ = make()
    state.news = svc
    with TestClient(create_app(state)) as c:
        r = c.get(f"/api/symbols/{SYM}/news")
        assert r.status_code == 200
        out = r.json()
        assert out["enabled"] is True and out["currency"] == "PEPE"
        assert out["items"] == parse_posts(body(POST))
        assert set(out["items"][0]) == {"title", "source", "published_us", "url"}
        assert TOKEN not in r.text


def test_api_when_on_and_the_fetch_fails(state, make):
    svc, _, _ = make(Fake(httpx.ReadTimeout("slow")))
    state.news = svc
    with TestClient(create_app(state)) as c:
        out = c.get(f"/api/symbols/{SYM}/news").json()
        assert out == {"enabled": True, "currency": "PEPE", "items": []}


def test_api_unknown_symbol_when_on(state, make):
    svc, fake, _ = make()
    state.news = svc
    with TestClient(create_app(state)) as c:
        assert c.get("/api/symbols/NOPE/news").status_code == 404
    assert fake.urls == []


def test_api_needs_a_session_when_auth_is_on(tmp_path, make):
    cfg = load_settings(
        overrides={
            "paths": {"data_dir": str(tmp_path / "d"), "app_db": str(tmp_path / "a.db")},
            "auth": {"enabled": True},
        }
    )
    store = Store(cfg.paths.data_dir, cfg.paths.app_db)
    try:
        svc, fake, _ = make()
        st = AppState(cfg, store, "replay", None, None, symbols=[SYM], auth_enabled=True)
        st.news = svc
        with TestClient(create_app(st)) as c:
            r = c.get(f"/api/symbols/{SYM}/news")
            assert r.status_code == 401
            assert TOKEN not in r.text
        assert fake.urls == []
    finally:
        store.close()


# ---- web: titles are text, links are http(s) only ----

NEWS_JS = r"""
const assert = require("assert");
globalThis.matchMedia = () => ({ matches: true });
const m = require(process.argv[2]); // before `document` exists, so the dashboard does not boot
class Node {}
class Text extends Node {
  constructor(t) { super(); this.textContent = String(t); this.childNodes = []; }
}
class Elem extends Node {
  constructor(tag) {
    super();
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.childNodes = [];
    this.className = "";
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  appendChild(c) { this.childNodes.push(c); return c; }
  addEventListener() {}
  querySelector() { return null; }
  get textContent() { return this.childNodes.map((c) => c.textContent).join(""); }
}
globalThis.Node = Node;
globalThis.document = {
  createElement: (t) => new Elem(t),
  createTextNode: (t) => new Text(t),
  querySelectorAll: () => [],
  getElementById: () => null,
  addEventListener: () => {},
};
const walk = (n, out = []) => {
  out.push(n);
  (n.childNodes || []).forEach((c) => walk(c, out));
  return out;
};
const now = Date.UTC(2026, 11, 1, 12, 0, 0);
const evil = "<img src=x onerror=alert(1)>";
const res = { enabled: true, items: [
  { title: evil, source: "<b>src</b>", published_us: (now - 300000) * 1000,
    url: "https://ok.example/a" },
  { title: "js link", source: null, published_us: null, url: "javascript:alert(1)" },
] };
const card = m.newsCard(res, now);
const all = walk(card);
const anchors = all.filter((n) => n.tagName === "A");
assert.strictEqual(anchors.length, 1);
assert.strictEqual(anchors[0].attrs.href, "https://ok.example/a");
assert.strictEqual(anchors[0].attrs.target, "_blank");
assert.strictEqual(anchors[0].attrs.rel, "noopener noreferrer");
assert.strictEqual(anchors[0].textContent, evil); // a text node, never markup
assert.ok(!all.some((n) => n.tagName === "IMG" || n.tagName === "B"));
assert.ok(card.textContent.includes("5 นาทีที่แล้ว"));
assert.ok(card.textContent.includes("ข่าวล่าสุดของเหรียญนี้"));
assert.ok(card.textContent.includes("ข้อมูลนี้ไม่ใช่คำแนะนำการลงทุน"));
assert.ok(card.textContent.includes("ไม่ใช่เหตุผลของการเตือน"));
assert.strictEqual(m.newsCard({ enabled: false, items: [] }, now), null);
assert.strictEqual(m.newsCard({ enabled: true, items: [] }, now), null);
assert.strictEqual(m.newsCard(null, now), null);
assert.strictEqual(m.relTimeTh((now - 3 * 3600 * 1000) * 1000, now), "3 ชั่วโมงที่แล้ว");
assert.strictEqual(m.relTimeTh((now - 2 * 86400 * 1000) * 1000, now), "2 วันที่แล้ว");
assert.strictEqual(m.relTimeTh((now - 10 * 1000) * 1000, now), "เมื่อสักครู่");
assert.strictEqual(m.relTimeTh(null, now), "");
console.log("ok");
"""


def test_news_card_escapes_titles_and_links(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "news.js"
    script.write_text(NEWS_JS, encoding="utf-8")
    r = subprocess.run(
        [node, str(script), str(WEB_DIR / "app.js")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_news_box_is_wired_into_the_alert_page():
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    show = js[js.index("async function showAlert(") :]
    show = show[: show.index("\n}\n")]
    assert "loadNews(" in show and "await loadNews" not in show  # the page never waits on news
    assert "/news`" in js
    assert json.dumps("noopener noreferrer") in js

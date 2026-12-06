"""Static dashboard: served, vendored chart pinned, no network, safe DOM, Thai wording."""

import dataclasses
import hashlib
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient

from idsai.ai.auditor import Auditor, Check
from idsai.config import load_settings
from idsai.contracts.alert import Alert, DetectorRef
from idsai.contracts.frames import LABELS
from idsai.data.store import Store
from idsai.detection.features.bars import BARS
from idsai.detection.simulator.scenarios import Scenario
from idsai.eval import report
from idsai.product.api import AppState, create_app
from idsai.product.api.app import WEB_DIR
from idsai.product.explainer import BANNED_TH

VENDOR_JS = "vendor/lightweight-charts.standalone.production.js"
PAGES = ("index.html", "app.js", "styles.css")
ROUTES = ("#/home", "#/alerts", "#/check", "#/track", "#/simulate", "#/results", "#/activity")
NAV_TH = ("หน้าหลัก", "การแจ้งเตือน", "เช็กก่อนซื้อ", "ผลงานย้อนหลัง", "ทดลองจำลอง", "ผลวัดระบบ")
# the only absolute links the page may carry: attribution and About anchors, never a script source
ALLOWED_URLS = {
    "https://www.tradingview.com/",
    "https://github.com/tradingview/lightweight-charts",
    "https://www.apache.org/licenses/LICENSE-2.0",
    "https://data.binance.vision/",
    "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "http://www.w3.org/2000/svg",  # the SVG namespace name, never fetched
}
FORBIDDEN_WORDS = ("ความน่าจะเป็น", "probability", "accuracy", "แม่นยำ", *BANNED_TH)


def text(name: str) -> str:
    return (WEB_DIR / name).read_text(encoding="utf-8")


@pytest.fixture
def client(tmp_path):
    cfg = load_settings(
        overrides={"paths": {"data_dir": str(tmp_path / "d"), "app_db": str(tmp_path / "a.duckdb")}}
    )
    store = Store(cfg.paths.data_dir, cfg.paths.app_db)
    state = AppState(cfg, store, "replay", None, None, symbols=["TESTBTC"])
    with TestClient(create_app(state)) as c:
        yield c
    store.close()


def test_root_serves_the_dashboard_with_attribution(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    for needle in ("Market IDS", "Binance Vision", "tradingview", "CC BY-NC-SA 4.0"):
        assert needle in r.text


def test_dashboard_files_revalidate_on_every_load(client):
    for path in ("/", "/app.js", "/styles.css"):
        r = client.get(path)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache", path
        assert r.headers.get("etag"), path  # revalidation can still answer 304
        again = client.get(path, headers={"if-none-match": r.headers["etag"]})
        assert again.status_code == 304, path


@pytest.mark.parametrize(
    ("path", "ctype"),
    [("app.js", "javascript"), ("styles.css", "text/css"), (VENDOR_JS, "javascript")],
)
def test_assets_are_served_with_their_type(client, path, ctype):
    r = client.get("/" + path)
    assert r.status_code == 200 and ctype in r.headers["content-type"]


def test_vendor_is_pinned_by_version_and_sha256(client):
    version = text("vendor/VERSION")
    assert "lightweight-charts" in version and "5.2.1" in version
    sha = re.search(r"sha256[:\s]+([0-9a-f]{64})", version)
    assert sha, "vendor/VERSION must record the sha256"
    body = client.get("/" + VENDOR_JS).content
    assert hashlib.sha256(body).hexdigest() == sha.group(1)
    assert hashlib.sha256((WEB_DIR / VENDOR_JS).read_bytes()).hexdigest() == sha.group(1)
    assert body.startswith(b"/*!\n * @license\n * TradingView Lightweight Charts")
    notice = text("vendor/NOTICE-lightweight-charts")
    assert "Apache License" in notice and "TradingView" in notice


def test_page_loads_nothing_from_the_network():
    for name in PAGES:
        urls = set(re.findall(r"https?://[^\s\"'<>)`]+", text(name)))
        assert urls <= ALLOWED_URLS, (name, urls - ALLOWED_URLS)
    html = text("index.html")
    # scripts and stylesheets are relative; absolute URLs only ever appear in anchors
    for tag in re.findall(r"<(?:script|link|img|iframe)[^>]*>", html):
        assert "://" not in tag and not re.search(r"(?:src|href)=\"//", tag), tag
    js = text("app.js")
    for url in ALLOWED_URLS:
        js = js.replace(url, "")
    assert "://" not in js  # fetch and WebSocket URLs are relative / built from location
    assert "@import" not in text("styles.css") and "url(" not in text("styles.css")


def test_app_js_never_parses_html():
    js = text("app.js")
    for api in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert api not in js, api


def test_ui_copy_wording():
    for name in PAGES:
        low = text(name).lower()
        for word in FORBIDDEN_WORDS:
            assert word.lower() not in low, (name, word)
    copy = text("index.html") + text("app.js")
    assert "ความผิดปกติทางสถิติ" in copy
    assert "ค่า p รวม" in copy and "ความหายากเทียบตลาดปกติ" in copy
    assert "prevalence" in copy  # precision is never shown without it
    for badge in ("REAL", "SEMI-SYN", "SYN"):
        assert badge in copy


def test_every_route_is_present():
    both = text("index.html") + text("app.js")
    for route in ROUTES:
        assert route in both, route
    assert "#/alerts/" in text("app.js")  # alert detail: #/alerts/{id}


def test_app_js_is_valid_javascript():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    cmd = [node, "--check", str(WEB_DIR / "app.js")]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


# ---- contract: what app.js reads exists in what the server really sends ----


def reads(var: str) -> set[str]:
    """Every `var.<name>` that app.js reads (not `x.var.<name>`)."""
    return set(re.findall(rf"(?<![\w.]){re.escape(var)}\.([A-Za-z_]\w*)", text("app.js")))


def test_alert_fields_read_by_app_js_exist():
    alert = set(Alert.model_fields) | {"explanation_th"}  # list item (app.alert_item)
    detail = {"explanation", "feedback", "history_th"}  # GET /api/alerts/{id}
    dom = {"dataset", "setAttribute", "removeAttribute", "time"}  # `a` is also a tab link / marker
    assert reads("a") - alert - detail - dom == set()
    detected = {"alert_id", "eventS", "wallS"}  # run.detected
    other = {"msg", "getTime", "toISOString"}  # a 422 detail item, a Date
    assert reads("d") <= set(DetectorRef.model_fields) | detected | other
    feedback = {"alert_id", "verdict", "analyst", "ts_us"}  # Store.list_feedback columns
    assert reads("f") <= feedback | {"label", "value"}  # explanation facts


def test_stream_and_read_fields_read_by_app_js_exist(client):
    series = set(client.get("/api/series", params={"symbol": "TESTBTC"}).json())
    assert {"t_end_us", "close", "F", "tau", "lane_rule", "lane_stat", "lane_ai"} <= series
    for lane in re.findall(r'\["(lane_\w+)",', text("app.js")):
        assert lane in series, lane
    assert reads("s") <= series | {"id", "name_th", "definition_th"} | {"mean", "ci"}
    score = (series - {"tau"}) | {"symbol"}  # a WS score = {symbol, **series point}
    assert reads("p") <= score | {"time", "toExponential", "toFixed"}  # also a price point / p
    assert reads("bar") <= set(BARS) | {"symbol"}
    assert reads("h") <= set(client.get("/api/health").json())
    assert reads("warm") <= set(Check.model_fields)
    assert "hours_remaining" in Auditor(load_settings()).warmup(3).value
    assert "hours_remaining" in text("app.js")
    assert reads("label") <= set(LABELS)
    assert reads("sc") <= {f.name for f in dataclasses.fields(Scenario)}
    entry = client.get("/api/taxonomy").json()["MM-T001"]
    assert reads("t") <= set(entry)
    assert reads("sub") <= set(entry["sub_techniques"][0])
    assert client.get("/api/symbols").json() == ["TESTBTC"]  # a plain list of names


def test_report_fields_read_by_app_js_exist(tmp_path):
    cfg = load_settings()
    with Store(tmp_path / "d", str(tmp_path / "r.duckdb")) as store:
        top = report.build_report(store, tmp_path / "r.md", tmp_path / "r.json", cfg=cfg)
    assert reads("report") <= set(top)
    assert reads("cell") <= set(report._cell([{"provenance": "REAL", "seed": 0}], 10))
    assert reads("m") <= set(report.MEAN_METRICS)
    assert reads("ci") <= set(report.CI_METRICS)
    r3 = report._rule_of_three(np.array([0]), np.array([3]), report.UNIT_EVENT)
    assert reads("r3") <= set(r3) and "rule_of_three" in text("app.js")
    assert reads("block") <= set(report._retrain_shell("v1", "v2", None)) | {"ai_only"}
    assert reads("paired") <= set(report._paired([], 10, 0.02))
    # a paired row as report._paired builds it; `row` is also an alerts table row
    row = {"baseline", "n_seeds", "n_events", "diff_mean", "ci", "significant", "reason_th"}
    assert reads("row") <= row | {"provenance", "addEventListener"}


def test_ws_types_match_the_server():
    js = text("app.js")
    server = (WEB_DIR.parent / "api" / "app.py").read_text(encoding="utf-8")
    for kind in ("bar", "score", "alert", "health"):
        assert f'type === "{kind}"' in js and f'"{kind}"' in server, kind
    for event in ("alerts_reset", "resync"):
        assert f'"{event}"' in js, event


def test_every_element_app_js_targets_exists():
    html, js = text("index.html"), text("app.js")
    ids = set(re.findall(r'\bid="([\w-]+)"', html))
    targets = set(re.findall(r'\$\("([\w-]+)"\)', js)) | set(re.findall(r'"(page-[\w-]+)"', js))
    assert targets and targets - ids == set()
    for name in ("home", "alerts", "check", "track", "simulate", "results"):
        assert f'data-route="{name}"' in html and f'"page-{name}"' in js
    for page in ("home", "alerts", "alert", "simulate", "results", "activity", "login"):
        assert f'id="page-{page}"' in html, page


def test_live_mode_gates_replay_and_red_team():
    js = text("app.js")
    body = js[js.index("function setMode(") : js.index("function eventNowUs(")]
    assert 'const live = mode === "live";' in body
    assert '$("replay-bar").hidden = live;' in body
    assert "applyRoleGates();" in body  # the simulate gate runs on every mode change
    reason = js[js.index("function simReason(") :]
    reason = reason[: reason.index("\n}\n")]
    assert "if (!redTeamAllowed(mode))" in reason  # the mode is checked first: fail closed
    start = js[js.index("async function startSimulation(") :]
    assert start.index("if (!redTeamAllowed(state.mode)) return;") < start.index("postJson(")
    assert 'const RED_TEAM_MODES = ["replay", "sim"];' in js


def _simulate_page(html: str) -> str:
    return re.search(r'<section id="page-simulate".*?</section>', html, re.S).group(0)


def test_red_team_form_starts_disabled_until_health_confirms_the_mode():
    page = _simulate_page(text("index.html"))
    controls = re.findall(r"<(?:select|input|button)\b[^>]*>", page)
    assert len(controls) == 6  # three cards, region, offset, symbol
    assert sum('class="card hud hud-sm sim-card"' in tag for tag in controls) == 3
    for tag in controls:
        assert re.search(r"\sdisabled[\s>]", tag), tag  # fail closed before any health
    reason = re.search(r'<p id="sim-reason"[^>]*>([^<]*)</p>', page)
    assert reason and "hidden" not in reason.group(0)
    assert reason.group(1) == "รอยืนยันจากเซิร์ฟเวอร์ว่าเป็นโหมดย้อนดู"
    assert 'SIM_WAIT_TH = "รอยืนยันจากเซิร์ฟเวอร์ว่าเป็นโหมดย้อนดู"' in text("app.js")


def test_top_bar_clock_moves_the_red_team_card():
    js = text("app.js")
    body = js[js.index("function renderHealth(") : js.index("function redTeamAllowed(")]
    assert "tickInjections();" in body


# ---- time-to-detect logic, run in node ----

TTD_JS = r"""
const assert = require("assert");
const m = require(process.argv[2]);
const S = 1e6;
const alert = (id, w0, w1, symbol = "X") => ({ alert_id: id, symbol, window: [w0 * S, w1 * S] });
// cursor at 1000 s, scenario 1030-1150 s: matching window [910, 1450]
const old = alert("old", 900, 990); // ended before the click, overlaps the widened window
const run = (known) => ({
  symbol: "X", t_start_us: 1030 * S, t_end_us: 1150 * S, cursor_us: 1000 * S, known,
});

let r = run(m.snapshotAlerts([old]));
assert.strictEqual(m.firstDetection(r, [old]), null, "a pre-existing alert is not a detection");
assert.strictEqual(m.firstDetection(r, [old, alert("new", 1100, 1200)]).alert_id, "new");
assert.strictEqual(m.firstDetection(r, [alert("new", 1100, 1200, "Y")]), null); // other symbol
assert.strictEqual(m.firstDetection(r, [alert("late", 1500, 1600)]), null); // outside the window

// an alert open at the click counts only once it grows past the cursor
r = run(m.snapshotAlerts([alert("open", 950, 995)]));
assert.strictEqual(m.firstDetection(r, [alert("open", 950, 998)]), null);
assert.strictEqual(m.firstDetection(r, [alert("open", 950, 1080)]).alert_id, "open");

// alerts_reset: a deleted detection re-arms the run, and a deleted id that comes back is new
r = run(m.snapshotAlerts([old]));
r.detected = { alert_id: "new" };
assert.strictEqual(m.resetRuns([r], ["new", "old"]), true);
assert.strictEqual(r.detected, null);
assert.strictEqual(m.firstDetection(r, [alert("old", 1040, 1100)]).alert_id, "old");
assert.strictEqual(m.resetRuns([r], ["unrelated"]), false);

// not detected: once the clock passes scenario end + 300 s + 30 s grace with nothing qualifying
r = run(m.snapshotAlerts([]));
assert.strictEqual(m.injectionStatus(r, 1010 * S), "pending");
assert.strictEqual(m.injectionStatus(r, 1200 * S), "waiting");
assert.strictEqual(m.injectionStatus(r, (1150 + 300 + 29) * S), "waiting");
assert.strictEqual(m.injectionStatus(r, (1150 + 300 + 31) * S), "missed");
assert.strictEqual(m.injectionStatus(r, null), "waiting"); // no clock yet: no verdict
// a late qualifying alert still turns it into a detection; a seek back re-arms the wait
const late = m.firstDetection(r, [alert("late", 1440, 1460)]);
assert.strictEqual(late.alert_id, "late");
r.detected = { alert_id: late.alert_id };
assert.strictEqual(m.injectionStatus(r, 5000 * S), "detected");
r.detected = null;
assert.strictEqual(m.injectionStatus(r, 1100 * S), "waiting");

// red team is allowed only in a confirmed replay / sim mode
for (const mode of [null, undefined, "", "live", "LIVE", "other"]) {
  assert.strictEqual(m.redTeamAllowed(mode), false, String(mode));
}
assert.strictEqual(m.redTeamAllowed("replay") && m.redTeamAllowed("sim"), true);
console.log("ok");
"""


def test_time_to_detect_counts_only_new_alerts(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "ttd.js"
    script.write_text(TTD_JS, encoding="utf-8")
    js = str(WEB_DIR / "app.js")
    r = subprocess.run(
        [node, str(script), js], capture_output=True, text=True, cwd=tmp_path, timeout=60
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


HTML_TAGS = set(
    "a button dd details div dl dt em h1 h2 h3 h4 input label li ol option p section select "
    "small span summary"
    " strong table tbody td th thead tr ul".split()
)


def test_el_builds_only_known_tags():
    tags = set(re.findall(r'\bel\("([^"]+)"', text("app.js")))
    assert tags and tags <= HTML_TAGS, sorted(tags - HTML_TAGS)


def _nav_block(html: str) -> str:
    m = re.search(r'<nav class="nav"[^>]*>(.*?)</nav>', html, re.S)
    assert m, "no main nav"
    return m.group(1)


def test_shell_markup():
    html = text("index.html")
    links = re.findall(r"<a\b([^>]*)>(.*?)</a>", _nav_block(html), re.S)
    labels = [" ".join(re.sub(r"<[^>]+>", " ", body).split()) for _, body in links]
    assert tuple(labels) == (*NAV_TH, "ผู้ใช้"), labels  # the last is admin-only, app.js hides it
    for attrs, _ in links:
        assert "data-route=" in attrs
    assert 'id="theme-toggle"' not in html and "data-theme-choice" not in html
    assert 'id="help-btn"' in html
    js = text("app.js")
    login = js[js.index("function bindLogin(") :]
    assert '"Escape"' in login[: login.index("\n}\n")]  # the user menu closes on Escape
    for i in ("menu-activity", "menu-tour", "btn-logout"):
        assert f'id="{i}"' in html, i
    js = text("app.js")
    for gone in ("THEMES", "applyTheme", "chooseTheme", "bindTheme"):
        assert gone not in js, gone
    assert 'ROLE_TH = { viewer: "ผู้ชม", analyst: "ผู้วิเคราะห์", admin: "ผู้ดูแล" }' in js


ALERT_LOW = '.alert-card[data-sev="low"] { --ln: rgba(138, 160, 184, 0.5); --hi: var(--dim); }'
ALERT_MID = '.alert-card[data-sev="mid"] { --ln: rgba(245, 158, 11, 0.7); --hi: var(--amber); }'
ALERT_HIGH = '.alert-card[data-sev="high"] { --ln: rgba(255, 45, 85, 0.8); --hi: var(--red); }'
HUD_TOKENS = {
    "--hud-bg": "#05070d",
    "--hud-panel": "#0b1220",
    "--hud-line": "#00e5ff",
    "--hud-violet": "#7c3aed",
    "--hud-alert": "#ff2d55",
    "--hud-ok": "#22ff88",
    "--hud-text": "#e6f1ff",
    "--hud-muted": "#8aa0b8",
}
MONO_STACK = '--mono: ui-monospace, "Cascadia Mono", Consolas, "JetBrains Mono", monospace;'


def test_hud_tokens():
    css = text("styles.css")
    for name, value in HUD_TOKENS.items():
        assert re.search(rf"(?m)^\s*{name}:\s*{value};", css), name
    assert "prefers-reduced-motion: reduce" in css
    assert "background-clip: text" not in css and "-webkit-background-clip" not in css
    assert 'data-theme="light"' not in css and "prefers-color-scheme" not in css
    weights = set(re.findall(r"font-weight:\s*(\d+)", css))
    assert weights <= {"400", "600"}, weights


def test_mood_tokens_map_to_the_hud_colours():
    css = text("motion.css")
    assert "--fx-calm: var(--hud-line);" in css
    assert "--fx-watch: #f59e0b;" in css
    assert "--fx-alert: var(--hud-alert);" in css


def test_mono_stack():
    assert MONO_STACK in text("styles.css")


def test_no_external_fonts():
    for name in ("index.html", "styles.css", "motion.css"):
        body = text(name)
        assert "fonts.googleapis" not in body and "fonts.gstatic" not in body, name
        assert "@import" not in body and "@font-face" not in body, name


def test_no_gradients():
    for name in ("styles.css", "motion.css"):
        for n, line in enumerate(text(name).splitlines(), 1):
            if "-gradient(" in line:
                assert "/* allow: radar wedge */" in line, f"{name}:{n}: {line.strip()}"
    # the one allowed wedge is a single colour fading from transparent
    wedge = [ln for ln in text("motion.css").splitlines() if "allow: radar wedge" in ln]
    assert len(wedge) == 1 and wedge[0].count("rgba(") == 1


def test_no_blobs_or_aurora():
    html, css = text("index.html"), text("styles.css")
    assert "blob" not in html and ".blob" not in css and "@keyframes drift" not in css
    assert 'class="bg"' not in html


def test_alert_colour_not_base_text():
    css = text("styles.css")
    assert re.search(r"(?m)^\s*--text:\s*var\(--hud-text\);", css)
    assert re.search(r"(?m)^\s*--text-dim:\s*var\(--hud-muted\);", css)
    for sel in ("body", "a", ".muted", ".card-label", ".card-value", ".hud-head", ".page-lead"):
        body = re.search(rf"(?m)^{re.escape(sel)}\s*\{{([^}}]*)\}}", css)
        if body:
            assert "--hud-alert" not in body.group(1) and "var(--red)" not in body.group(1), sel
    # red text only appears in alert state rules
    for m in re.finditer(r"([^{}]+)\{[^}]*\bcolor:\s*var\(--(?:red|bad|hud-alert)\)", css):
        sel = " ".join(m.group(1).split())
        allowed = ("alert", ".badge-mode.live", "check-state.fail", ".sev-3", ".hero", ".v-tp")
        assert any(k in sel for k in allowed), sel


def test_hud_panel_system_css():
    css = text("styles.css")
    hud = re.search(r"(?m)^\.hud\s*\{([^}]*)\}", css).group(1)
    assert "position: relative" in hud and "isolation: isolate" in hud
    assert "--cut: polygon(" in css and "clip-path: var(--cut)" in css
    assert re.search(r"(?m)^\.hud::before\s*\{[^}]*background: var\(--ln\)", css)
    assert re.search(r"(?m)^\.hud::after\s*\{\s*inset:\s*1px;\s*background:\s*var\(--glass\);", css)
    # four corner brackets that slide outward on hover with transform only
    for corner in ("tl", "tr", "bl", "bb"):
        assert f".hud-br.{corner}" in css and f".hud:hover > .hud-br.{corner}" in css, corner
    assert re.search(r"\.hud-br\s*\{[^}]*transition:\s*transform", css)
    for cls in (".hud-head", ".hud-tag", ".hud-rec", ".hud-clock"):
        assert re.search(rf"(?m)^{re.escape(cls)}\b", css), cls
    # the blinking dot stays at or under 1 Hz
    assert re.search(r"\.hud-rec\s*\{[^}]*animation:\s*hud-rec\s+2s", css)
    # outline buttons, a flat solid primary, a bracketed nav underline
    primary = re.search(r"(?m)^button\.primary\s*\{([^}]*)\}", css).group(1)
    assert "background: var(--hud-line)" in primary and "gradient" not in primary
    assert '.nav a[aria-current="page"]::after' in css


def test_every_page_uses_hud():
    html = text("index.html")
    pages = (
        "login",
        "home",
        "alerts",
        "check",
        "track",
        "simulate",
        "results",
        "users",
        "activity",
    )
    for pid in (f"page-{name}" for name in pages):
        sec = re.search(rf'<section id="{pid}".*?</section>', html, re.S).group(0)
        assert re.search(r'class="[^"]*\bhud\b', sec), pid
    for pid in ("hero", "card-alerts", "card-symbol", "card-health", "chart-card", "replay-bar"):
        assert re.search(rf'<(?:div|details) id="{pid}" class="[^"]*\bhud\b', html), pid
    assert re.search(r'<aside id="rail" class="hud\b', html)
    for pid in ("users-table", "audit-table"):
        before = html[: html.index(f'id="{pid}"')]
        panel = before[before.rindex('class="hud table-panel"') :]
        assert 'class="table-wrap"' in panel, pid
    for pid in ("login-form", "signup-form", "tour-bubble", "help-drawer"):
        assert re.search(rf'id="{pid}" class="[^"]*\bhud\b', html), pid
    # every head carries its own label, drawn from data-tag, and is hidden from screen readers
    heads = re.findall(r'<div class="hud-head"([^>]*)>(.*?)</div>', html, re.S)
    tags = [re.search(r'data-tag="([^"]+)"', body).group(1) for _, body in heads]
    assert len(tags) >= 14 and len(set(tags)) == len(tags), tags
    assert all('aria-hidden="true"' in attrs for attrs, _ in heads)
    for want in (
        "CAM-01 · STATUS · LIVE",
        "CAM-02 · MAIN FEED · LIVE",
        "LOG · ALERTS",
        "SIM · LAB",
        "EVAL · RESULTS",
        "ADMIN · USERS",
        "AUTH · SECURE CHANNEL",
    ):
        assert want in tags, want
    # the labels are not text, so the plain-Thai copy guards never see them
    assert re.search(r"\.hud-tag::before\s*\{[^}]*attr\(data-tag\)", text("styles.css"))


def test_js_card_builders_use_hud():
    js = text("app.js")
    assert "function hudMark(" in js and "function hudHead(" in js
    assert 'document.querySelectorAll(".hud").forEach(hudMark)' in js
    assert 'class: "card hud hud-sm alert-card"' in js
    assert "return hudMark(el(" in _js_function(js, "function alertCard(a)")
    assert "card hud hud-sm result-card" in js and "card hud sim-run" in js
    assert "card hud detail-top" in js and "card hud verdict-card" in js and "card hud tech" in js
    assert "card hud committee" in js and "toast hud hud-sm" in js
    # brackets live in a <details> summary, which is drawn while it is closed
    assert 'node.tagName === "DETAILS"' in _js_function(js, "function hudMark(node)")


def test_top_bar_has_a_mid_breakpoint():
    css = text("styles.css")
    m = re.search(r"@media \(max-width: 1200px\) \{(.*?)\n\}", css, re.S)
    assert m, "no tablet breakpoint for the top bar"
    for sel in (".brand-name", "#user-name", ".nav a"):
        assert sel in m.group(1), sel
    assert "viewport-fit=cover" in text("index.html")


# emoji and pictographs; dingbats such as check marks and play/pause glyphs stay allowed
EMOJI = re.compile("[\U0001f300-\U0001faff☀-⛿]")
THAI = re.compile("[฀-๿]")
JS_STRING = re.compile(r'"(?:[^"\\\n]|\\.)*"' + r"|'(?:[^'\\\n]|\\.)*'" + r"|`(?:[^`\\]|\\.)*`")


def test_no_emoji_or_bang_in_copy():
    html_text = re.sub(r"<!--.*?-->|<[^>]+>", "\n", text("index.html"), flags=re.S)
    js_strings = JS_STRING.findall(text("app.js"))
    for chunk in [html_text, *js_strings]:
        assert not EMOJI.search(chunk), chunk[:80]
    for chunk in [*html_text.split("\n"), *js_strings]:
        if THAI.search(chunk):
            assert "!" not in chunk, chunk[:80]


def test_auditor_and_budget_live_in_the_home_cards_not_the_header():
    html, js = text("index.html"), text("app.js")
    header = re.search(r"<header\b.*?</header>", html, re.S).group(0)
    for gone in ('id="auditor"', "auditor-text", "budget-meter", "budget-text", "งบเตือน"):
        assert gone not in header, gone
    alerts = re.search(r'<div id="card-alerts".*?<!-- /card-alerts -->', html, re.S).group(0)
    assert 'id="budget-line"' in alerts and 'id="alerts-count"' in alerts
    budget = js[js.index("function renderBudget(") :]
    assert "ใช้งบแจ้งเตือนไป" in budget[: budget.index("\n}\n")]
    health = re.search(r'<details id="card-health".*?</details>', html, re.S).group(0)
    assert 'id="health-checks"' in health and "<summary" in health
    # every check is named in Thai: no raw auditor names on screen
    for name in ("alert_rate", "calibration", "latency", "trade_gaps", "staleness", "warmup"):
        assert re.search(rf'\b{name}: "[^"]*[\u0e00-\u0e7f]', js), name


MOTION_JS = r"""
const assert = require("assert");
globalThis.matchMedia = () => ({ matches: %s });
const m = require(process.argv[2]);
%s
console.log("ok");
"""

PRESENTER_BODY = r"""
const k = m.presenterKey;
assert.strictEqual(k({ key: " ", target: { tagName: "INPUT" } }), null);
assert.strictEqual(k({ key: " ", target: { tagName: "SELECT" } }), null);
assert.strictEqual(k({ key: " ", target: { tagName: "TEXTAREA" } }), null);
assert.strictEqual(k({ key: "1", target: { tagName: "INPUT" } }), null);
assert.strictEqual(k({ key: "?", target: { tagName: "TEXTAREA" } }), null);
// a focused button, menu or link keeps Space for itself, but the page and help keys still work
for (const tagName of ["BUTTON", "SUMMARY", "A"]) {
  assert.strictEqual(k({ key: " ", target: { tagName } }), null, tagName);
  assert.strictEqual(k({ code: "Space", target: { tagName } }), null, tagName);
  assert.strictEqual(k({ key: "2", target: { tagName } }), "#/alerts", tagName);
  assert.strictEqual(k({ code: "Digit4", target: { tagName } }), "#/results", tagName);
  assert.strictEqual(k({ key: "?", target: { tagName } }), "help", tagName);
}
assert.strictEqual(k({ key: "2", target: { tagName: "SELECT" } }), null);
assert.strictEqual(k({ key: "?", target: { tagName: "INPUT" } }), null);
assert.strictEqual(k({ key: "3", target: { tagName: "DIV", isContentEditable: true } }), null);
assert.strictEqual(k({ key: " ", target: { tagName: "DIV", isContentEditable: true } }), null);
assert.strictEqual(k({ key: " ", target: { tagName: "DIV" } }), "play");
assert.strictEqual(k({ key: " " }), "play");
assert.strictEqual(k({ key: "?" }), "help");
assert.strictEqual(k({ key: "1" }), "#/home");
assert.strictEqual(k({ key: "2", target: { tagName: "BODY" } }), "#/alerts");
assert.strictEqual(k({ key: "3", target: { tagName: "BODY" } }), "#/simulate");
assert.strictEqual(k({ code: "Digit4" }), "#/results");
assert.strictEqual(k({ key: "5", target: { tagName: "BODY" } }), null);
assert.strictEqual(k({ key: "t" }), null);
assert.strictEqual(k({ key: "T" }), null);
assert.strictEqual(k({ key: "t", ctrlKey: true, target: { tagName: "BODY" } }), null);
assert.strictEqual(k({ key: "1", metaKey: true, target: { tagName: "BODY" } }), null);
assert.strictEqual(k({ key: "1", altKey: true, target: { tagName: "BODY" } }), null);
// a Thai layout changes ev.key: the physical ev.code still drives the keys
assert.strictEqual(k({ key: "ะ", code: "KeyT", target: { tagName: "BODY" } }), null);
assert.strictEqual(k({ key: "ๅ", code: "Digit1", target: { tagName: "BODY" } }), "#/home");
assert.strictEqual(k({ key: "ๅ", code: "Numpad3", target: { tagName: "BODY" } }), "#/simulate");
assert.strictEqual(k({ key: "ๅ", code: "Digit5", target: { tagName: "BODY" } }), null);
assert.strictEqual(k({ key: "ฦ", code: "Slash", shiftKey: true }), "help");
assert.strictEqual(k({ key: "Spacebar", code: "Space", target: { tagName: "BODY" } }), "play");
assert.deepStrictEqual(m.PAGE_ORDER, ["#/home", "#/alerts", "#/simulate", "#/results"]);
assert.strictEqual(m.DEFAULT_ROUTE, "#/home");
"""

ROUTE_BODY = r"""
const r = m.routeFor;
assert.deepStrictEqual(r("#/monitor"), { route: "#/home", help: false });
assert.deepStrictEqual(r("#/redteam"), { route: "#/simulate", help: false });
assert.deepStrictEqual(r("#/eval"), { route: "#/results", help: false });
assert.deepStrictEqual(r("#/about"), { route: "#/home", help: true });
assert.deepStrictEqual(r("#/taxonomy"), { route: "#/home", help: true });
assert.deepStrictEqual(r("#/alerts/abc"), { route: "#/alerts/abc", help: false });
assert.deepStrictEqual(r("#/alerts"), { route: "#/alerts", help: false });
assert.deepStrictEqual(r("#/home"), { route: "#/home", help: false });
assert.deepStrictEqual(r("#/simulate"), { route: "#/simulate", help: false });
assert.deepStrictEqual(r("#/results"), { route: "#/results", help: false });
assert.deepStrictEqual(r("#/activity"), { route: "#/activity", help: false });
const login = "#/login?next=%23%2Falerts";
assert.deepStrictEqual(r(login), { route: login, help: false });
assert.deepStrictEqual(r("#/login"), { route: "#/login", help: false });
assert.deepStrictEqual(r(""), { route: "#/home", help: false });
assert.deepStrictEqual(r(undefined), { route: "#/home", help: false });
assert.deepStrictEqual(r("#/nope"), { route: "#/home", help: false });
assert.deepStrictEqual(r("#/monitorx"), { route: "#/home", help: false });
assert.deepStrictEqual(r("#/alerts/"), { route: "#/alerts", help: false });
"""

TWEEN_BODY = r"""
const node = { textContent: "0" };
m.tweenNumber(node, 3.87, 2);
assert.strictEqual(node.textContent, "3.87");
assert.strictEqual(m.reducedMotion(), true);
"""


def _run_motion(tmp_path, reduced, body):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "motion.js"
    script.write_text(MOTION_JS % (reduced, body), encoding="utf-8")
    r = subprocess.run(
        [node, str(script), str(WEB_DIR / "app.js")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_presenter_keys_skip_fields(tmp_path):
    _run_motion(tmp_path, "false", PRESENTER_BODY)


def test_route_for_redirects(tmp_path):
    _run_motion(tmp_path, "false", ROUTE_BODY)


def test_tween_snaps_under_reduced_motion(tmp_path):
    _run_motion(tmp_path, "true", TWEEN_BODY)


def test_reduced_motion_disables_animation():
    css = text("styles.css")
    block = css.split("prefers-reduced-motion: reduce")[1]
    assert "animation" in block and "transition" in block
    for name in ("glow", "pop", "rise", "grow"):
        assert f"@keyframes {name}" in css, name


PLAY_BODY = r"""
assert.strictEqual(m.playToggleAction("live", false), null);
assert.strictEqual(m.playToggleAction("live", true), null);
assert.strictEqual(m.playToggleAction(null, true), null);
assert.strictEqual(m.playToggleAction("replay", true), "pause");
assert.strictEqual(m.playToggleAction("replay", false), "play");
// state follows what control() reports, so Space always does the opposite
assert.strictEqual(m.getReplaying(), true);
m.noteReplayAction("pause");
assert.strictEqual(m.playToggleAction("replay", m.getReplaying()), "play");
m.noteReplayAction("play"); // e.g. the Play button
assert.strictEqual(m.playToggleAction("replay", m.getReplaying()), "pause");
m.noteReplayAction("speed");
assert.strictEqual(m.getReplaying(), true);
"""


def test_space_toggle_follows_replay_state_and_skips_live(tmp_path):
    _run_motion(tmp_path, "false", PLAY_BODY)
    js = text("app.js")
    assert "noteReplayAction(action)" in js and "presenterPlaying" not in js


# ---- monitor: kpi strip, alert rail, synced crosshair ----


def _home(html: str) -> str:
    return re.search(r'<section id="page-home".*?</section>', html, re.S).group(0)


def test_home_markup():
    html = text("index.html")
    home = _home(html)
    for i in (
        "hero-orb", "hero-title", "hero-line", "card-alerts", "card-symbol", "card-health",
        "chart-card", "replay-bar", "rail", "alert-rail", "layers-toggle", "chart-info-body",
    ):  # fmt: skip
        assert f'id="{i}"' in home, i
    assert re.search(r'<details\b[^>]*\bid="chart-details"', home), "chart details is a <details>"
    details = re.search(r'<details\b[^>]*\bid="chart-details".*?</details>', home, re.S).group(0)
    assert 'id="layers-toggle"' in details and 'id="chart-info-body"' in details
    assert "ดูรายละเอียด" in details
    bar = re.search(r'<div id="replay-bar".*?<!-- /replay-bar -->', home, re.S).group(0)
    chips = re.findall(r'<button\b[^>]*\bclass="[^"]*\bchip\b[^"]*"[^>]*>', bar)
    assert len(chips) == 4, chips
    adv = re.search(r'<details\b[^>]*>(?:(?!</details>).)*\bid="advanced-seek"', bar, re.S)
    assert adv, "the seek field sits behind ขั้นสูง in a <details>"
    assert "ขั้นสูง" in bar and "ไปที่เวลา" in bar
    # the old KPI strip and info button are gone
    for gone in ("kpi-", 'class="kpis"', 'id="chart-info"', 'id="replay-controls"'):
        assert gone not in html, gone
    assert "ค่า p รวม" in home and "ความหายากเทียบตลาดปกติ" in home
    # the home page keeps one primary action: the play button
    assert len(re.findall(r'class="[^"]*\bprimary\b', home)) == 1


def test_chart_colours_and_titles():
    css, js = text("styles.css"), text("app.js")
    for decl in ("--line-price: #00e5ff", "--line-f: #7c3aed", "--tau: #f59e0b"):
        assert decl in css, decl
    init = js[js.index("function initChart(") : js.index("function addLanes(")]
    assert "ระดับความผิดปกติ" in init and "glow" in init
    tau = js[js.index("function setTau(") : js.index("async function loadSeries(")]
    assert (
        'title: "เส้นเตือน"' in tau and "lineStyle: LWC.LineStyle ? LWC.LineStyle.Dashed : 2" in tau
    )


def test_hud_panels_brighten_on_hover_and_stay_still_under_reduced_motion():
    css = text("styles.css")
    hover = re.search(r"(?m)^\.hud:hover\s*\{([^}]*)\}", css)
    assert hover and "--ln:" in hover.group(1)
    assert not re.search(r"(?m)^\.card:hover", css)  # the panels no longer lift; the brackets slide
    reduced = css.split("prefers-reduced-motion: reduce")[1]
    assert "transition: none !important" in reduced and "animation: none !important" in reduced
    assert re.search(r"\.rail-row:hover[^{]*\{[^}]*transform:\s*none", reduced)


def test_hero_and_rail_render_only_what_changed():
    js = text("app.js")
    hero = js[js.index("function renderHero(") :]
    hero = hero[: hero.index("\n}\n")]
    assert "heroStatus(" in hero and "flash(" in hero and "state.hero" in hero
    for caller in ("function renderHealth(", "function onScore(", "function alertsChanged("):
        body = js[js.index(caller) :]
        assert "renderHero()" in body[: body.index("\n}\n")], caller
    rail = js[js.index("function renderRail(") :]
    rail = rail[: rail.index("\n}\n")]
    assert ".slice(0, 5)" in rail and "el(" in rail


def test_ws_close_turns_live_dot_off():
    js = text("app.js")
    assert "function setLive(" in js
    close = js.split('addEventListener("close"')[1][:400]
    assert "setLive(false)" in close
    body = js.split("function setLive(")[1].split("\n}\n")[0]
    assert 'classList.toggle("off", !on)' in body
    css = text("styles.css")
    off = css.index(".dot.off")
    assert "var(--dim)" in css[off : css.index("}", off)]
    assert off > css.index(".dot.ok") and off > css.index(".dot.fail")  # source order: off wins


def test_alerts_kpi_counts_the_selected_symbol_only():
    js = text("app.js")
    kpi = js.split("function renderAlertsKpi(")[1].split("\n}\n")[0]
    assert "a.symbol === state.symbol" in kpi and "DAY_US" in kpi
    assert '"–"' in kpi
    assert 'id="alerts-count">–<' in text("index.html")
    change = js.split('$("symbol-select").addEventListener("change"')[1][:400]
    assert "renderBudget()" in change  # renderBudget recounts through renderAlertsKpi


def test_resting_styles_are_visible_when_animation_does_not_run():
    css = text("styles.css").replace("\r\n", "\n")
    for sel in (r"\.rail-row\.enter", r"\.forest \.ci-line"):
        rules = re.findall(r"(?m)^" + sel + r"\s*\{([^}]*)\}", css)
        assert rules, sel
        for body in rules:
            assert not re.search(r"opacity\s*:\s*0\b", body), sel
            assert "scaleX(0)" not in body, sel
            assert not re.search(r"animation[^;]*\bboth\b", body), sel


def test_low_severity_is_grey_and_forest_points_avoid_the_dot_rule():
    css = text("styles.css")
    assert ALERT_LOW in css
    assert ".rail-row.sev-1 { border-left-color: var(--dim)" in css
    js = text("app.js")
    assert "class: `pt ${tone}`" in js and "class: `dot ${tone}`" not in js


def test_red_team_miss_is_grey_and_the_banner_class_changes_only_with_state():
    css, js = text("styles.css"), text("app.js")
    hit = re.search(r'\.sim-run\[data-state="detected"\] \.step-result\s*\{([^}]*)\}', css)
    assert hit and "var(--green)" in hit.group(1)
    miss = re.search(r'\.sim-run\[data-state="missed"\] \.step-result\s*\{([^}]*)\}', css)
    assert miss and "var(--dim)" in miss.group(1) and "--red" not in miss.group(1)
    # the old shine sweep is gone, and nothing on the page loops
    assert "sweep" not in css and "sweep" not in js and "rt-banner" not in js
    sim = css[css.index("/* ---- simulate") : css.index("/* ---- /simulate")]
    assert "infinite" not in sim and "linear-gradient" not in sim
    tick = js.split("function tickInjections()")[1].split("\n}\n")[0]
    before, after = tick.split("run.shown !== status")
    assert "data-state" in after.split("\n    }\n")[0]
    assert "data-state" not in before


# ---- alerts list and detail ----


def test_alert_cards_carry_severity_and_detail_has_two_columns():
    js = text("app.js")
    cards = js.split("function alertCard(a)")[1].split("\n}\n")[0]
    assert "data-sev" in cards
    assert "detail-main" in js and "detail-side" in js
    css = text("styles.css")
    assert "[data-sev=" in css and ".detail-side" in css


SIM_STATUS_BODY = r"""
const t = m.simStatusText;
assert.strictEqual(t("pending", {}), "เริ่มแล้ว");
assert.strictEqual(t("waiting", {}), "กำลังรอระบบ");
const hit = { detected: { alert_id: "a", eventS: 41.6, wallS: 2.4 } };
assert.strictEqual(t("detected", hit), "จับได้ใน 42 วินาที (เวลาจริง 2 วินาที)");
const early = { detected: { alert_id: "a", eventS: -3, wallS: 0.2 } };
assert.strictEqual(t("detected", early), "จับได้ใน 0 วินาที (เวลาจริง 0 วินาที)");
assert.strictEqual(t("missed", {}), "ไม่ทันจับ");
assert.strictEqual(t("restarted", {}), "พลาด (replay เริ่มใหม่)");
assert.strictEqual(t("missed", { restarted: true }), "พลาด (replay เริ่มใหม่)");

const req = m.simulateRequest("pump_burst", null, "STEEMBTC");
assert.deepStrictEqual(req,
  { family: "pump_burst", region: "test", offset_s: 60, symbol: "STEEMBTC" });
assert.deepStrictEqual(m.simulateRequest("pump_burst", { offset_s: 120 }, "STEEMBTC"),
  { family: "pump_burst", region: "test", offset_s: 120, symbol: "STEEMBTC" });
assert.deepStrictEqual(
  m.simulateRequest("wash_pingpong", { region: "train", offset_s: 30, symbol: "ETHBTC" }, "X"),
  { family: "wash_pingpong", region: "train", offset_s: 30, symbol: "ETHBTC" });
// an empty field is no override
assert.deepStrictEqual(m.simulateRequest("pump_stealth", { region: "", symbol: "" }, "STEEMBTC"),
  { family: "pump_stealth", region: "test", offset_s: 60, symbol: "STEEMBTC" });
assert.deepStrictEqual(m.SIM_REASON, { live: "ทดลองได้เฉพาะโหมดย้อนดู",
  viewer: "ต้องเป็นผู้วิเคราะห์ขึ้นไป", ended: "การย้อนดูจบแล้ว รอรอบใหม่" });
assert.deepStrictEqual(m.SIM_CARDS, [
  { family: "pump_burst", title: "ปั่นเร็ว", line: "ราคาและปริมาณพุ่งขึ้นในไม่กี่นาที", icon: "steep" },
  { family: "pump_stealth", title: "ปั่นแบบเนียน", line: "ค่อยๆ ดันราคาขึ้นช้าๆ", icon: "ramp" },
  { family: "wash_pingpong", title: "ซื้อขายวนหลอก", line: "ซื้อขายกันเองไปมาให้ดูคึกคัก", icon: "loop" },
]);
"""


def test_simulate_request_and_status_text(tmp_path):
    _run_motion(tmp_path, "false", SIM_STATUS_BODY)


def test_simulate_markup():
    html, js, css = text("index.html"), text("app.js"), text("styles.css")
    page = _simulate_page(html)
    pattern = r'<button\b[^>]*class="card hud hud-sm sim-card"[^>]*>.*?</button>'
    cards = re.findall(pattern, page, re.S)
    assert len(cards) == 3
    want = [
        ("pump_burst", "ปั่นเร็ว", "ราคาและปริมาณพุ่งขึ้นในไม่กี่นาที"),
        ("pump_stealth", "ปั่นแบบเนียน", "ค่อยๆ ดันราคาขึ้นช้าๆ"),
        ("wash_pingpong", "ซื้อขายวนหลอก", "ซื้อขายกันเองไปมาให้ดูคึกคัก"),
    ]
    for card, (family, title, line) in zip(cards, want, strict=True):
        assert f'id="sim-{family}"' in card and f'data-family="{family}"' in card
        assert 'type="button"' in card
        icon = re.search(r"<svg\b[^>]*>", card)
        assert icon and 'aria-hidden="true"' in icon.group(0)
        assert 'stroke-width="1.5"' in icon.group(0)
        assert 16 <= int(re.search(r'width="(\d+)"', icon.group(0)).group(1)) <= 24
        assert title in card and line in card
        assert f'family: "{family}", title: "{title}", line: "{line}"' in js
    # the advanced fields are folded away
    adv = re.search(r"<details\b[^>]*>.*?</details>", page, re.S)
    assert adv, "no advanced <details>"
    adv = adv.group(0)
    assert "open" not in re.search(r"<details\b[^>]*>", adv).group(0)
    assert re.search(r"<summary[^>]*>([^<]*)</summary>", adv).group(1) == "ตั้งค่าขั้นสูง"
    for i in ("rt-region", "rt-offset", "rt-symbol"):
        assert f'id="{i}"' in adv, i
    assert '<option value="test">ช่วงค่าทดสอบ</option>' in adv
    assert '<option value="train">ช่วงค่าฝึก</option>' in adv
    intro = re.search(r'<p class="sim-intro[^"]*">([^<]*)</p>', page).group(1)
    assert intro == ("ใส่เหตุการณ์ปั่นจำลองลงในข้อมูลย้อนหลัง แล้วดูว่าระบบจับได้เร็วแค่ไหน (ไม่แตะข้อมูลจริง)")
    # plain view: no English labels or codes on the page
    plain = re.sub(r"<!--.*?-->|<svg\b.*?</svg>|<[^>]+>", " ", page, flags=re.S)
    assert not re.search(r"[A-Za-z]", plain), plain
    # the cards are HUD panels, never a gradient
    sim = css[css.index("/* ---- simulate") : css.index("/* ---- /simulate")]
    assert ".sim-card" in sim and "-gradient(" not in sim
    # the server's "ended" refusal is the text the page looks for
    server = (WEB_DIR.parent / "api" / "app.py").read_text(encoding="utf-8")
    ended = re.search(r'REPLAY_ENDED_TH = "([^"]+)"', server).group(1)
    assert f'REPLAY_ENDED_TH = "{ended}"' in js


VERDICT_BODY = r"""
const cell = (mean, ci, n) => ({
  mean: { recall_any: mean, fa_per_symbol_day: 1.65, fa_per_symbol_day_hard: 11.2 },
  ci: { recall_any: ci }, n_events: n });
const report = (full, rows) => ({
  runs: 5, experiments: { real_t001: { full: { "2": full } } },
  paired_bootstrap: { budget: 2, metric: "recall_any", rows } });
const T = (id) => m.EVAL_TARGETS.find((t) => t.id === id);
const miss = m.targetVerdict(report(cell(0.739, [0.68, 0.801], 200), []), T("real_recall"));
assert.strictEqual(miss.state, "miss");
assert.strictEqual(miss.value, 0.739);
assert.strictEqual(miss.n, 200);
assert.deepStrictEqual(miss.ci, [0.68, 0.801]);
assert.strictEqual(
  m.targetVerdict(report(cell(0.85, null, 200), []), T("real_recall")).state, "pass");
assert.strictEqual(m.targetVerdict(report(cell(0.85, null, 200), []), T("real_fa")).state, "pass");
assert.strictEqual(
  m.targetVerdict(report(cell(0.85, null, 200), []), T("real_fa_hard")).state, "miss");
// variant absent / experiment absent / budget absent: never pass
assert.strictEqual(
  m.targetVerdict({ runs: 5, experiments: { real_t001: {} } }, T("real_recall")).state,
  "unmeasured");
assert.strictEqual(
  m.targetVerdict({ runs: 5, experiments: {} }, T("semisyn_pump_burst")).state, "unmeasured");
const noBudget = { runs: 5, experiments: { real_t001: { full: { "5": cell(0.9, null, 9) } } } };
assert.strictEqual(m.targetVerdict(noBudget, T("real_recall")).state, "unmeasured");
assert.strictEqual(
  m.targetVerdict(report({ mean: {}, n_events: 3 }, []), T("real_recall")).state, "unmeasured");
// paired: the CI lower bound must clear 0; a baseline wholly better is a miss
const rows = [
  { baseline: "baseline.random", diff_mean: 0.639, ci: [0.57, 0.7], n_events: 200 },
  { baseline: "baseline.iforest", diff_mean: 0.2, ci: [0.1, 0.3], n_events: 200 },
  { baseline: "baseline.kk", diff_mean: -0.17, ci: [-0.222, -0.121], n_events: 200 },
  { baseline: "stat.robust_z", diff_mean: 0.005, ci: [-0.03, 0.04], n_events: 200 },
];
const r = report(cell(0.74, null, 200), rows);
assert.strictEqual(m.targetVerdict(r, T("ae_vs_baseline.iforest")).state, "pass");
// random / pca are reference cards: the diff and CI show, but never a pass
const ref = m.targetVerdict(r, T("ae_vs_baseline.random"));
assert.strictEqual(ref.state, "reference");
assert.strictEqual(ref.value, 0.639);
assert.deepStrictEqual(ref.ci, [0.57, 0.7]);
assert.strictEqual(m.targetVerdict(r, T("ae_vs_baseline.pca")).state, "unmeasured");
assert.strictEqual(
  m.targetVerdict({ runs: 5, experiments: {} }, T("ae_vs_baseline.random")).state, "unmeasured");
const ids = m.EVAL_TARGETS.map((t) => t.id);
assert.ok(!ids.includes("ae_vs_baseline.random") || T("ae_vs_baseline.random").reference === true);
assert.ok(T("ae_vs_baseline.pca").reference === true);
for (const b of ["baseline.iforest", "stat.robust_z", "baseline.kk"]) {
  assert.ok(!T(`ae_vs_${b}`).reference, b);
}
// latency has no metric in report.json: always unmeasured, never a pass
assert.strictEqual(m.targetVerdict(r, T("latency_p99")).state, "unmeasured");
assert.strictEqual(
  m.targetVerdict(report(cell(0.9, null, 9), []), T("latency_p99")).state, "unmeasured");
// recall_correct rides along on the recall cards
const withCorrect = {
  mean: { recall_any: 1, recall_correct: 0.001 },
  ci: { recall_any: [1, 1], recall_correct: [0, 0.003] }, n_events: 401 };
const wash = m.targetVerdict(
  { runs: 5, experiments: { semisyn: { wash_pingpong: { "2": withCorrect } } } },
  T("semisyn_wash_pingpong"));
assert.strictEqual(wash.state, "pass");
assert.strictEqual(wash.correct.value, 0.001);
assert.strictEqual(m.targetVerdict(r, T("ae_vs_baseline.kk")).state, "miss");
assert.strictEqual(m.targetVerdict(r, T("ae_vs_stat.robust_z")).state, "miss");
assert.strictEqual(
  m.targetVerdict({ runs: 5, experiments: {} }, T("ae_vs_baseline.kk")).state, "unmeasured");
assert.strictEqual(m.targetVerdict(null, T("real_recall")).state, "unmeasured");
assert.strictEqual(m.evalEmpty({ runs: 0 }), true);
assert.strictEqual(m.evalEmpty(null), true);
assert.strictEqual(m.evalEmpty({ runs: 3, experiments: {} }), false);
// the chosen budget: the cell at that budget, and the false-alarm cap follows it
const at = (recall, fa) => ({
  mean: { recall_any: recall, fa_per_symbol_day: fa, fa_per_symbol_day_hard: 40 },
  ci: {}, n_events: 200, ci_unit: "event" });
const multi = { runs: 5,
  experiments: { real_t001: { full: {
    "2": cell(0.739, null, 200), "10": at(0.808, 6.1), "0.5": at(0.6, 0.9) } } },
  paired_bootstrap: { budget: 2, metric: "recall_any", rows } };
assert.strictEqual(m.targetVerdict(multi, T("real_recall"), 10).state, "pass");
assert.strictEqual(m.targetVerdict(multi, T("real_recall"), 10).value, 0.808);
assert.strictEqual(m.targetVerdict(multi, T("real_recall"), 10).unit, "event");
// no budget: the target's own
assert.strictEqual(m.targetVerdict(multi, T("real_recall")).value, 0.739);
assert.strictEqual(m.targetVerdict(multi, T("real_fa"), 10).state, "pass"); // 6.1 <= 10
assert.strictEqual(m.targetVerdict(multi, T("real_fa"), 0.5).state, "miss"); // 0.9 > 0.5
assert.strictEqual(m.targetVerdict(multi, T("real_recall"), 0.1).state, "unmeasured");
assert.strictEqual(m.targetVerdict(multi, T("ae_vs_baseline.iforest"), 2).state, "pass");
assert.strictEqual(m.targetVerdict(multi, T("ae_vs_baseline.iforest"), 10).state, "unmeasured");
"""

RESULT_SENTENCE_BODY = r"""
const T = (id) => m.EVAL_TARGETS.find((t) => t.id === id);
const s = m.resultSentence;
assert.strictEqual(s(T("real_recall"), 0.739, { k: 148, n: 200, budget: 2 }),
  "จับเหตุการณ์ที่มีบันทึกได้เฉลี่ย 148 จาก 200 ครั้ง (เมื่อเตือนไม่เกิน 2 ครั้งต่อเหรียญต่อวัน)");
assert.strictEqual(s(T("semisyn_pump_burst"), 0.2955, { budget: 0.5 }),
  "จับเหตุการณ์จำลองได้ 30% (เมื่อเตือนไม่เกิน 0.5 ครั้งต่อเหรียญต่อวัน)");
assert.strictEqual(s(T("real_recall"), 0.739, {}),
  "จับเหตุการณ์ที่มีบันทึกได้ 74% (เมื่อเตือนไม่เกิน 2 ครั้งต่อเหรียญต่อวัน)");
assert.strictEqual(s(T("real_fa"), 1.6498753, {}), "เตือนผิดเฉลี่ย 1.65 ครั้งต่อเหรียญต่อวัน");
assert.strictEqual(s(T("real_fa_hard"), 11.169999, {}), "เตือนผิดในวันที่ไม่มีเหตุการณ์ 11.17 ครั้ง");
assert.strictEqual(s(T("real_fa_hard"), 0, {}), "เตือนผิดในวันที่ไม่มีเหตุการณ์ 0 ครั้ง");
const pair = T("ae_vs_baseline.iforest");
assert.strictEqual(s(pair, 0.2, { ci: [0.1, 0.3] }), "เทียบกับวิธีพื้นฐาน: ระบบนี้ดีกว่าวิธีนี้");
assert.strictEqual(s(pair, 0.05, { ci: [-0.1, 0.2] }), "เทียบกับวิธีพื้นฐาน: ไม่ต่างกันอย่างมีนัยสำคัญ");
assert.strictEqual(s(pair, -0.17, { ci: [-0.222, -0.121] }), "เทียบกับวิธีพื้นฐาน: ระบบนี้แย่กว่าวิธีนี้");
assert.strictEqual(s(T("ae_vs_baseline.pca"), 0.075, { ci: [0.035, 0.122] }),
  "เทียบกับวิธีพื้นฐาน: ระบบนี้ดีกว่าวิธีนี้");
// gated pairs follow the report's own significant flag and reason
assert.strictEqual(s(pair, 0.01, { ci: [0.005, 0.02], significant: false }),
  "เทียบกับวิธีพื้นฐาน: ไม่ต่างกันอย่างมีนัยสำคัญ"); // CI above 0 but the gate (effect size) says no
assert.strictEqual(s(pair, 0.2, { ci: [0.1, 0.3], significant: true }),
  "เทียบกับวิธีพื้นฐาน: ระบบนี้ดีกว่าวิธีนี้");
assert.strictEqual(s(pair, -0.17, { ci: [-0.222, -0.121], significant: false }),
  "เทียบกับวิธีพื้นฐาน: ระบบนี้แย่กว่าวิธีนี้");
const few = "ยังตัดสินไม่ได้ มีเหตุการณ์เพียง 3 ครั้ง";
assert.strictEqual(s(pair, 0.3, { ci: [0.1, 0.5], significant: false, reason: few }),
  "เทียบกับวิธีพื้นฐาน: " + few);
const gate = { runs: 5, experiments: {}, paired_bootstrap: { budget: 2, rows: [{
  baseline: "baseline.iforest", diff_mean: 0.01, ci: [0.005, 0.02], n_events: 200,
  significant: false, reason_th: null }] } };
assert.strictEqual(m.targetVerdict(gate, pair).significant, false);
assert.strictEqual(m.targetVerdict(gate, pair).state, "miss");
assert.strictEqual(s(T("latency_p99"), null, {}), "ความเร็วในการเตือน: ยังไม่วัด");
assert.deepStrictEqual(m.RESULT_BADGE, { pass: "ผ่านเป้า", fail: "ยังไม่ถึงเป้า", none: "ยังไม่วัด" });
// nothing measured is never a number in the sentence
for (const t of m.EVAL_TARGETS) {
  const said = s(t, null, { budget: 2 });
  assert.ok(!/\d+(\.\d+)?%|\d+ จาก/.test(said.replace(/ไม่เกิน [\d.]+ ครั้ง/, "")), t.id + " " + said);
  assert.ok(!/[A-Za-z]/.test(said), said);
  assert.ok(!/[A-Za-z]/.test(t.title || ""), t.id);
}
"""


def test_result_sentences(tmp_path):
    _run_motion(tmp_path, "false", RESULT_SENTENCE_BODY)


def test_target_verdicts(tmp_path):
    _run_motion(tmp_path, "false", VERDICT_BODY)


def test_target_verdicts_against_the_real_report(tmp_path):
    rpt = Path(__file__).resolve().parents[2] / "data" / "report.json"
    if not rpt.is_file():
        pytest.skip("data/report.json is not present")
    body = (
        f"const rep = JSON.parse(require('fs').readFileSync({str(rpt)!r}, 'utf8'));\n"
        + r"""
const got = {};
for (const t of m.EVAL_TARGETS) {
  const v = m.targetVerdict(rep, t);
  got[t.id] = [v.state, v.value === null ? null : Math.round(v.value * 1000) / 1000];
}
const want = {
  real_recall: ["miss", 0.739], real_fa: ["pass", 1.65], real_fa_hard: ["miss", 11.17],
  semisyn_pump_burst: ["miss", 0.295], semisyn_pump_stealth: ["miss", 0.351],
  semisyn_wash_pingpong: ["pass", 1],
  "ae_vs_baseline.iforest": ["miss"], "ae_vs_stat.robust_z": ["miss"],
  "ae_vs_baseline.kk": ["miss"],
  "ae_vs_baseline.random": ["reference"], "ae_vs_baseline.pca": ["reference"],
  latency_p99: ["unmeasured", null],
};
for (const [id, [state, value]] of Object.entries(want)) {
  assert.strictEqual(got[id][0], state, id + " " + JSON.stringify(got[id]));
  if (value !== undefined) assert.strictEqual(got[id][1], value, id);
}
"""
    )
    _run_motion(tmp_path, "false", body)


def test_ablation_notes_cell_wraps():
    css = text("styles.css")
    assert re.search(r"td\.notes[^}]*max-width", css)
    js = text("app.js")
    assert 'class: "small muted notes"' in js and "หมายเหตุวิธีวัด" in js
    assert 'el("details"' in js and "uv run idsai report" in js


def test_long_explanations_live_on_about():
    html = text("index.html")
    mon = re.search(r'<section id="page-home".*?</section>', html, re.S).group(0)
    for m in re.finditer(r"<p\b([^>]*)>(.*?)</p>", mon, re.S):
        if 'id="chart-info-body"' in m.group(1):
            continue
        assert len(" ".join(m.group(2).split())) <= 120, m.group(2)[:60]
    about = re.search(r'<aside id="help-drawer".*?</aside>', html, re.S).group(0)
    assert "τ saturated" in about or "τ-saturated" in about
    assert "งบการแจ้งเตือนสูงกว่าอัตราสูงสุดที่ข้อมูลสอบเทียบทำได้" in about
    assert "autocorrelation" in about
    assert "อัตราการแจ้งเตือนจริงอาจสูงกว่างบที่ตั้งไว้" in about


# ---- sign-in, roles, prefs, activity ----


def test_login_and_activity_routes_present():
    html, js = text("index.html"), text("app.js")
    for route in ("#/login", "#/activity"):
        assert route in html + js, route
    ids = set(re.findall(r'\bid="([\w-]+)"', html))
    for i in (
        "page-login",
        "login-form",
        "login-user",
        "login-pass",
        "login-remember",
        "login-error",
        "user-chip",
        "user-name",
        "user-role",
        "btn-logout",
        "page-activity",
        "audit-body",
        "audit-user",
        "audit-action",
        "audit-more",
        "audit-empty",
    ):
        assert i in ids, i
    assert 'data-route="activity"' in html
    for page in ("page-login", "page-activity"):
        assert f'"{page}"' in js, page
    assert 'type="password"' in html and 'autocomplete="current-password"' in html
    assert "จำฉันไว้" in html and "ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง" not in html  # the server words the error


def test_login_page_has_no_register_or_reset():
    low = (text("index.html") + text("app.js")).lower()
    for word in ("sign up", "register", "ลืมรหัส"):  # sign-up exists now, behind /api/auth/config
        assert word not in low, word


def test_activity_renders_audit_fields_as_text_only():
    js = text("app.js")
    body = js[js.index("function renderAudit(") : js.index("async function loadAudit(")]
    assert '"href"' not in body and "href:" not in body and "innerHTML" not in body
    assert 'el("td"' in body
    assert 'data-route="activity"' in text("index.html")


def test_mutating_buttons_check_can():
    js = text("app.js")
    control = js[js.index("async function control(") : js.index("function bindReplay(")]
    assert 'can("analyst")' in control and control.index('can("analyst")') < control.index(
        "postJson("
    )
    fb = js[js.index("function feedbackCard(") : js.index("async function drawDetailChart(")]
    assert 'can("analyst")' in fb and fb.index('can("analyst")') < fb.index("postJson(")
    rt = js[js.index("async function startSimulation(") : js.index("function addInjection(")]
    assert 'can("analyst")' in rt and rt.index('can("analyst")') < rt.index("postJson(")
    gates = js[js.index("function applyRoleGates(") :]
    assert "ต้องเป็นผู้วิเคราะห์ขึ้นไป" in js and "title" in gates[:1500]


def test_401_goes_to_login_with_next():
    js = text("app.js")
    body = js[js.index("async function api(") : js.index("function postJson(")]
    assert "401" in body and "sessionLost(" in body
    assert "/api/auth/login" in body  # a failed sign-in must not bounce back to itself


AUTH_BODY = r"""
const s = m.safeNext;
assert.strictEqual(s("#/eval"), "#/eval");
assert.strictEqual(s("#/alerts/abc%20d"), "#/alerts/abc%20d");
for (const bad of ["https://x", "//x", "", null, undefined, "eval", "javascript:alert(1)",
  "#/login?next=%23%2Fx", "#/\nx", 42]) {
  assert.strictEqual(s(bad), "#/home", String(bad));
}
"""

CAN_BODY = r"""
m.setMe(null);
assert.strictEqual(m.can("viewer"), false);
for (const [role, want] of [
  ["viewer", [true, false, false]],
  ["analyst", [true, true, false]],
  ["admin", [true, true, true]],
]) {
  m.setMe({ role });
  const got = ["viewer", "analyst", "admin"].map((n) => m.can(n));
  assert.deepStrictEqual(got, want, role);
}
m.setMe({ role: "admin" });
assert.strictEqual(m.can("root"), false);
m.setMe({ role: "root" });
assert.strictEqual(m.can("viewer"), false);
"""

PREFS_HEAD = r"""
const assert = require("assert");
globalThis.matchMedia = () => ({ matches: false });
const m = require(process.argv[2]);
"""
PREFS_BODY = r"""
const store = {};
globalThis.window = { localStorage: {
  getItem: (k) => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); } } };
const calls = [];
globalThis.fetch = async (path, opts) => {
  calls.push([path, opts]); return { ok: true, status: 200, json: async () => ({}) }; };
(async () => {
  m.setMe({ username: "local", role: "admin", auth_enabled: false, prefs: {} });
  m.savePrefs({ symbol: "ETHUSDT" });
  assert.strictEqual(store["idsai.symbol"], "ETHUSDT");
  await new Promise((r) => setTimeout(r, 700));
  assert.strictEqual(calls.length, 0, "auth off never calls the server");
  m.setMe({ username: "ann", role: "viewer", auth_enabled: true, prefs: {} });
  m.savePrefs({ theme: "light" });
  m.savePrefs({ eval_budget: 2 });
  assert.strictEqual(calls.length, 0, "debounced");
  await new Promise((r) => setTimeout(r, 700));
  assert.strictEqual(calls.length, 1);
  assert.strictEqual(calls[0][0], "/api/me/prefs");
  assert.strictEqual(calls[0][1].method, "PUT");
  assert.deepStrictEqual(JSON.parse(calls[0][1].body), { theme: "light", eval_budget: 2 });
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_next_param_only_accepts_hash_routes(tmp_path):
    _run_motion(tmp_path, "false", AUTH_BODY)


def test_can_matches_role_order(tmp_path):
    _run_motion(tmp_path, "false", CAN_BODY)


def test_prefs_save_is_debounced_and_local_when_auth_is_off(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "prefs.js"
    script.write_text(
        PREFS_HEAD + PREFS_BODY,
        encoding="utf-8",
    )
    r = subprocess.run(
        [node, str(script), str(WEB_DIR / "app.js")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_auth_off_keeps_todays_flow():
    js = text("app.js")
    assert "auth_enabled" in js
    html = text("index.html")
    chip = re.search(r'<details id="user-chip"[^>]*>', html)
    assert chip and "hidden" in chip.group(0)  # only shown once /api/me says auth is on
    login = re.search(r'<section id="page-login"[^>]*>', html)
    assert login and "hidden" in login.group(0)


SESSION_LOST_HEAD = r"""
const assert = require("assert");
globalThis.matchMedia = () => ({ matches: false });
const m = require(process.argv[2]);
globalThis.document = { getElementById: () => null, body: { classList: { toggle() {} } } };
globalThis.location = { hash: "#/eval" };
const reply = (status) => async () => ({
  ok: status < 400, status, json: async () => ({ detail: "กรุณาเข้าสู่ระบบ" }) });
"""

SESSION_LOST_BODY = r"""
(async () => {
  // a 401 mid-session forgets the user and lands on the sign-in route with next kept
  m.setMe({ username: "ann", role: "viewer", auth_enabled: true, prefs: {} });
  globalThis.fetch = reply(401);
  await assert.rejects(() => m.api("/api/experiments"), (e) => e.status === 401);
  assert.strictEqual(m.getMe(), null, "stale user must be cleared or route() bounces back");
  assert.strictEqual(location.hash, "#/login?next=%23%2Feval");
  // already on the sign-in route: a further 401 does not rewrite it (no next chain)
  await assert.rejects(() => m.api("/api/alerts"));
  assert.strictEqual(location.hash, "#/login?next=%23%2Feval");
  // a failed sign-in is not a lost session
  m.setMe({ role: "viewer", auth_enabled: true });
  location.hash = "#/login";
  await assert.rejects(() => m.api("/api/auth/login", { method: "POST" }));
  assert.notStrictEqual(m.getMe(), null);
  // WS close 4401: no reconnect, user cleared, sign-in route;
  // other codes keep the socket for the retry loop
  location.hash = "#/alerts";
  const ws = {};
  m.setWs(ws);
  m.onWsClose(ws, 4401);
  assert.strictEqual(m.getWs(), null);
  assert.strictEqual(m.getMe(), null);
  assert.strictEqual(location.hash, "#/login?next=%23%2Falerts");
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_lost_session_routes_to_login_and_ws_4401_stops_reconnecting(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "lost.js"
    script.write_text(SESSION_LOST_HEAD + SESSION_LOST_BODY, encoding="utf-8")
    r = subprocess.run(
        [node, str(script), str(WEB_DIR / "app.js")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr
    js = text("app.js")
    close = js[js.index("function onWsClose(") : js.index("function scheduleReconnect(")]
    assert "4401" in close and close.index("4401") < close.index("scheduleReconnect()")
    enter = js[js.index("async function enterApp(") : js.index("async function boot(")]
    assert "if (!state.ws) connect();" in enter  # signing in again reopens the socket


def test_login_form_posts_so_a_credential_never_reaches_the_url():
    form = re.search(r'<form id="login-form"[^>]*>', text("index.html")).group(0)
    assert 'method="post"' in form


def test_feedback_form_uses_the_session_user_when_auth_is_on():
    js = text("app.js")
    body = js[js.index("function feedbackCard") :]
    body = body[: body.index("\n}\n")]
    assert "state.me.username" in body  # the analyst is the signed-in user, not a typed name
    assert "authOn()" in body


RESTART_BODY = r"""
const S = 1e6;
const pending = { symbol: "X", t_start_us: 1030 * S, t_end_us: 1150 * S, known: new Map(),
  detected: null };
const hit = { symbol: "X", t_start_us: 1030 * S, t_end_us: 1150 * S, known: new Map(),
  detected: { alert_id: "a1", eventS: 5, wallS: 1 } };
assert.strictEqual(m.injectionStatus(pending, 1010 * S), "pending");
m.restartRuns([pending, hit]);
assert.strictEqual(pending.restarted, true);
assert.ok(!hit.restarted);
assert.strictEqual(m.injectionStatus(pending, 1010 * S), "missed");
assert.strictEqual(m.injectionStatus(pending, null), "missed");
assert.strictEqual(m.simStatusText("missed", pending), "พลาด (replay เริ่มใหม่)");
assert.ok(m.simStatusText("missed", pending).includes("เริ่มใหม่"));
assert.strictEqual(m.injectionStatus(hit, 1010 * S), "detected");
// the restart's seek deletes the round's alerts: a closed run keeps its verdict
assert.strictEqual(m.resetRuns([pending, hit], ["a1"]), false);
assert.strictEqual(m.injectionStatus(hit, 1010 * S), "detected");
"""


def test_replay_restarted_marks_runs_missed(tmp_path):
    _run_motion(tmp_path, "false", RESTART_BODY)


def test_on_alert_handles_replay_restarted():
    js = text("app.js")
    body = js.split("function onAlert(data)")[1].split("\n}\n")[0]
    assert '"replay_restarted"' in body and "restartRuns(" in body
    check = js.split("function checkInjections()")[1].split("\n}\n")[0]
    assert "closed" in check


FRAMED_BODY = r"""
const url = "https://x.hf.space/#/login?next=%23%2Falerts";
const box = () => ({ hidden: true });
const link = () => ({ href: "#" });
// opened directly: no hint, the link is left alone
const top = { location: { href: url } };
top.top = top;
let b = box(), a = link();
assert.strictEqual(m.applyFramedHint(top, b, a), false);
assert.strictEqual(b.hidden, true);
assert.strictEqual(a.href, "#");
// inside another site's frame: the hint shows and links to this very page
const framed = { top: {}, location: { href: url } };
b = box(); a = link();
assert.strictEqual(m.applyFramedHint(framed, b, a), true);
assert.strictEqual(b.hidden, false);
assert.strictEqual(a.href, url);
// a top that throws on access still counts as a frame
const odd = { location: { href: url } };
Object.defineProperty(odd, "top", { get() { throw new Error("blocked"); } });
assert.strictEqual(m.isFramed(odd), true);
"""


def test_framed_login_shows_a_direct_link(tmp_path):
    _run_motion(tmp_path, "false", FRAMED_BODY)


def test_framed_login_hint_markup():
    html, js = text("index.html"), text("app.js")
    m = re.search(r'<p id="login-framed"[^>]*hidden>(.*?)</p>', html, re.S)
    assert m, "no hidden framed hint on the login page"
    assert 'id="login-framed-link"' in m.group(1) and 'target="_top"' in m.group(1)
    assert "โดยตรง" in m.group(1)
    route_fn = js[js.index("function route()") : js.index("function isFramed(")]
    assert 'applyFramedHint(window, $("login-framed"), $("login-framed-link"))' in route_fn


# ---- sign-in page: split layout, a loader until the session is known ----

BOOT_VIEW_BODY = r"""
const v = m.bootView;
const ann = { username: "ann", role: "viewer", auth_enabled: true };
assert.strictEqual(v(null, null), "loading");
assert.strictEqual(v(undefined, undefined), "loading");
assert.strictEqual(v(ann, null), "loading");
assert.strictEqual(v(null, true), "login");
assert.strictEqual(v(ann, true), "app");
assert.strictEqual(v(null, false), "app");
assert.strictEqual(v({ username: "local", role: "admin", auth_enabled: false }, false), "app");
"""


def test_boot_view(tmp_path):
    _run_motion(tmp_path, "false", BOOT_VIEW_BODY)


def test_boot_shows_only_loader_until_me_resolves():
    html = text("index.html")
    pages = re.findall(r'<section\b[^>]*\bclass="[^"]*\bpage\b[^"]*"[^>]*>', html)
    assert len(pages) >= 7, pages
    for tag in pages:
        assert re.search(r"\shidden\b", tag), tag
    for tag in ("header", "footer"):  # nothing but the background and the loader at first
        found = re.search(rf"<{tag}\b[^>]*>", html).group(0)
        assert re.search(r"\shidden\b", found), found
    loader = re.search(r'<[a-z]+\b[^>]*\bid="boot-loader"[^>]*>', html)
    assert loader, "no boot loader"
    assert not re.search(r"\shidden\b", loader.group(0)), loader.group(0)
    css = text("styles.css")
    for body in re.findall(r"(?m)^[^{}\n]*(?:#boot-loader|\.boot-loader)\s*\{([^}]*)\}", css):
        assert "display: none" not in body and "visibility: hidden" not in body
    js = text("app.js")
    boot = js[js.index("async function boot(") :]
    assert "bootView(" in boot[: boot.index("\n}\n")]


def test_login_markup():
    html = text("index.html")
    m = re.search(r'<section id="page-login"[^>]*>(.*?)</section>', html, re.S)
    assert m, "no sign-in page"
    page = m.group(1)
    assert 'class="login-hero"' in page and "login-card" in page
    assert page.index('class="login-hero"') < page.index('id="login-form"')
    hero = page[page.index('class="login-hero"') : page.index('id="login-form"')]
    desc = re.search(r'<p class="sr-only" id="login-desc">(.*?)</p>', hero, re.S)
    assert desc and " ".join(desc.group(1).split()) == (
        "กล้องวงจรปิดของตลาดคริปโต เตือนเมื่อการซื้อขายผิดปกติทางสถิติ"
    )
    assert "login-tagline" not in html  # the visible tagline is gone
    graph = re.search(r'<svg class="login-graph"[^>]*>', hero)
    assert graph and 'aria-hidden="true"' in graph.group(0)
    assert "<ul" not in hero and "<ol" not in hero and "<img" not in hero
    button = re.search(r'<button id="login-submit"[^>]*>(.*?)</button>', page, re.S)
    assert button and button.group(1).strip() == "เข้าสู่ระบบ"
    assert 'type="submit"' in button.group(0) and "primary" in button.group(0)
    remember = re.search(r'<input id="login-remember"[^>]*>\s*<span>(.*?)</span>', page, re.S)
    assert remember and remember.group(1).strip() == "จำฉันไว้"
    for i in ("login-user", "login-pass", "login-error", "login-framed", "login-framed-link"):
        assert f'id="{i}"' in page, i
    for word in ("ยินดีต้อนรับ", "ขับเคลื่อนด้วย", "อัจฉริยะ", "ล้ำสมัย", "ทรงพลัง"):
        assert word not in html + text("app.js"), word


def test_login_graph_is_flat_and_the_phone_layout_keeps_the_form_first():
    css = text("styles.css").replace("\r\n", "\n")
    for rule in (".lg-price", ".lg-limit", ".lg-hot", ".lg-lock", ".lg-corner"):
        assert rule in css, rule
    assert re.search(r"\.lg-limit\s*\{[^}]*stroke-dasharray", css)  # the dashed limit line
    # the red segment and the lock box show only while locked (they rest hidden)
    assert re.search(r"\.lg-hot\s*\{[^}]*opacity:\s*0", css)
    assert re.search(r"\.lg-lock\s*\{[^}]*opacity:\s*0", css)
    assert re.search(r"\.is-locked \.lg-hot, \.is-locked \.lg-lock\s*\{[^}]*opacity:\s*1", css)
    narrow = re.search(r"@media \(max-width: 720px\) \{(.*?)\n\}", css, re.S).group(1)
    assert re.search(r"\.login-chart[^{]*\{[^}]*display:\s*none", narrow)
    assert re.search(r"#page-login[^{]*\{[^}]*grid-template-columns:\s*minmax\(0, 1fr\)", narrow)


BOOT_RETRY_BODY = r"""
const t = m.bootRetryText;
const NO_ANSWER = "ยังติดต่อเซิร์ฟเวอร์ไม่ได้ กำลังลองใหม่";
assert.strictEqual(t(null), NO_ANSWER);
assert.strictEqual(t({}), NO_ANSWER);
assert.strictEqual(t({ status: 502 }), "เซิร์ฟเวอร์ตอบกลับผิดพลาด (รหัส 502) กำลังลองใหม่");
assert.strictEqual(t({ status: 403 }), "เซิร์ฟเวอร์ตอบกลับผิดพลาด (รหัส 403) กำลังลองใหม่");
assert.strictEqual(t({ answered: true }), "เซิร์ฟเวอร์ตอบกลับผิดพลาด กำลังลองใหม่");
const d = m.bootRetryDelay;
const want = [3000, 6000, 12000, 24000, 30000, 30000, 30000];
assert.deepStrictEqual([0, 1, 2, 3, 4, 5, 50].map(d), want);
assert.strictEqual(d(-1), 3000);
assert.strictEqual(d(undefined), 3000);
assert.strictEqual(d(1e6), 30000);
"""


def test_boot_retry_text_and_backoff(tmp_path):
    _run_motion(tmp_path, "false", BOOT_RETRY_BODY)


LOAD_ME_BODY = r"""
console.warn = () => {};
const answer = (status, body) => async () => ({ ok: status < 400, status, json: async () => body });
(async () => {
  // a 200 without an account is unknown, never "sign-in is off"
  for (const body of [null, "x", [], 7]) {
    globalThis.fetch = answer(200, body);
    assert.strictEqual(await m.loadMe(), null, JSON.stringify(body));
    assert.strictEqual(m.getMe(), null);
    assert.deepStrictEqual(m.getBootError(), { answered: true });
    assert.strictEqual(m.bootView(m.getMe(), null), "loading");
  }
  globalThis.fetch = answer(502, { detail: "bad gateway" });
  assert.strictEqual(await m.loadMe(), null);
  assert.deepStrictEqual(m.getBootError(), { status: 502 });
  globalThis.fetch = async () => { throw new TypeError("Failed to fetch"); };
  assert.strictEqual(await m.loadMe(), null);
  assert.deepStrictEqual(m.getBootError(), {});
  globalThis.fetch = answer(401, { detail: "กรุณาเข้าสู่ระบบ" });
  assert.strictEqual(await m.loadMe(), true);
  assert.strictEqual(m.getBootError(), null);
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_load_me_tells_unknown_from_auth_off(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "loadme.js"
    script.write_text(SESSION_LOST_HEAD + LOAD_ME_BODY, encoding="utf-8")
    r = subprocess.run(
        [node, str(script), str(WEB_DIR / "app.js")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr
    js = text("app.js")
    load = js[js.index("async function loadMe(") : js.index("function showView(")]
    assert "console.warn" in load and "e.status" in load
    boot = js[js.index("async function boot(") :]
    boot = boot[: boot.index("\n}\n")]
    assert "bootRetryDelay(" in boot and "bootRetryText(" in boot and "3000)" not in boot


def test_help_route_waits_for_the_app_view():
    js = text("app.js")
    route_fn = js[js.index("function route()") : js.index("function isFramed(")]
    head = route_fn[: route_fn.index("const r = parseRoute();")]
    assert "openHelp()" in head and 'state.view === "app"' in head and "pendingHelp = true" in head
    enter = js[js.index("async function enterApp(") : js.index("async function boot(")]
    assert "state.pendingHelp" in enter and "openHelp()" in enter


# ---- home: hero status, speed chips, first sentence, viewer gates ----

HERO_BODY = r"""
const S = 1e6;
const now = 10000 * S;
const h = (o) => m.heroStatus({ nowUs: now, alerts: [], f: null, tau: null, auditor: "ok",
  symbol: "STEEMBTC", ...o });
assert.strictEqual(m.HERO_WATCH_RATIO, 0.8);
assert.strictEqual(m.HERO_RECENT_US, 30 * 60 * S);
let r = h({});
assert.deepStrictEqual(r, { level: "normal", title: "ตลาดปกติ",
  line: "ไม่มีแจ้งเตือนใน 30 นาทีล่าสุด", alertId: null });
assert.strictEqual(h({ f: 0.79, tau: 1 }).level, "normal");
r = h({ f: 0.8, tau: 1 });
assert.strictEqual(r.level, "watch");
assert.strictEqual(r.title, "กำลังเฝ้าระวัง");
assert.strictEqual(r.line, "ระดับความผิดปกติใกล้เส้นเตือน");
r = h({ auditor: "warn" });
assert.strictEqual(r.level, "watch");
assert.strictEqual(r.line, "ระบบตรวจตัวเองพบจุดที่ควรดู");
assert.strictEqual(r.alertId, null);
// 16:42 UTC on some day, exactly 30 min before now
const at = 3 * 86400 * S + (16 * 3600 + 42 * 60) * S;
const edge = { alert_id: "a-edge", symbol: "STEEMBTC", ts_event_us: at };
r = m.heroStatus({ nowUs: at + 30 * 60 * S, alerts: [edge], f: null, tau: null, auditor: "ok",
  symbol: "STEEMBTC" });
assert.deepStrictEqual(r, { level: "alert", title: "พบความผิดปกติทางสถิติ",
  line: "ระบบพบรูปแบบการซื้อขายที่ต่างจากปกติของ STEEMBTC เมื่อ 23:42 น.", alertId: "a-edge" });
// an alert after the clock (e.g. just before a seek's reset lands) is not "recent"
r = m.heroStatus({ nowUs: at - 1, alerts: [edge], f: null, tau: null, auditor: "ok", symbol: "X" });
assert.strictEqual(r.level, "normal");
// F at or past the warning line says so
assert.strictEqual(h({ f: 1, tau: 1 }).line, "ระดับความผิดปกติข้ามเส้นเตือน");
assert.strictEqual(h({ f: 0.9, tau: 1 }).line, "ระดับความผิดปกติใกล้เส้นเตือน");
r = m.heroStatus({ nowUs: at + 30 * 60 * S + 1, alerts: [edge], f: 0.1, tau: 1, auditor: "ok",
  symbol: "STEEMBTC" });
assert.strictEqual(r.level, "normal");
// both hold: alert wins, and the newest recent alert is the one named
const older = { alert_id: "a-old", symbol: "STEEMBTC", ts_event_us: now - 20 * 60 * S };
const newer = { alert_id: "a-new", symbol: "STEEMBTC", ts_event_us: now - 5 * 60 * S };
r = h({ alerts: new Map([["a-old", older], ["a-new", newer]]).values(), f: 5, tau: 1,
  auditor: "warn" });
assert.strictEqual(r.level, "alert");
assert.strictEqual(r.alertId, "a-new");
// nulls never throw
for (const o of [{ nowUs: null }, { nowUs: undefined, f: undefined, tau: undefined },
  { alerts: null }, { alerts: undefined, auditor: undefined }, { nowUs: null, alerts: [newer] }]) {
  assert.strictEqual(typeof m.heroStatus({ ...o }).level, "string");
  assert.strictEqual(typeof h(o).level, "string");
}
assert.strictEqual(m.heroStatus({ nowUs: null, alerts: [newer], f: 2, tau: 1 }).level, "watch");
assert.deepStrictEqual(m.SPEED_CHIPS, [{ label: "1×", v: 1 }, { label: "10×", v: 10 },
  { label: "60×", v: 60 }, { label: "เร็วสุด", v: 0 }]);
"""

FIRST_SENTENCE_BODY = r"""
const f = m.firstSentence;
assert.strictEqual(f(""), "");
assert.strictEqual(f(null), "");
assert.strictEqual(f(undefined), "");
assert.strictEqual(f("ราคาขึ้นเร็ว. ปริมาณสูง."), "ราคาขึ้นเร็ว");
assert.strictEqual(f("ราคาขึ้นเร็ว"), "ราคาขึ้นเร็ว");
// sentences joined with "; ", and a decimal point is never a sentence end
const ex = "ราคาขึ้นเร็วกว่าปกติ 3.5 เท่า; ปริมาณซื้อขายสูง; ค่า 1.2 ต่ำ";
assert.strictEqual(f(ex), "ราคาขึ้นเร็วกว่าปกติ 3.5 เท่า");
assert.strictEqual(f("  a   b.  c"), "a b");
const long = "ก".repeat(200);
assert.strictEqual(f(long).length, 120);
assert.ok(f(long).endsWith("…"));
assert.strictEqual(f("ข".repeat(120)), "ข".repeat(120));
"""

GATES_HEAD = r"""
const assert = require("assert");
globalThis.matchMedia = () => ({ matches: false });
const m = require(process.argv[2]);
const nodes = {};
const chips = [0, 1, 2, 3].map(() => ({ disabled: false, title: "",
  removeAttribute(k) { this[k] = ""; } }));
const node = (id) => (nodes[id] ||= { id, disabled: false, hidden: false, textContent: "",
  title: "", removeAttribute(k) { this[k] = ""; }, setAttribute(k, v) { this[k] = v; },
  querySelectorAll: () => (id === "replay-bar" ? chips : []) });
globalThis.document = { getElementById: node, querySelectorAll: () => [],
  body: { classList: { toggle() {} } } };
"""

GATES_BODY = r"""
m.setMe({ username: "v", role: "viewer", auth_enabled: true });
m.applyRoleGates();
for (const id of ["btn-play", "seek-input", "btn-seek"]) {
  assert.strictEqual(nodes[id].disabled, true, id);
}
for (const c of chips) assert.strictEqual(c.disabled, true);
assert.strictEqual(nodes["replay-reason"].hidden, false);
assert.strictEqual(nodes["replay-reason"].textContent, "เฉพาะผู้วิเคราะห์ขึ้นไปที่ควบคุมได้");
m.setMe({ username: "a", role: "analyst", auth_enabled: true });
m.applyRoleGates();
for (const id of ["btn-play", "seek-input", "btn-seek"]) {
  assert.strictEqual(nodes[id].disabled, false, id);
}
for (const c of chips) assert.strictEqual(c.disabled, false);
assert.strictEqual(nodes["replay-reason"].hidden, true);
assert.ok(nodes["btn-play"].title.includes("(กดแป้นเว้นวรรค)"), nodes["btn-play"].title);
console.log("ok");
"""


def test_hero_status_rules(tmp_path):
    _run_motion(tmp_path, "false", HERO_BODY)


def test_first_sentence(tmp_path):
    _run_motion(tmp_path, "false", FIRST_SENTENCE_BODY)


def test_hero_and_replay_gates_viewer(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "gates.js"
    script.write_text(GATES_HEAD + GATES_BODY, encoding="utf-8")
    r = subprocess.run(
        [node, str(script), str(WEB_DIR / "app.js")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


THAI_TIME_BODY = r"""
const S = 1e6;
const t = Date.UTC(2021, 0, 18, 16, 30, 5) * 1000;
assert.strictEqual(m.fmtThaiTime(t), "23:30 น.");
assert.strictEqual(m.fmtThaiTime(t, true), "23:30:05 น.");
// 20:00 UTC is already the next Thai day
assert.strictEqual(m.fmtThaiTime(Date.UTC(2021, 0, 18, 20, 0) * 1000), "03:00 น.");
assert.strictEqual(m.fmtThaiTime(null), "–");
assert.strictEqual(m.fmtThaiTime(undefined, true), "–");
"""


def test_thai_time(tmp_path):
    _run_motion(tmp_path, "false", THAI_TIME_BODY)


RAIL_BODY = r"""
const tax = JSON.parse(require("fs").readFileSync(process.argv[3], "utf-8"));
const ids = [];
for (const [id, t] of Object.entries(tax)) {
  ids.push(id);
  for (const sub of t.sub_techniques || []) ids.push(sub.id);
}
ids.push("MM-T999", "", null);
for (const tax2 of [tax, null]) {
  for (const id of ids) {
    const text = m.railHeadline({ technique_id: id, symbol: "STEEMBTC",
      ts_event_us: Date.UTC(2021, 0, 18, 16, 30) * 1000 }, tax2);
    for (const bad of ["MM-T", "MT-T", "UTC"]) assert.ok(!text.includes(bad), text);
    assert.ok(!/[A-Za-z]/.test(text.replace("STEEMBTC", "")), text);
    assert.ok(text.includes("STEEMBTC") && text.endsWith("23:30 น."), text);
  }
}
const pump = m.railHeadline({ technique_id: "MM-T001", symbol: "X", ts_event_us: 0 }, tax);
assert.ok(pump.includes("รูปแบบคล้าย"), pump);
"""


def test_rail_headline_is_plain_thai(tmp_path, client):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    tax = tmp_path / "tax.json"
    tax.write_text(json.dumps(client.get("/api/taxonomy").json()), encoding="utf-8")
    script = tmp_path / "rail.js"
    script.write_text(MOTION_JS % ("false", RAIL_BODY), encoding="utf-8")
    r = subprocess.run(
        [node, str(script), str(WEB_DIR / "app.js"), str(tax)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr
    js = text("app.js")
    rail = js[js.index("function renderRail(") :]
    rail = rail[: rail.index("\n}\n")]
    assert "railHeadline(" in rail and "explanation_th" not in rail and "technique_id" not in rail


def test_home_markers_carry_no_text():
    js = text("app.js")
    body = js[js.index("function renderMarkers(") :]
    body = body[: body.index("\n}\n")]
    assert "text:" not in body and "technique_id" not in body


# ---- alerts: cards, filters, plain detail, verdict buttons, toasts ----

# a small fake DOM: enough for el(), clear() and the render functions; app.js is required before
# `document` exists, so it exports its helpers instead of booting
DOM_HEAD = r"""
const assert = require("assert");
globalThis.matchMedia = () => ({ matches: %s });
const m = require(process.argv[2]);
class FakeNode {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.children = [];
    this.attrs = {};
    this.style = {};
    this.dataset = {};
    this.parentNode = null;
    this.className = "";
    this.hidden = false;
    this.disabled = false;
    this.title = "";
    this._text = "";
  }
  get firstChild() { return this.children[0] || null; }
  get isConnected() { return true; }
  appendChild(c) {
    if (c.parentNode) c.parentNode.removeChild(c);
    c.parentNode = this;
    this.children.push(c);
    return c;
  }
  removeChild(c) {
    const i = this.children.indexOf(c);
    if (i >= 0) this.children.splice(i, 1);
    c.parentNode = null;
    return c;
  }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  replaceWith(n) {
    const p = this.parentNode;
    if (!p) return;
    p.children[p.children.indexOf(this)] = n;
    n.parentNode = p;
    this.parentNode = null;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  hasAttribute(k) { return k in this.attrs; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(type, f) { ((this.listeners ||= {})[type] ||= []).push(f); }
  click() { for (const f of (this.listeners && this.listeners.click) || []) f({}); }
  get classList() {
    const n = this;
    const list = () => n.className.split(/\s+/).filter(Boolean);
    return {
      contains: (c) => list().includes(c),
      add: (c) => { if (!list().includes(c)) n.className = [...list(), c].join(" "); },
      remove: (c) => { n.className = list().filter((x) => x !== c).join(" "); },
      toggle: (c, on) => {
        const want = on === undefined ? !list().includes(c) : !!on;
        const rest = list().filter((x) => x !== c);
        n.className = (want ? [...rest, c] : rest).join(" ");
        return want;
      },
    };
  }
  get textContent() {
    return this.tagName === "#TEXT" ? this._text : this.children.map((c) => c.textContent).join("");
  }
  set textContent(v) {
    this.children = [];
    if (this.tagName === "#TEXT") this._text = String(v);
    else if (String(v) !== "") this.appendChild(textNode(v));
  }
  querySelectorAll() { return []; }
  querySelector() { return null; }
  focus() {}
}
function textNode(v) {
  const t = new FakeNode("#text");
  t._text = String(v);
  return t;
}
const nodes = {};
globalThis.Node = FakeNode;
globalThis.getComputedStyle = () => ({ getPropertyValue: () => "" });
globalThis.window = { localStorage: { getItem: () => null, setItem() {} } };
globalThis.location = { hash: "#/alerts" };
globalThis.document = {
  createElement: (t) => new FakeNode(t),
  createTextNode: textNode,
  createElementNS: (ns, t) => new FakeNode(t),
  getElementById: (id) => (nodes[id] ||= Object.assign(new FakeNode("div"), { id })),
  querySelectorAll: () => [],
  documentElement: new FakeNode("html"),
  body: new FakeNode("body"),
};
const timers = [];
globalThis.setTimeout = (f, ms) => { timers.push({ f, ms }); return timers.length; };
globalThis.clearTimeout = () => {};
const walk = (n, pred, out = []) => {
  if (pred(n)) out.push(n);
  for (const c of n.children) walk(c, pred, out);
  return out;
};
const tick = () => new Promise((r) => setImmediate(r));
"""

FILTER_BODY = r"""
const S = 1e6;
const v = (verdict, ts) => ({ alert_id: "x", verdict, analyst: "ann", ts_us: ts });
const list = [
  { alert_id: "a", ts_event_us: 1 * S, feedback: [] },
  { alert_id: "b", ts_event_us: 4 * S, feedback: [v("tp", 1)] },
  { alert_id: "c", ts_event_us: 3 * S, feedback: [v("tp", 1), v("fp", 2)] },
  { alert_id: "d", ts_event_us: 2 * S, feedback: [v("fp", 1), v("unsure", 2)] },
  { alert_id: "e", ts_event_us: 5 * S },
];
const ids = (k) => m.filterAlerts(list, k).map((a) => a.alert_id);
assert.deepStrictEqual(ids("all"), ["e", "b", "c", "d", "a"]);
assert.deepStrictEqual(ids("open"), ["e", "a"]);
assert.deepStrictEqual(ids("tp"), ["b"]);
assert.deepStrictEqual(ids("fp"), ["c"]);  // the latest verdict counts, not the first
assert.deepStrictEqual(ids("nope"), ["e", "b", "c", "d", "a"]);
assert.deepStrictEqual(list.map((a) => a.alert_id), ["a", "b", "c", "d", "e"]);  // not mutated
// "latest" is by time, whatever order the rows came in
const late = [{ alert_id: "f", ts_event_us: 1, feedback: [v("fp", 9), v("tp", 3)] }];
assert.deepStrictEqual(m.filterAlerts(late, "fp").map((a) => a.alert_id), ["f"]);
assert.deepStrictEqual(m.ALERT_FILTERS, [
  { key: "all", label: "ทั้งหมด" }, { key: "open", label: "ยังไม่ตรวจ" },
  { key: "tp", label: "ผิดปกติจริง" }, { key: "fp", label: "เตือนผิด" }]);
assert.deepStrictEqual(m.VERDICT_TH, { tp: "ผิดปกติจริง", fp: "เตือนผิด", unsure: "ไม่แน่ใจ" });
console.log("ok");
"""


def _run_dom(tmp_path, reduced, body, *args):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "dom.js"
    script.write_text(DOM_HEAD % reduced + body, encoding="utf-8")
    r = subprocess.run(
        [node, str(script), str(WEB_DIR / "app.js"), *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=tmp_path,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr + r.stdout


HUD_MARK_BODY = r"""
FakeNode.prototype.querySelector = function (sel) {
  const hit = walk(this, (n) => n !== this && (sel[0] === "." ? n.classList.contains(sel.slice(1))
    : n.tagName === sel.toUpperCase()));
  return hit[0] || null;
};
const brackets = (n) => walk(n, (x) => x.classList.contains("hud-br"));
const box = document.createElement("div");
box.className = "hud";
m.hudMark(box);
m.hudMark(box); // marking twice never adds more
assert.strictEqual(brackets(box).length, 4);
const corners = brackets(box).map((b) => b.className.split(" ")[1]);
assert.deepStrictEqual(corners, ["tl", "tr", "bl", "bb"]);
assert.ok(brackets(box).every((b) => b.getAttribute("aria-hidden") === "true"));
const det = document.createElement("details");
const sum = document.createElement("summary");
const inner = document.createElement("div");
det.appendChild(sum);
det.appendChild(inner);
m.hudMark(det);
m.hudMark(det);
assert.strictEqual(brackets(sum).length, 4);
assert.strictEqual(brackets(det).length, 4);
assert.strictEqual(brackets(inner).length, 0);
console.log("ok");
"""


def test_hud_mark_is_idempotent_and_details_keep_brackets_in_summary(tmp_path):
    _run_dom(tmp_path, "false", HUD_MARK_BODY)


def test_every_hud_tag_is_hidden_from_screen_readers():
    html = text("index.html")
    for m in re.finditer(r'<span class="hud-tag"[^>]*>', html):
        if 'aria-hidden="true"' in m.group(0):
            continue
        before = html[: m.start()]
        head = before[before.rindex('<div class="hud-head"') :]
        assert 'aria-hidden="true"' in head[: head.index(">")] and "</div>" not in head, m.group(0)


def test_sweep_never_draws_on_the_hud_fill():
    css, js = text("motion.css"), text("motion.js")
    # a .hud uses ::before/::after for its frame and fill, so no motion rule may restyle them
    for prelude, _, _, _ in _css_blocks(css):
        for sel in prelude.split(","):
            if "::after" in sel or "::before" in sel:
                assert "hud" not in sel, sel
    sweep = re.search(r"(?m)^\.fx-sweep\s*\{([^}]*)\}", css).group(1)
    # its own element, not the card
    assert "position: absolute" in sweep and "overflow: hidden" in sweep
    hud = re.search(r"(?m)^\.hud\s*\{([^}]*)\}", text("styles.css")).group(1)
    assert "overflow" not in hud
    fn = _js_function(js, "function addSweep(card)")
    assert "createElement" in fn and "aria-hidden" in fn
    assert 'classList.add("fx-sweep")' not in js and 'replay(cards[i], "fx-sweep")' not in js
    # the hover rule reaches brackets inside a <details> summary too
    assert ".hud:hover > summary > .hud-br.tl" in text("styles.css")


def test_filter_alerts(tmp_path):
    _run_dom(tmp_path, "false", FILTER_BODY)


TOAST_BODY = r"""
(async () => {
  const S = 1e6;
  const at = Date.UTC(2021, 0, 18, 16, 30) * 1000;
  const mk = (id) => ({ alert_id: id, symbol: "STEEMBTC", ts_event_us: at, technique_id: "MM-T001",
    severity: 2, status: "open", window: [at - 60 * S, at] });
  const root = document.getElementById("toast-root");
  m.onAlert(mk("a1"));
  assert.strictEqual(root.children.length, 1);
  const t = root.children[0];
  const said = t.textContent;
  assert.ok(said.includes("STEEMBTC") && said.includes("23:30 น."), said);
  assert.ok(!/MM-T|UTC/.test(t.textContent), t.textContent);
  assert.strictEqual(walk(t, (n) => n.getAttribute("href") === "#/alerts/a1").length, 1);
  assert.ok(!t.classList.contains("slide"), "no slide under reduced motion");
  // an update of an alert already known is not new
  m.onAlert({ ...mk("a1"), status: "updated" });
  assert.strictEqual(root.children.length, 1);
  // it goes after 5 s
  const five = timers.filter((x) => x.ms === 5000);
  assert.strictEqual(five.length, 1);
  five[0].f();
  assert.strictEqual(root.children.length, 0);
  // at most three at once: the oldest makes room
  for (const id of ["b1", "b2", "b3", "b4"]) m.onAlert(mk(id));
  assert.strictEqual(root.children.length, 3);
  const hrefs = root.children.map((c) => walk(c, (n) => n.tagName === "A")[0].getAttribute("href"));
  assert.deepStrictEqual(hrefs, ["#/alerts/b2", "#/alerts/b3", "#/alerts/b4"]);
  // a resync re-reads everything: alerts it brings are not news
  globalThis.fetch = async (path) => ({ ok: true, status: 200, json: async () =>
    (path.startsWith("/api/alerts") ? [mk("c1"), mk("c2"), mk("b1")]
      : path.startsWith("/api/feedback") ? [] : {}) });
  m.onAlert({ event: "resync" });
  for (let i = 0; i < 5; i += 1) await tick();
  assert.ok(m.getAlertIds().includes("c1"));
  assert.strictEqual(root.children.length, 3);
  m.onAlert({ event: "alerts_reset", deleted: ["c1"] });
  for (let i = 0; i < 5; i += 1) await tick();
  assert.ok(!m.getAlertIds().includes("c1"));
  assert.strictEqual(root.children.length, 3);
  // the cards carry the Thai time, never a technique id or UTC
  const list = document.getElementById("alerts-list");
  assert.strictEqual(document.getElementById("alerts-empty").hidden, true);
  assert.ok(!/MM-T|UTC/.test(list.textContent), list.textContent);
  assert.ok(list.textContent.includes("23:30 น."), list.textContent);
  m.onAlert({ event: "alerts_reset", deleted: m.getAlertIds() });
  for (let i = 0; i < 5; i += 1) await tick();
  assert.strictEqual(document.getElementById("alerts-empty").hidden, false);
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""

SLIDE_BODY = r"""
const root = document.getElementById("toast-root");
m.showToast("ข้อความ", null);
assert.strictEqual(root.children.length, 1);
assert.ok(root.children[0].classList.contains("slide"));
assert.strictEqual(walk(root, (n) => n.tagName === "A").length, 0);  // no link without an href
console.log("ok");
"""


def test_new_alert_toasts_once_and_never_on_resync(tmp_path):
    _run_dom(tmp_path, "true", TOAST_BODY)
    _run_dom(tmp_path, "false", SLIDE_BODY)


def test_toast_markup_and_motion():
    html, css = text("index.html"), text("styles.css")
    root = re.search(r'<div id="toast-root"[^>]*>', html)
    assert root and 'aria-live="polite"' in root.group(0)
    assert re.search(r"\.toast\.slide\s*\{[^}]*animation", css)
    reduced = css.split("prefers-reduced-motion: reduce")[1]
    assert "animation: none" in reduced
    banner = re.search(r'<div id="ws-banner"[^>]*>', html).group(0)
    assert "ws-toast" in banner and "hidden" in banner
    js = text("app.js")
    ws = js[js.index("function scheduleReconnect(") :]
    assert 'wsBanner("การเชื่อมต่อหลุด กำลังเชื่อมใหม่…")' in ws[: ws.index("\n}\n")]


def test_alerts_page_markup():
    html = text("index.html")
    page = re.search(r'<section id="page-alerts".*?</section>', html, re.S).group(0)
    for i in ("alerts-filters", "alerts-list", "alerts-empty", "alerts-error"):
        assert f'id="{i}"' in page, i
    empty = re.search(r'<div id="alerts-empty"[^>]*>.*?</div>', page, re.S).group(0)
    assert re.sub(r"<[^>]+>", "", empty).strip() == "ยังไม่มีการแจ้งเตือน ระบบกำลังเฝ้าดูอยู่"
    assert "<table" not in page and "UTC" not in page
    css = text("styles.css")
    assert ALERT_LOW in css
    assert ALERT_MID in css and ALERT_HIGH in css
    # filter chips are flat pills, not glass
    chip = re.search(r"(?m)^\.filter-chip\s*\{([^}]*)\}", css).group(1)
    assert "var(--r-pill)" in chip and "backdrop-filter" not in chip


DETAIL_BODY = r"""
(async () => {
  const fs = require("fs");
  const detail = JSON.parse(fs.readFileSync(process.argv[3], "utf-8"));
  const tax = JSON.parse(fs.readFileSync(process.argv[4], "utf-8"));
  globalThis.fetch = async (path) => ({ ok: true, status: 200, json: async () =>
    (path.startsWith("/api/taxonomy") ? tax : detail) });
  const box = document.getElementById("alert-detail");
  // the running Chief's thresholds (/api/health): ai_mode shift 1 puts the ai layer at 0.001
  m.getState().health = { agreement_p: 0.01, agreement_p_ai: 0.001 };
  for (const role of ["analyst", "viewer"]) {
    m.setMe({ username: "u", role, auth_enabled: true, prefs: {} });
    m.setRoute("alert");
    await m.showAlert(detail.alert_id);
    const techs = walk(box, (n) => n.tagName === "DETAILS" && n.classList.contains("tech"));
    assert.strictEqual(techs.length, 1);
    const tech = techs[0];
    assert.ok(!tech.hasAttribute("open"), "details start closed");
    assert.strictEqual(tech.children[0].tagName, "SUMMARY");
    assert.strictEqual(tech.children[0].textContent, "ดูรายละเอียด");
    const inside = tech.textContent;
    for (const want of ["4.0e-4", "rule.x", "MM-T001", "replay", "UTC"]) {
      assert.ok(inside.includes(want), want);
    }
    assert.ok(walk(tech, (n) => n.textContent === "rule").length >= 1, "the layer is shown");
    // the AI detector gets its neutral Thai label; p = 0.005 agrees for stat, not for the ai layer
    assert.ok(inside.includes("ชั้น AI (IsolationForest)"), inside);
    assert.ok(inside.includes("(ชั้น AI ต้องมี p < 0.001)"), inside);
    const row = (name) =>
      walk(tech, (n) => n.tagName === "TR" && n.children[0].textContent === name)[0];
    assert.strictEqual(row("stat.robust_z").children[3].textContent, "✓");
    assert.strictEqual(row("ai.iforest").children[3].textContent, "");
    // outside the details: plain Thai, no ids, p-values, layers, provenance or UTC
    tech.parentNode.removeChild(tech);
    // the measured history line names its source (docs/ROADMAP.md) and the pairs (BTC): the one
    // plain-view line that may carry Latin letters
    const notes = walk(box, (n) => n.classList.contains("history-note"));
    assert.strictEqual(notes.length, 1);
    assert.ok(notes[0].textContent.includes("ที่มา: ผลเฟส 0 ใน docs/ROADMAP.md"));
    notes[0].parentNode.removeChild(notes[0]);
    const plain = box.textContent;
    for (const bad of ["MM-T", "UTC", "4.0e-4", "rule.x", "replay", "p ≈", "robust", "z_"]) {
      assert.ok(!plain.includes(bad), `${bad} in: ${plain}`);
    }
    assert.ok(!/[A-Za-z]/.test(plain.replaceAll("TESTBTC", "")), plain);
    assert.ok(plain.includes("23:30:05 น."), plain);
    const btns = walk(box, (n) => n.tagName === "BUTTON");
    assert.deepStrictEqual(btns.map((b) => b.textContent), ["ผิดปกติจริง", "เตือนผิด", "ไม่แน่ใจ"]);
    for (const b of btns) assert.strictEqual(b.hasAttribute("disabled"), role === "viewer", role);
  }
  // shift 1: 3 layers can agree, the ai layer below 0.001
  const tech = () => walk(box, (n) => n.tagName === "DETAILS" && n.classList.contains("tech"))[0];
  await m.showAlert(detail.alert_id);
  assert.ok(tech().textContent.includes("2/3 ชั้น มี p < 0.01 (ชั้น AI ต้องมี p < 0.001)"));
  // "exclude": the ai layer is never ticked and only 2 layers can agree
  m.getState().health = { agreement_p: 0.01, agreement_p_ai: 0, agreement_layers: 2 };
  await m.showAlert(detail.alert_id);
  const t = tech();
  assert.ok(t.textContent.includes("2/2 ชั้น มี p < 0.01 (ไม่นับชั้น AI)"), t.textContent);
  const aiRow = walk(t, (n) => n.tagName === "TR" && n.children[0].textContent === "ai.iforest")[0];
  assert.strictEqual(aiRow.children[3].textContent, "");
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_alert_detail_markup(tmp_path, client):
    ts = 1610987405 * 1_000_000  # 2021-01-18 16:30:05 UTC, 23:30:05 Thai time
    alert = Alert(
        alert_id="a1",
        ts_event_us=ts,
        symbol="TESTBTC",
        technique_id="MM-T001",
        severity=2,
        status="open",
        fused_p=0.0004,
        detectors=[
            DetectorRef(name="rule.x", layer="rule", p=0.01, score=1.0),
            DetectorRef(name="stat.robust_z", layer="stat", p=0.005, score=4.0),
            DetectorRef(name="ai.iforest", layer="ai", p=0.005, score=0.6),
        ],
        agreement=2,
        evidence=[("z_quote_vol_60", 7.1, 7.1), ("ret_60", 0.042, 0.5)],
        window=(ts - 60_000_000, ts),
        dedup_key="k",
        suppress_for_s=60,
        config_hash="h",
        model_versions={},
        provenance="replay",
    )
    client.app.state.idsai.store.upsert_alert(alert)
    detail = tmp_path / "detail.json"
    detail.write_text(json.dumps(client.get("/api/alerts/a1").json()), encoding="utf-8")
    tax = tmp_path / "tax.json"
    tax.write_text(json.dumps(client.get("/api/taxonomy").json()), encoding="utf-8")
    _run_dom(tmp_path, "true", DETAIL_BODY, detail, tax)


RESET_KEEPS_VERDICT_BODY = r"""
(async () => {
  const at = Date.UTC(2021, 0, 18, 16, 30) * 1000;
  const mk = () => ({ alert_id: "r1", symbol: "STEEMBTC", ts_event_us: at, technique_id: "MM-T001",
    severity: 2, status: "open", window: [at - 60e6, at] });
  const fb = [{ alert_id: "r1", verdict: "tp", analyst: "ann", ts_us: 5 }];
  globalThis.fetch = async (path) => ({ ok: true, status: 200, json: async () =>
    (path.startsWith("/api/alerts") ? [mk()] : path.startsWith("/api/feedback") ? fb : {}) });
  m.onAlert({ event: "resync" });
  for (let i = 0; i < 5; i += 1) await tick();
  const list = document.getElementById("alerts-list");
  const chip = () =>
    walk(list, (n) => n.classList.contains("verdict-chip")).map((n) => n.textContent);
  assert.deepStrictEqual(chip(), ["ผิดปกติจริง"]);
  // a seek back deletes the alert on the server, but not its verdicts; the replay brings it back
  m.onAlert({ event: "alerts_reset", deleted: ["r1"] });
  for (let i = 0; i < 5; i += 1) await tick();
  assert.deepStrictEqual(m.getAlertIds(), []);
  m.onAlert(mk());
  assert.deepStrictEqual(chip(), ["ผิดปกติจริง"]);
  const all = m.getAlertsWithFeedback();
  assert.deepStrictEqual(m.filterAlerts(all, "tp").map((a) => a.alert_id), ["r1"]);
  assert.deepStrictEqual(m.filterAlerts(all, "open").map((a) => a.alert_id), []);
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_alerts_reset_keeps_verdicts_for_a_replayed_alert(tmp_path):
    _run_dom(tmp_path, "true", RESET_KEEPS_VERDICT_BODY)


def test_ws_toast_dot_does_not_loop():
    css = text("styles.css")
    dot = re.search(r"\.ws-toast::before\s*\{([^}]*)\}", css).group(1)
    assert "animation" not in dot
    for rule in re.findall(r"\.ws-toast[^{]*\{([^}]*)\}", css):
        assert "infinite" not in rule


SAVE_BODY = r"""
(async () => {
  const fs = require("fs");
  const detail = JSON.parse(fs.readFileSync(process.argv[3], "utf-8"));
  let posts = 0;
  let release;
  let postFails = false;
  let getFails = false;
  globalThis.fetch = async (path, opts) => {
    if (opts && opts.method === "POST") {
      posts += 1;
      await new Promise((r) => { release = r; });
      return postFails
        ? { ok: false, status: 500, json: async () => ({ detail: "พัง" }) }
        : { ok: true, status: 201, json: async () => ({}) };
    }
    if (path.startsWith("/api/taxonomy")) return { ok: true, status: 200, json: async () => ({}) };
    if (getFails) return { ok: false, status: 500, json: async () => ({ detail: "อ่านไม่ได้" }) };
    return { ok: true, status: 200, json: async () => detail };
  };
  m.setMe({ username: "ann", role: "analyst", auth_enabled: true, prefs: {} });
  m.setRoute("alert");
  const box = document.getElementById("alert-detail");
  await m.showAlert(detail.alert_id);
  const btns = walk(box, (n) => n.tagName === "BUTTON");
  const status = walk(box, (n) => n.classList.contains("verdict-status"))[0];
  // the POST succeeds, the follow-up read fails: still "saved", never "บันทึกไม่สำเร็จ"
  getFails = true;
  btns[0].click();
  await tick();
  assert.strictEqual(posts, 1);
  for (const b of btns) assert.strictEqual(b.disabled, true, "buttons wait for the save");
  btns[1].click();  // a second click while saving sends nothing
  await tick();
  assert.strictEqual(posts, 1);
  release();
  for (let i = 0; i < 10; i += 1) await tick();
  assert.ok(status.textContent.startsWith("บันทึกแล้ว: ผิดปกติจริง"), status.textContent);
  assert.ok(!status.textContent.includes("ไม่สำเร็จ"), status.textContent);
  for (const b of btns) assert.strictEqual(b.disabled, false);
  assert.strictEqual(btns[0].getAttribute("aria-pressed"), "true");
  // the POST fails: say so, and the buttons come back
  postFails = true;
  btns[1].click();
  await tick();
  release();
  for (let i = 0; i < 10; i += 1) await tick();
  assert.ok(status.textContent.startsWith("บันทึกไม่สำเร็จ"), status.textContent);
  for (const b of btns) assert.strictEqual(b.disabled, false);
  assert.strictEqual(posts, 2);
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_verdict_save_reports_the_post_and_blocks_double_posts(tmp_path, client):
    ts = 1610987405 * 1_000_000
    alert = Alert(
        alert_id="a1",
        ts_event_us=ts,
        symbol="TESTBTC",
        technique_id="MM-T001",
        severity=2,
        status="open",
        fused_p=0.0004,
        detectors=[DetectorRef(name="rule.x", layer="rule", p=0.01, score=1.0)],
        agreement=2,
        evidence=[("z_quote_vol_60", 7.1, 7.1)],
        window=(ts - 60_000_000, ts),
        dedup_key="k",
        suppress_for_s=60,
        config_hash="h",
        model_versions={},
        provenance="replay",
    )
    client.app.state.idsai.store.upsert_alert(alert)
    detail = tmp_path / "detail.json"
    detail.write_text(json.dumps(client.get("/api/alerts/a1").json()), encoding="utf-8")
    _run_dom(tmp_path, "true", SAVE_BODY, detail)


# ---- simulate page ----

SIM_GATES_BODY = r"""
(async () => {
  const cards = m.SIM_CARDS.map((c) => document.getElementById(`sim-${c.family}`));
  const reason = document.getElementById("sim-reason");
  const posts = [];
  const S = 1e6;
  globalThis.fetch = async (path, opts) => {
    if (opts && opts.method === "POST") posts.push({ path, body: JSON.parse(opts.body) });
    return { ok: true, status: 202, json: async () => ({
      scenario: { technique_id: "MM-T001", sub_technique: "burst", duration_s: 120 },
      label: { symbol: "STEEMBTC", t_start_us: 1060 * S, t_end_us: 1180 * S } }) };
  };
  m.bindSimulate();
  // before any health: closed, even for an analyst
  m.setMe({ username: "a", role: "analyst", auth_enabled: true, prefs: {} });
  m.applyRoleGates();
  for (const c of cards) assert.strictEqual(c.disabled, true, "fail closed");
  assert.strictEqual(reason.hidden, false);
  cards[0].click();
  await tick();
  assert.strictEqual(posts.length, 0);
  // simulate cards disabled for viewer
  m.setMe({ username: "v", role: "viewer", auth_enabled: true, prefs: {} });
  m.setMode("replay");
  for (const c of cards) assert.strictEqual(c.disabled, true, "viewer");
  assert.strictEqual(reason.hidden, false);
  assert.strictEqual(reason.textContent, m.SIM_REASON.viewer);
  // an analyst in replay: open, and one click is one POST with the defaults
  m.setMe({ username: "a", role: "analyst", auth_enabled: true, prefs: {} });
  m.applyRoleGates();
  for (const c of cards) assert.strictEqual(c.disabled, false, "analyst");
  assert.strictEqual(reason.hidden, true);
  document.getElementById("rt-region").value = "test";
  document.getElementById("rt-offset").value = "60";
  document.getElementById("rt-symbol").value = "STEEMBTC";
  cards[0].click();
  for (let i = 0; i < 5; i += 1) await tick();
  assert.strictEqual(posts.length, 1);
  assert.strictEqual(posts[0].path, "/api/redteam/inject");
  assert.deepStrictEqual(posts[0].body, m.simulateRequest("pump_burst", null, "STEEMBTC"));
  // the run is a timeline card with three steps
  const runs = document.getElementById("rt-runs");
  assert.strictEqual(runs.children.length, 1);
  const steps = walk(runs, (n) => n.classList.contains("step"));
  assert.strictEqual(steps.length, 3);
  assert.ok(steps[0].textContent.includes("เริ่มแล้ว"), steps[0].textContent);
  assert.ok(steps[1].textContent.includes("กำลังรอระบบ"), steps[1].textContent);
  assert.ok(runs.children[0].textContent.includes("ปั่นเร็ว"));
  const tech = walk(runs, (n) => n.tagName === "DETAILS");
  assert.strictEqual(tech.length, 1);
  assert.ok(tech[0].textContent.includes("UTC"));
  tech[0].parentNode.removeChild(tech[0]);
  assert.ok(!/[A-Za-z]/.test(runs.textContent.replaceAll("STEEMBTC", "")), runs.textContent);
  // simulate cards disabled in live
  m.setMode("live");
  for (const c of cards) assert.strictEqual(c.disabled, true, "live");
  assert.strictEqual(reason.textContent, m.SIM_REASON.live);
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


SIM_ENDED_BODY = r"""
(async () => {
  const cards = m.SIM_CARDS.map((c) => document.getElementById(`sim-${c.family}`));
  const reason = document.getElementById("sim-reason");
  globalThis.fetch = async () => ({ ok: false, status: 409,
    json: async () => ({ detail: "การเล่นย้อนหลังนี้จบแล้ว ต้องเริ่มใหม่" }) });
  m.bindSimulate();
  m.setMe({ username: "a", role: "analyst", auth_enabled: true, prefs: {} });
  m.setMode("replay");
  document.getElementById("rt-offset").value = "60";
  cards[1].click();
  for (let i = 0; i < 5; i += 1) await tick();
  for (const c of cards) assert.strictEqual(c.disabled, true, "ended");
  assert.strictEqual(reason.textContent, m.SIM_REASON.ended);
  // a new replay round opens the cards again
  m.onAlert({ event: "replay_restarted" });
  for (const c of cards) assert.strictEqual(c.disabled, false, "new round");
  assert.strictEqual(reason.hidden, true);
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_simulate_cards_disabled_for_viewer_and_in_live(tmp_path):
    _run_dom(tmp_path, "true", SIM_GATES_BODY)


def test_simulate_cards_close_once_the_replay_ended(tmp_path):
    _run_dom(tmp_path, "true", SIM_ENDED_BODY)


def _css_blocks(css: str):
    """(prelude, depth, body) for every brace block, after a balanced-brace parse."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    stack, out, depth, last = [], [], 0, 0
    for i, ch in enumerate(css):
        if ch == "{":
            prelude = css[last:i].split(";")[-1].split("}")[-1].strip()
            stack.append((prelude, depth, i))
            depth += 1
            last = i + 1
        elif ch == "}":
            assert stack, f"unbalanced closing brace at {i}"
            prelude, d, start = stack.pop()
            out.append((prelude, d, css[start + 1 : i], [p for p, _, _ in stack]))
            depth -= 1
            last = i + 1
    assert not stack, f"unclosed block: {stack[-1][0]}"
    return out


def test_styles_css_blocks_are_balanced_and_motion_is_top_level():
    blocks = _css_blocks(text("styles.css"))
    keyframes = [b for b in blocks if b[0].startswith("@keyframes")]
    assert keyframes
    for prelude, depth, _, parents in keyframes:
        assert depth == 0 and not parents, (prelude, parents)  # never inside an @media
    reduced = [b for b in blocks if "prefers-reduced-motion: reduce" in b[0]]
    assert reduced and all(depth == 0 for _, depth, _, _ in reduced)


def test_only_the_allowed_animations_loop():
    # the status orb, the login line and the REC dot in every panel head (0.5 Hz); the boot
    # spinner is a loading indicator that goes away with the loader, not decoration; the chat
    # button's slow ring and the typing dots are the assistant's (both stop under fx-off)
    allowed = (".hud-rec", ".orb", ".boot-spinner", ".chat-fab", ".chat-dot")
    for prelude, _, body, _ in _css_blocks(text("styles.css")):
        if re.search(r"animation[^;]*infinite", body):
            assert all(sel.strip().startswith(allowed) for sel in prelude.split(",")), prelude
    assert not re.search(r"\.dot[^{]*\{[^}]*animation", text("styles.css"))


SIM_ERROR_BODY = r"""
const err = (status, message) => Object.assign(new Error(message), { status });
const t = m.simErrorText;
assert.strictEqual(t(err(409, "การเล่นย้อนหลังนี้จบแล้ว ต้องเริ่มใหม่")), m.SIM_REASON.ended);
assert.strictEqual(t(err(422, "สถานการณ์จำลองจะจบหลังข้อมูลสุดท้าย ลดค่า offset_s")),
  "เหตุการณ์จะเลยข้อมูลสุดท้าย ลองลดเวลาเริ่มในตั้งค่าขั้นสูง");
assert.strictEqual(t(err(422, "ต้องระบุ symbol ที่รู้จัก")), "ไม่รู้จักเหรียญนี้");
assert.strictEqual(t(err(403, "Red-Team ปิดอยู่ในโหมด LIVE เพราะระบบไม่แก้ไขข้อมูลตลาดจริง")),
  m.SIM_REASON.live);
assert.strictEqual(t(err(403, "สิทธิ์ไม่พอ (ต้องเป็น analyst)")), m.SIM_REASON.viewer);
for (const e of [err(422, "Input should be less than or equal to 3600"), err(500, "boom"),
  err(409, "ไม่มีตัวเล่นย้อนหลังสำหรับฉีดข้อมูลจำลอง"), new Error("Failed to fetch"), null]) {
  const out = t(e);
  assert.strictEqual(out, "เริ่มการทดลองไม่สำเร็จ ลองใหม่อีกครั้ง");
  assert.ok(!/[A-Za-z]/.test(out));
}
"""


def test_simulate_errors_are_plain_thai(tmp_path):
    _run_motion(tmp_path, "false", SIM_ERROR_BODY)


SIM_REOPEN_BODY = r"""
(async () => {
  const cards = m.SIM_CARDS.map((c) => document.getElementById(`sim-${c.family}`));
  const status = document.getElementById("rt-status");
  let mode = "ended";
  globalThis.fetch = async (path) => {
    if (path === "/api/replay/control") return { ok: true, status: 200, json: async () => ({}) };
    if (mode === "ended") return { ok: false, status: 409,
      json: async () => ({ detail: "การเล่นย้อนหลังนี้จบแล้ว ต้องเริ่มใหม่" }) };
    return { ok: false, status: 422,
      json: async () => ({ detail: [{ msg: "Input should be valid" }] }) };
  };
  const warns = [];
  console.warn = (...a) => warns.push(a.join(" "));
  m.bindSimulate();
  m.setMe({ username: "a", role: "analyst", auth_enabled: true, prefs: {} });
  m.setMode("replay");
  const end = async () => {
    cards[0].click();
    for (let i = 0; i < 5; i += 1) await tick();
    for (const c of cards) assert.strictEqual(c.disabled, true, "ended");
  };
  // a successful seek or play reopens the cards; a pause does not
  for (const action of ["seek", "play"]) {
    await end();
    assert.strictEqual(await m.control("pause"), true);
    for (const c of cards) assert.strictEqual(c.disabled, true, "pause keeps it closed");
    assert.strictEqual(await m.control(action, action === "seek" ? 1 : undefined), true);
    for (const c of cards) assert.strictEqual(c.disabled, false, action);
  }
  // a mode change is a new round too
  await end();
  m.setMode("live");
  m.setMode("replay");
  for (const c of cards) assert.strictEqual(c.disabled, false, "mode");
  // any other refusal: plain Thai on screen, the raw text only in the console
  mode = "other";
  cards[0].click();
  for (let i = 0; i < 5; i += 1) await tick();
  assert.strictEqual(status.textContent, "เริ่มการทดลองไม่สำเร็จ ลองใหม่อีกครั้ง");
  assert.ok(warns.some((w) => w.includes("Input should be valid")), warns.join("|"));
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_simulate_cards_reopen_after_seek_play_or_mode_change(tmp_path):
    _run_dom(tmp_path, "true", SIM_REOPEN_BODY)


# ---- results: plain cards, budget chips, committee details folded ----

RESULTS_BODY = r"""
(async () => {
  const cell = (recall, fa, hard, unit, prov) => ({
    provenance: prov, n_runs: 5, n_seeds: 5, n_events: 200, ci_unit: unit,
    mean: { recall_any: recall, recall_correct: 0.4, fa_per_symbol_day: fa,
      fa_per_symbol_day_hard: hard, precision: 0.11, prevalence: 0.0017, ttd_median_s: 5.8 },
    ci: { recall_any: [recall - 0.05, recall + 0.05], recall_correct: [0.3, 0.5] },
    rule_of_three: { recall_any: null, recall_correct: null } });
  const every = (c) => ({ "0.1": c, "0.5": c, "2": c, "10": c });
  const row = (baseline, diff, ci) => ({ baseline, diff_mean: diff, ci, n_events: 200, n_seeds: 5,
    provenance: "REAL", significant: ci[0] > 0, reason_th: null });
  const rep = {
    runs: 500, git_sha: ["abc1234"], config_hash: ["53e3b662ab96"], signatures_sha: ["sig99"],
    notes: ["หมายเหตุหนึ่ง"],
    experiments: {
      real_t001: { full: { "0.1": cell(0.54, 0.1, 1, "event", "REAL"),
        "0.5": cell(0.638, 0.5, 3, "event", "REAL"),
        "2": cell(0.739, 1.6498, 11.17, "event", "REAL"),
        "10": cell(0.808, 6.1, 40, "event", "REAL") } },
      semisyn: { pump_burst: every(cell(0.2955, 0.3, 1, "symbol-day", "SEMI-SYN")),
        pump_stealth: every(cell(0.351, 0.3, 1, "symbol-day", "SEMI-SYN")),
        wash_pingpong: every(cell(1, 0.3, 1, "symbol-day", "SEMI-SYN")) } },
    table_notes: { semisyn: "ไม่นับ 60 run ของ config_hash เก่า (ใช้เฉพาะ config_hash ล่าสุด cfg2)" },
    paired_bootstrap: { budget: 2, metric: "recall_any", notes: [], rows: [
      row("baseline.random", 0.639, [0.57, 0.7]), row("baseline.kk", -0.17, [-0.222, -0.121]),
      row("baseline.iforest", -0.158, [-0.208, -0.111]), row("baseline.pca", 0.075, [0.035, 0.122]),
      row("stat.robust_z", 0.005, [-0.033, 0.043])] },
  };
  globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => rep });
  const saved = [];
  window.localStorage.setItem = (k, v) => saved.push([k, v]);
  await m.showEval();
  const box = document.getElementById("eval-body");
  const isCommittee = (n) => n.tagName === "DETAILS" && n.children[0]
    && n.children[0].tagName === "SUMMARY"
    && n.children[0].textContent === "รายละเอียดสำหรับกรรมการ";
  const committee = walk(box, isCommittee);
  assert.strictEqual(committee.length, 1);
  const det = committee[0];
  assert.ok(!det.hasAttribute("open"), "closed by default");
  // the visible text outside a folded subtree
  const textOutside = (skip) => {
    const go = (n) => (n === skip ? ""
      : n.tagName === "#TEXT" ? n._text : n.children.map(go).join(" "));
    return go;
  };
  const outside = textOutside(det);
  const plain = outside(box);
  assert.ok(!/[A-Za-z]/.test(plain), plain);
  for (const no of ["τ", "53e3b662ab96", "_"]) assert.ok(!plain.includes(no), no);
  // the forest plot, metric ids, config hash, run counts and provenance badges: inside only
  const inside = det.textContent;
  for (const s of ["recall_any", "53e3b662ab96", "500 run", "real_t001", "baseline.iforest",
    "prevalence",     "REAL", "SEMI-SYN", "หมายเหตุวิธีวัด"]) {
    assert.ok(inside.includes(s), s);
  }
  const forest = (n) => n.tagName === "SVG" && /\bforest\b/.test(n.attrs.class || "");
  assert.strictEqual(walk(det, forest).length, 1);
  assert.strictEqual(walk(box, forest).length, 1);
  const prov = (n) => /\bbadge\b/.test(n.className)
    && ["REAL", "SEMI-SYN", "SYN"].includes(n.textContent);
  assert.ok(walk(det, prov).length > 0);
  assert.strictEqual(walk(box, prov).length, walk(det, prov).length);

  // each experiment table carries its own older-config note (report.json table_notes), as text
  const sec = (name) => walk(det, (n) => n.classList.contains("committee-sec")
    && n.children[0] && n.children[0].tagName === "H3" && n.children[0].textContent === name)[0];
  const tableNote = (name) => walk(sec(name), (n) => n.classList.contains("table-note"));
  assert.deepStrictEqual(tableNote("semisyn").map((n) => n.textContent),
    ["ไม่นับ 60 run ของ config_hash เก่า (ใช้เฉพาะ config_hash ล่าสุด cfg2)"]);
  assert.strictEqual(tableNote("real_t001").length, 0);
  // plain cards: one per target, the recall card wide, the rest compact
  const cards = () => walk(box, (n) => n.classList.contains("result-card"));
  const card = (id) => cards().find((c) => c.getAttribute("data-target") === id);
  assert.strictEqual(cards().length, m.EVAL_TARGETS.length);
  const wide = cards().filter((c) => c.classList.contains("result-wide"));
  assert.deepStrictEqual(wide.map((c) => c.getAttribute("data-target")), ["real_recall"]);
  const badge = (id) => walk(card(id), (n) => n.classList.contains("result-badge"))[0];
  const has = (id, s) => assert.ok(card(id).textContent.includes(s),
    id + ": " + card(id).textContent);
  has("real_recall", "จับเหตุการณ์ที่มีบันทึกได้เฉลี่ย 148 จาก 200 ครั้ง (เมื่อเตือนไม่เกิน 2 ครั้งต่อเหรียญต่อวัน)");
  assert.strictEqual(badge("real_recall").getAttribute("data-state"), "fail");
  assert.strictEqual(badge("real_recall").textContent, "✗ ยังไม่ถึงเป้า");
  has("real_fa", "เตือนผิดเฉลี่ย 1.65 ครั้งต่อเหรียญต่อวัน");
  assert.strictEqual(badge("real_fa").textContent, "✓ ผ่านเป้า");
  has("real_fa_hard", "เตือนผิดในวันที่ไม่มีเหตุการณ์ 11.17 ครั้ง");
  has("semisyn_pump_burst", "จับเหตุการณ์จำลองได้ 30% (เมื่อเตือนไม่เกิน 2 ครั้งต่อเหรียญต่อวัน)");
  has("ae_vs_baseline.iforest", "เทียบกับวิธีพื้นฐาน: ระบบนี้แย่กว่าวิธีนี้");
  has("ae_vs_stat.robust_z", "เทียบกับวิธีพื้นฐาน: ไม่ต่างกันอย่างมีนัยสำคัญ");
  for (const id of ["ae_vs_baseline.random", "ae_vs_baseline.pca"]) {
    has(id, "วิธีเปรียบเทียบ");
    has(id, "เทียบกับวิธีพื้นฐาน: ระบบนี้ดีกว่าวิธีนี้");
    assert.strictEqual(badge(id), undefined, id + " has no pass / fail");
  }
  has("latency_p99", "ความเร็วในการเตือน: ยังไม่วัด");
  assert.strictEqual(badge("latency_p99").textContent, "— ยังไม่วัด");
  assert.strictEqual(badge("latency_p99").getAttribute("data-state"), "none");

  // budget chips: flat, the saved / default one pressed; a click redraws and is remembered
  const chips = () => walk(box, (n) => n.classList.contains("budget-chip"));
  assert.deepStrictEqual(chips().map((c) => c.textContent), ["0.1", "0.5", "2", "10"]);
  const rowText = chips()[0].parentNode.parentNode.textContent;
  assert.ok(rowText.startsWith("งบเตือน") && rowText.endsWith("ครั้งต่อวัน"), rowText);
  const plain10 = textOutside(det);
  const pressed = () => chips().map((c) => c.getAttribute("aria-pressed"));
  assert.deepStrictEqual(pressed(), ["false", "false", "true", "false"]);
  chips()[3].click();
  assert.deepStrictEqual(pressed(), ["false", "false", "false", "true"]);
  has("real_recall", "(เมื่อเตือนไม่เกิน 10 ครั้งต่อเหรียญต่อวัน)");
  // pass / fail is judged at the project budget only: elsewhere the badge is neutral text
  assert.strictEqual(walk(box, (n) => n.classList.contains("result-badge")
    && ["pass", "fail"].includes(n.getAttribute("data-state"))).length, 0);
  assert.ok(!/[✓✗]/.test(plain10(box)), "no pass / fail glyph at budget 10");
  assert.strictEqual(badge("real_recall").textContent, "ไม่ได้ตั้งเป้าที่งบนี้");
  assert.strictEqual(badge("real_fa").textContent, "ไม่ได้ตั้งเป้าที่งบนี้");
  assert.strictEqual(card("real_recall").getAttribute("data-state"), "neutral");
  assert.strictEqual(badge("latency_p99").textContent, "— ยังไม่วัด");
  has("ae_vs_baseline.iforest", "ยังไม่วัด");
  // the committee targets table is always judged at the project budget, whatever the chip says
  const heads = walk(box, (n) => n.tagName === "H3" && n.textContent.startsWith("เป้าหมายตามแผน"));
  assert.deepStrictEqual(heads.map((h) => h.textContent), ["เป้าหมายตามแผน (งบ 2 ครั้ง/สัญลักษณ์-วัน)"]);
  assert.ok(det.textContent.includes("ผ่านเป้า") && det.textContent.includes("ไม่ถึงเป้า"));
  const row10 = walk(det, (n) => n.tagName === "TR" && n.textContent.includes("recall_any"));
  assert.ok(row10.some((r) => r.textContent.includes("0.739")), "targets table still at budget 2");
  assert.deepStrictEqual(saved, [["idsai.eval_budget", "10"]]);
  assert.strictEqual(walk(box, isCommittee).length, 1);
  // the committee details survive a budget change
  assert.strictEqual(walk(box, isCommittee)[0], det);
  assert.ok(!/[A-Za-z]/.test(outside(box)), outside(box));

  // no report yet: one plain line, the command folded into the committee details
  globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ runs: 0 }) });
  await m.showEval();
  const emptyDet = walk(box, isCommittee);
  assert.strictEqual(emptyDet.length, 1);
  assert.ok(emptyDet[0].textContent.includes("uv run idsai report"));
  const emptyPlain = textOutside(emptyDet[0]);
  assert.ok(!/[A-Za-z]/.test(emptyPlain(box)), emptyPlain(box));
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_results_markup(tmp_path):
    _run_dom(tmp_path, "true", RESULTS_BODY)
    html, css = text("index.html"), text("styles.css")
    page = re.search(r'<section id="page-results".*?</section>', html, re.S).group(0)
    plain = re.sub(r"<!--.*?-->|<[^>]+>", " ", page, flags=re.S)
    assert not re.search(r"[A-Za-z]", plain), plain
    res = css[css.index("/* ---- results") : css.index("/* ---- /results")]
    # chips are flat; the cards are glass; no gradient and nothing loops on this page
    assert ".budget-chip" in res and "linear-gradient" not in res and "infinite" not in res
    assert re.search(r"\.result-wide\s*\{[^}]*flex:\s*2", res)


# ---- help drawer, first-time tour, tour_done ----

TOUR_BODY = r"""
assert.strictEqual(m.tourShouldShow({}, true, null), true);
assert.strictEqual(m.tourShouldShow({ tour_done: true }, true, null), false);
assert.strictEqual(m.tourShouldShow({}, false, "1"), false);
assert.strictEqual(m.tourShouldShow({}, false, null), true);
// auth off reads only this browser
assert.strictEqual(m.tourShouldShow({ tour_done: true }, false, null), true);
assert.deepStrictEqual(m.TOUR_STEPS.map((s) => s.target),
  ["#hero-title", "#chart-card", '[data-route="alerts"]', '[data-route="simulate"]']);
assert.strictEqual(m.TOUR_STEPS[1].text,
  "เส้นม่วงคือระดับความผิดปกติ ถ้าข้ามเส้นเตือนสีส้ม ระบบจะแจ้งเตือน");
const view = { w: 375, h: 812 };
const mid = m.placeBubble(null, view);
assert.strictEqual(mid.centred, true);
assert.ok(mid.left >= 0 && mid.top >= 0);
const low = m.placeBubble({ top: 760, left: 100, width: 100, height: 40 }, view);
assert.strictEqual(low.centred, false);
assert.ok(low.top + 190 <= 760 && low.top >= 0, "above the target, inside the screen");
const high = m.placeBubble({ top: 20, left: 300, width: 70, height: 30 }, view);
assert.ok(high.top >= 50, "below the target");
const edges = [
  { top: 0, left: 0, width: 10, height: 10 },
  { top: 800, left: 370, width: 40, height: 40 },
  { top: 400, left: 350, width: 120, height: 40 }];
for (const r of edges) {
  const p = m.placeBubble(r, view);
  const inside = p.left >= 0 && p.left + 320 <= 375 && p.top >= 0 && p.top + 190 <= 812;
  assert.ok(inside, JSON.stringify(p));
}
"""


def test_tour_pref_rule_and_bubble_placement(tmp_path):
    _run_motion(tmp_path, "false", TOUR_BODY)


TOUR_MISSING_BODY = r"""
document.querySelector = () => null; // a narrow screen: no target is on the page
m.setRoute("home");
m.startTour();
const bubble = document.getElementById("tour-bubble");
assert.strictEqual(document.getElementById("tour").hidden, false);
assert.ok(bubble.classList.contains("centred"), "a missing target centres the bubble");
m.endTour();
assert.strictEqual(document.getElementById("tour").hidden, true);
assert.strictEqual(globalThis.window.localStorage.getItem("idsai.tour_done"), "1");
console.log("ok");
"""


def test_tour_step_with_missing_target_centres(tmp_path):
    body = (
        "const keep = {}; globalThis.window = { localStorage: { getItem: (k) => keep[k] ?? null,"
        " setItem: (k, v) => { keep[k] = String(v); } } };\n"
        'm.setMe({ username: "local", role: "admin", auth_enabled: false, prefs: {} });\n'
        + TOUR_MISSING_BODY
    )
    _run_dom(tmp_path, "false", body)


HELP_TAX_BODY = r"""
const tax = {
  "MM-T001": { name_th: "การปั่นราคาแบบพุ่งเร็ว (Pump)", definition_th: "ราคาและปริมาณพุ่งในเวลาสั้น. ต่อ",
    observability_th: "ดูได้", reference: "Kamps 2018",
    sub_techniques: [{ id: "MM-T001.1", name_th: "ย่อย", definition_th: "x" }] },
  "MM-T000": { name_th: "ไม่จัดประเภท", definition_th: "d" },
};
const box = document.getElementById("help-taxonomy");
m.renderHelpTaxonomy(box, tax);
const walk2 = (n, f) => { f(n); n.children.forEach((c) => walk2(c, f)); };
let outside = "";
let inside = "";
walk2(box, (n) => { if (n.tagName === "DETAILS") inside += n.textContent; });
const strip = (n) => {
  if (n.tagName === "DETAILS") return "";
  return n.tagName === "#TEXT" ? n._text : n.children.map(strip).join("");
};
outside = strip(box);
assert.ok(!outside.includes("MT-") && !outside.includes("MM-"), outside);
assert.ok(outside.includes("การปั่นราคาแบบพุ่งเร็ว"), outside);
assert.ok(!/[A-Za-z]/.test(outside), outside); // no English in the plain view
assert.ok(inside.includes("Kamps 2018"), inside);
const summaries = walk(box, (n) => n.tagName === "SUMMARY").map((n) => n.textContent);
assert.deepStrictEqual(summaries, ["แหล่งอ้างอิง"]);
m.renderHelpTaxonomy(box, null);
assert.ok(box.textContent.length > 0);
console.log("ok");
"""


def test_help_drawer_taxonomy_has_no_ids(tmp_path):
    _run_dom(tmp_path, "false", HELP_TAX_BODY)


REAL_TAX_BODY = r"""
const tax = JSON.parse(require("fs").readFileSync(process.argv[3], "utf8"));
const ids = Object.keys(tax).filter((id) => id !== "MM-T000");
assert.ok(ids.length >= 5, ids.join());
for (const id of ids) {
  const name = m.thaiTechniqueName(tax, id);
  assert.ok(name, `${id} has no Thai name`);
  assert.ok(!/[A-Za-z]/.test(name), `${id}: ${name}`);
  assert.strictEqual(m.thaiTechniqueName(tax, `${id}.001`), name, "a sub names its parent");
}
assert.strictEqual(m.thaiTechniqueName(tax, "MM-T005"), "การซื้อขายวนหลอก");
assert.strictEqual(m.thaiTechniqueName(tax, "MM-T000"), null);
const box = document.getElementById("help-taxonomy");
m.renderHelpTaxonomy(box, tax);
const heads = walk(box, (n) => n.tagName === "H4").map((n) => n.textContent);
assert.deepStrictEqual(heads, ids.map((id) => m.thaiTechniqueName(tax, id)));
console.log("ok");
"""


def test_every_real_technique_has_a_thai_name_and_a_drawer_card(tmp_path):
    from idsai.detection.taxonomy import load_taxonomy

    tax = load_taxonomy()
    path = tmp_path / "tax.json"
    path.write_text(json.dumps(tax), encoding="utf-8")
    _run_dom(tmp_path, "false", REAL_TAX_BODY, path)


def test_help_and_tour_markup():
    html = text("index.html")
    drawer = re.search(r'<aside id="help-drawer".*?</aside>', html, re.S).group(0)
    for heading in ("ระบบนี้ทำอะไร", "รูปแบบที่ระบบมองหา", "คำศัพท์"):
        assert re.search(rf"<h3[^>]*>{heading}</h3>", drawer), heading
    assert "ระบบนี้ไม่ทำอะไร" in drawer
    for term in ("ระดับความผิดปกติ", "เส้นเตือน", "ย้อนดู", "ทดลองจำลอง", "ผิดปกติจริง"):
        assert term in drawer, term
    assert "เริ่มทัวร์" in drawer and 'id="help-taxonomy"' in drawer
    tour = re.search(r'<div id="tour".*?\n  </div>\n', html, re.S).group(0)
    for label in ("ถัดไป", "ข้าม", "เสร็จ"):
        assert f">{label}</button>" in tour, label
    js = text("app.js")
    assert js.count('"Escape"') >= 1 and "keydown" in js
    esc = js[js.index("function onOverlayKey(") :]
    esc = esc[: esc.index("\n}\n")]
    assert "Escape" in esc and "closeHelp()" in esc and "endTour()" in esc and "Tab" in esc
    # the leftovers are gone: About and Taxonomy only live in the drawer now
    assert 'id="page-about"' not in html and 'id="page-taxonomy"' not in html
    assert "function showTaxonomy" not in js and 'href: "#/taxonomy"' not in js
    css = text("styles.css")
    assert "#help-drawer" in css and ".tour-spot" in css and "rgba(5, 7, 13, 0.6)" in css


# ---- copy guard and session-loss polish ----

CODE_WORDS = (
    "MT-T", "recall_any", "config_hash", "pump_burst", "pump_stealth", "wash_pingpong",
    "region", "τ", "L1/L2/L3", "ยินดีต้อนรับ", "อัจฉริยะ", "ล้ำสมัย", "ทรงพลัง",
)  # fmt: skip


def _latin_words(body: str) -> list[str]:
    """Latin words left after the allow-list: the product name and coin symbols (BTC, STEEMBTC)."""
    body = body.replace("Market IDS", " ")
    words = re.findall(r"[A-Za-z][A-Za-z0-9_./-]*", body)
    return [w for w in words if not re.fullmatch(r"[A-Z]{3,12}", w)]


class _PlainText(HTMLParser):
    """The text a user sees by default: nothing inside <details>, <script> or <style>."""

    def __init__(self):
        super().__init__()
        self.skip = 0
        self.out: list[str] = []
        self.attrs: list[str] = []  # title, aria-label and placeholder values of the plain view

    def handle_starttag(self, tag, attrs):
        if tag in ("details", "script", "style"):
            self.skip += 1
        elif not self.skip:
            self.attrs += [v for k, v in attrs if k in ("title", "aria-label", "placeholder") and v]

    def handle_endtag(self, tag):
        if tag in ("details", "script", "style") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


COPY_DUMP = r"""
const m = require(process.argv[2]);
console.log(JSON.stringify(m.copyTables()));
"""


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def test_default_view_has_no_code_words(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    parser = _PlainText()
    parser.feed(text("index.html"))
    script = tmp_path / "copy.js"
    script.write_text("globalThis.matchMedia = () => ({ matches: false });" + COPY_DUMP, "utf-8")
    cmd = [node, str(script), str(WEB_DIR / "app.js")]
    r = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", cwd=tmp_path, timeout=60
    )
    assert r.returncode == 0, r.stderr
    tables = json.loads(r.stdout)
    # a new *_TH table must be added to copyTables(), or this guard would not see it
    declared = set(re.findall(r"^const (\w+_TH)\b", text("app.js"), re.M))
    assert declared <= set(tables), declared - set(tables)
    pool = {"index.html": " ".join(parser.out)}
    for name, value in tables.items():
        if name == "TOUR_STEPS":  # the selectors are not copy
            value = [step["text"] for step in value]
        elif name in ("ALERT_FILTERS", "SPEED_CHIPS"):  # the keys are not copy
            value = [item["label"] for item in value]
        pool[name] = " ".join(_strings(value))
    for where, body in pool.items():
        assert body.strip(), f"{where} is empty: the guard would pass on nothing"
        for word in CODE_WORDS:
            assert word not in body, f"{word!r} in {where}"
    # no English in the plain view: tables and the attributes a screen reader or a tooltip shows
    assert parser.attrs, "no title/aria-label/placeholder found in index.html"
    attr_re = r'(?:title:|\.title =|"aria-label",|placeholder:)\s*"([^"$`]*)"'
    js_attrs = re.findall(attr_re, text("app.js"))
    assert js_attrs
    checked = {k: v for k, v in pool.items() if k != "index.html"}
    checked["index.html attributes"] = " ".join(parser.attrs)
    checked["app.js attributes"] = " ".join(js_attrs)
    for where, body in checked.items():
        assert not _latin_words(body), f"Latin text in {where}: {_latin_words(body)}"


LOST_BODY = r"""
const keep = {};
globalThis.window = { localStorage: {
  getItem: (k) => keep[k] ?? null, setItem: (k, v) => { keep[k] = String(v); } } };
document.querySelector = () => null;
location.hash = "#/home";
m.setMe({ username: "local", role: "admin", auth_enabled: false, prefs: {} });
m.setRoute("home");
const tour = document.getElementById("tour");
const drawer = document.getElementById("help-drawer");
// the session dies in the middle of the tour: the tour closes and is not marked seen
m.startTour();
assert.strictEqual(tour.hidden, false);
m.sessionLost();
assert.strictEqual(tour.hidden, true);
assert.strictEqual(keep["idsai.tour_done"], undefined, "a lost session is not a finished tour");
// ... and in the middle of the drawer
m.openHelp();
assert.strictEqual(drawer.hidden, false);
m.sessionLost();
assert.strictEqual(drawer.hidden, true);
assert.strictEqual(document.getElementById("help-backdrop").hidden, true);
assert.ok(location.hash.startsWith("#/login"));
console.log("ok");
"""


def test_session_lost_closes_the_tour_and_the_drawer(tmp_path):
    _run_dom(tmp_path, "false", LOST_BODY)


FOCUS_BODY = r"""
document.querySelector = () => null;
m.setMe({ username: "local", role: "admin", auth_enabled: false, prefs: {} });
m.setRoute("home");
const chip = document.getElementById("user-chip");
chip.tagName = "DETAILS";
chip.open = false;
const summary = new Node("summary");
chip.appendChild(summary);
chip.querySelector = (q) => (q === "summary" ? summary : null);
const menuTour = new Node("button");
chip.appendChild(menuTour);
const helpBtn = document.getElementById("help-btn");
let focused = null;
for (const n of [summary, menuTour, helpBtn]) n.focus = () => { focused = n; };
// the tour was started from a menu that is closed now: focus goes to the chip's summary
document.activeElement = menuTour;
m.startTour();
focused = null;
m.endTour();
assert.strictEqual(focused, summary);
// the chip itself is hidden (no account): the help button
chip.hidden = true;
document.activeElement = menuTour;
m.startTour();
focused = null;
m.endTour();
assert.strictEqual(focused, helpBtn);
// the drawer opened from a visible control gives focus back to it
chip.hidden = false;
const visible = new Node("button");
visible.focus = () => { focused = visible; };
document.activeElement = visible;
m.openHelp();
m.closeHelp();
assert.strictEqual(focused, visible);
// ... but not to one that went into a closed menu meanwhile
document.activeElement = menuTour;
m.openHelp();
focused = null;
m.closeHelp();
assert.strictEqual(focused, summary);
console.log("ok");
"""


def test_focus_falls_back_when_the_origin_is_hidden(tmp_path):
    _run_dom(tmp_path, "false", FOCUS_BODY)


ABOUT_BODY = r"""
globalThis.window.addEventListener = () => {};
m.bindHelp();
const link = document.getElementById("footer-about");
globalThis.window.addEventListener = () => {};
const prevented = [];
const ev = { preventDefault: () => prevented.push(1) };
const click = () => { for (const f of link.listeners.click) f(ev); };
m.setView("login");
click();
assert.strictEqual(m.helpIsOpen(), false, "no drawer over the sign-in page");
m.setView("app");
click();
assert.strictEqual(m.helpIsOpen(), true);
assert.strictEqual(prevented.length, 2);
console.log("ok");
"""


def test_footer_about_opens_the_drawer_only_in_the_app(tmp_path):
    _run_dom(tmp_path, "false", ABOUT_BODY)


HERO_PENDING_BODY = r"""
(async () => {
  const st = m.getState();
  const title = () => document.getElementById("hero-title").textContent;
  const line = () => document.getElementById("hero-line").textContent;
  const count = () => document.getElementById("alerts-count").textContent;
  st.symbol = "STEEMBTC";
  st.health = { overall: "ok", event_us: 5e12, mode: "replay" };
  document.getElementById("hero-title").textContent = "กำลังอ่านสถานะ";
  // the clock is known but no alerts have answered yet: never "ตลาดปกติ", and no number in the card
  m.renderHero();
  m.renderAlertsKpi();
  assert.strictEqual(title(), "กำลังอ่านสถานะ");
  assert.strictEqual(line(), "");
  assert.strictEqual(count(), "–");
  // the load fails: plain Thai says the status could not be read
  console.warn = () => {};
  globalThis.fetch = async () => { throw new TypeError("Failed to fetch"); };
  await m.loadAlerts();
  assert.strictEqual(title(), "ยังอ่านสถานะไม่ได้");
  assert.ok(line().includes("อ่านรายการแจ้งเตือนไม่ได้") && !/[A-Za-z]/.test(line()), line());
  assert.ok(!/[A-Za-z]/.test(document.getElementById("alerts-error").textContent));
  assert.strictEqual(count(), "–");
  // the load works: only now can the hero say the market is calm
  globalThis.fetch = async (path) => ({ ok: true, status: 200,
    json: async () => (path.startsWith("/api/alerts") ? [] : []) });
  await m.loadAlerts();
  assert.strictEqual(title(), "ตลาดปกติ");
  assert.strictEqual(st.alertsFailed, false);
  assert.deepStrictEqual(m.heroPending(false),
    { level: "wait", title: "กำลังอ่านสถานะ", line: "", alertId: null });
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_hero_waits_for_alerts_and_says_when_they_cannot_be_read(tmp_path):
    _run_dom(tmp_path, "true", HERO_PENDING_BODY)


PLAIN_ERROR_BODY = r"""
const err = (status, message) => Object.assign(new Error(message), { status });
const t = m.plainErrorText;
assert.strictEqual(t(err(403, "สิทธิ์ไม่พอ (ต้องเป็น analyst)")), "สิทธิ์ไม่พอสำหรับการทำรายการนี้");
assert.strictEqual(t(err(409, "conflict")), m.copyTables().ACT_CONFLICT_TH);
assert.strictEqual(t(err(422, "Input should be valid")), m.copyTables().ACT_INVALID_TH);
for (const e of [err(500, "boom"), err(502, "Bad Gateway"), err(404, "nope"), err(401, "x")]) {
  assert.strictEqual(t(e), "ทำรายการไม่สำเร็จ ลองใหม่อีกครั้ง");
}
for (const e of [new TypeError("Failed to fetch"), null, undefined]) {
  assert.strictEqual(t(e), "ติดต่อเซิร์ฟเวอร์ไม่ได้");
}
for (const v of Object.values(m.copyTables())) {
  if (typeof v === "string") assert.ok(!/analyst|HTTP|fetch/i.test(v), v);
}
console.log("ok");
"""


def test_plain_error_text_maps_status_to_thai(tmp_path):
    _run_dom(tmp_path, "false", PLAIN_ERROR_BODY)


SEEK_BODY = r"""
const S = 1e6;
// Thai time in the box, UTC microseconds out: 07:00 in Bangkok is 00:00 UTC
assert.strictEqual(m.seekInputToUs("2025-03-01T07:00"), Date.UTC(2025, 2, 1, 0, 0) * 1000);
assert.strictEqual(m.seekInputToUs("2025-03-01T00:30:15"),
  Date.UTC(2025, 1, 28, 17, 30, 15) * 1000);
// what the confirmation shows is the same clock the user typed
assert.strictEqual(m.fmtThaiTime(m.seekInputToUs("2025-03-01T23:15"), false), "23:15 น.");
assert.strictEqual(m.seekInputToUs(""), null);
assert.strictEqual(m.seekInputToUs("not a time"), null);
assert.strictEqual(m.seekInputToUs(undefined), null);
console.log("ok");
"""


def test_seek_input_is_thai_time(tmp_path):
    _run_dom(tmp_path, "false", SEEK_BODY)
    html = text("index.html")
    assert "ไปที่เวลา (เวลาไทย)" in html
    seek = re.search(r'<div id="advanced-seek".*?</div>', html, re.S).group(0)
    assert "UTC" not in seek


TRAP_BODY = r"""
const root = new Node("div");
const mk = () => {
  const b = new Node("button");
  b.focus = () => { document.activeElement = b; };
  root.appendChild(b);
  return b;
};
const first = mk(); const mid = mk(); const last = mk();
root.contains = (n) => n === root || root.children.includes(n);
root.querySelectorAll = () => [first, mid, last];
root.focus = () => { document.activeElement = root; };
const press = (shiftKey) => {
  let stopped = false;
  m.trapTab({ shiftKey, preventDefault: () => { stopped = true; } }, root);
  return stopped;
};
// the container itself has focus: Shift+Tab goes to the last control, Tab to the first
document.activeElement = root;
assert.strictEqual(press(true), true);
assert.strictEqual(document.activeElement, last);
document.activeElement = root;
assert.strictEqual(press(false), true);
assert.strictEqual(document.activeElement, first);
// inside: the ends wrap, the middle is left alone
document.activeElement = first;
assert.strictEqual(press(true), true);
assert.strictEqual(document.activeElement, last);
document.activeElement = last;
assert.strictEqual(press(false), true);
assert.strictEqual(document.activeElement, first);
document.activeElement = mid;
assert.strictEqual(press(false), false);
// focus outside comes in
document.activeElement = new Node("a");
assert.strictEqual(press(false), true);
assert.strictEqual(document.activeElement, first);
console.log("ok");
"""


def test_trap_tab_keeps_shift_tab_inside_from_the_container(tmp_path):
    _run_dom(tmp_path, "false", TRAP_BODY)


FOOTER_BODY = r"""
globalThis.window.addEventListener = () => {};
m.bindHelp();
const footer = document.getElementById("site-footer");
const link = document.getElementById("footer-about");
const ev = { preventDefault() {} };
for (const view of ["loading", "login"]) {
  m.showView(view);
  assert.strictEqual(footer.hidden, true, view);
}
m.showView("app");
assert.strictEqual(footer.hidden, false);
// a click that somehow lands on the sign-in view queues nothing for after sign-in
m.showView("login");
for (const f of link.listeners.click) f(ev);
assert.strictEqual(m.getState().pendingHelp, false);
console.log("ok");
"""


def test_footer_link_is_hidden_outside_the_app_and_queues_nothing(tmp_path):
    _run_dom(tmp_path, "false", FOOTER_BODY)


REPLAY_BAR_BODY = r"""
const chip = (c) => Object.assign(new FakeNode("button"), { dataset: { speed: String(c.v) } });
const chips = m.SPEED_CHIPS.map(chip);
document.getElementById("replay-bar").querySelectorAll = () => chips;
const on = (c) => c.getAttribute("aria-pressed") === "true";
const pressed = () => chips.filter(on).map((c) => c.dataset.speed);
const play = document.getElementById("btn-play");
// before the server says anything, no chip is claimed
assert.strictEqual(m.getState().speed, null);
// a paused replay at 10x, as health reports it on load
m.applyReplayState({ replay_speed: 10, replay_paused: true });
assert.deepStrictEqual(pressed(), ["10"]);
assert.strictEqual(play.textContent, "▶");
assert.strictEqual(m.getReplaying(), false);
// a health without the fields (live, no replayer) changes nothing
m.applyReplayState({ replay_speed: null, replay_paused: null });
assert.deepStrictEqual(pressed(), ["10"]);
assert.strictEqual(play.textContent, "▶");
// running at max speed (0), then at a speed no chip offers: no chip is invented
m.applyReplayState({ replay_speed: 0, replay_paused: false });
assert.deepStrictEqual(pressed(), ["0"]);
assert.strictEqual(play.textContent, "❚❚");
m.applyReplayState({ replay_speed: 30, replay_paused: false });
assert.deepStrictEqual(pressed(), []);
// the replay clock: Thai time in its text and its tooltip, never UTC
const at = Date.UTC(2021, 0, 18, 16, 30, 5) * 1000; // 23:30:05 Thai time
m.renderReplayClock(at);
const clock = document.getElementById("replay-clock");
assert.strictEqual(clock.textContent, "เวลาในข้อมูล 23:30:05 น.");
assert.strictEqual(clock.title, "เวลาไทย 18/01/2021 23:30 น.");
assert.ok(!clock.title.includes("UTC"), clock.title);
console.log("ok");
"""


def test_replay_bar_shows_the_server_speed_and_pause_and_thai_clock(tmp_path):
    _run_dom(tmp_path, "false", REPLAY_BAR_BODY)
    js = text("app.js")
    body = js[js.index("function renderHealth(") : js.index("function renderHealthCard(")]
    assert body.index("setMode(h.mode);") < body.index("applyReplayState(h);")  # the server wins
    clock = js[js.index("function renderReplayClock(") :]
    clock = clock[: clock.index("\n}\n")]
    assert "fmtUs(" not in clock  # no UTC string anywhere on the plain replay bar


def test_user_menu_keeps_its_visible_name_and_utc_stays_out_of_plain_tooltips():
    html = text("index.html")
    summary = re.search(r'<details id="user-chip".*?</summary>', html, re.S).group(0)
    assert "aria-label" not in summary  # WCAG 2.5.3: the visible name is the accessible name
    assert re.search(r'class="sr-only">\s*เมนูผู้ใช้', summary)
    assert re.search(r"\.sr-only\s*\{[^}]*clip", text("styles.css"))
    for tip in re.findall(r'title="([^"]*)"', html):
        assert "UTC" not in tip, tip


def test_no_dead_css_classes_left():
    css, html, js = text("styles.css"), text("index.html"), text("app.js")
    dead = ("banner", "banner-warn", "banner-fail", "grid-2", "form-actions", "legend")
    for cls in (*dead, "clickable", "menu-sep"):
        assert not re.search(rf"\.{cls}\b", css), cls
        assert not re.search(rf'class="[^"]*{cls}', html), cls
        assert not re.search(rf"[\"' ]{cls}[\"' ]", js), cls
    assert "button.selected" not in css and "@keyframes pulse" not in css


# ---- self sign-up and the admin users page ----


_VOID = ("input", "br", "img", "path", "circle", "rect", "meta", "link")


class _Ids(HTMLParser):
    def __init__(self):
        super().__init__()
        self.nodes: dict[str, tuple[str, dict]] = {}
        self.stack: list[str] = []
        self.inside: dict[str, set[str]] = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.nodes[a["id"]] = (tag, a)
            for parent in self.stack:
                self.inside.setdefault(parent, set()).add(a["id"])
        if tag not in _VOID:
            self.stack.append(a.get("id", ""))

    def handle_endtag(self, tag):
        if self.stack and tag not in _VOID:
            self.stack.pop()


def _ids() -> _Ids:
    p = _Ids()
    p.feed(text("index.html"))
    return p


def test_signup_form_present():
    p = _ids()
    tag, attrs = p.nodes["signup-form"]
    assert tag == "form" and "hidden" in attrs
    assert {"signup-user", "signup-name", "signup-pass", "signup-pass2"} <= p.inside["signup-form"]
    html = text("index.html")
    assert "สมัครสมาชิก" in html and "มีบัญชีแล้ว? เข้าสู่ระบบ" in html
    assert "signup-open" in p.nodes and "signup-back" in p.nodes
    assert "hidden" in p.nodes["signup-line"][1]  # the link waits for the server's answer


def test_signup_link_gated_by_config():
    js = text("app.js")
    assert '"/api/auth/config"' in js and "cfg.signup === true" in js
    assert '$("signup-line").hidden = !open' in js
    assert "/api/auth/signup" in js
    # sign-up and sign-in end in the same boot path
    assert js.count("await completeSignIn(me)") == 2


def test_users_page_admin_only():
    p = _ids()
    assert p.nodes["nav-users"][1]["data-route"] == "users" and "hidden" in p.nodes["nav-users"][1]
    assert "<span>ผู้ใช้</span>" in text("index.html")
    js = text("app.js")
    assert '$("nav-users").hidden = !can("admin")' in js
    assert '"/api/users"' in js and "/api/users/${encodeURIComponent(u.username)}/${path}" in js
    assert "#/users" in js and 'r.name === "users") && !can("admin")' in js


def test_signup_client_checks():
    js = text("app.js")
    assert "[a-z0-9_.-]{3,32}" in js
    assert "SIGNUP_MIN_PASS = 10" in js
    assert "password !== again" in js and "password === username" in js
    for hint in ("รหัสผ่านสองช่องไม่ตรงกัน", "รหัสผ่านสั้นไป", "ชื่อผู้ใช้ใช้ได้แค่"):
        assert hint in js, hint


def test_audit_filter_lists_server_actions():
    block = text("app.js").split("const AUDIT_ACTIONS = [", 1)[1].split("];", 1)[0]
    for a in ("signup", "role_change", "user_seed", "user_role"):
        assert f'"{a}"' in block


# ---- command-center motion: foundation (motion.js / motion.css, the guard, the off switch) ----

MOTION_API = (
    "init",
    "setOff",
    "mood",
    "loginEnter",
    "loginLeave",
    "alertBurst",
    "chartAttach",
    "chartCross",
    "pageEnter",
    "ticker",
    "navTo",
)


def _fx_body(js: str) -> tuple[str, str]:
    """(the source of function fx(...), the rest of app.js)."""
    start = js.index("function fx(")
    depth, i = 0, js.index("{", start)
    for j in range(i, len(js)):
        depth += {"{": 1, "}": -1}.get(js[j], 0)
        if depth == 0:
            return js[start : j + 1], js[:start] + js[j + 1 :]
    raise AssertionError("function fx is not closed")


def _js_braces_balanced(src: str) -> bool:
    """Braces, brackets and parentheses balance outside strings, comments and regex-free code."""
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"(?m)^\s*//.*$", "", src)
    src = JS_STRING.sub('""', src)
    src = re.sub(r"(?m)\s//\s.*$", "", src)
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for ch in src:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


def test_motion_files_linked():
    html = text("index.html")
    assert (WEB_DIR / "motion.css").is_file() and (WEB_DIR / "motion.js").is_file()
    assert html.index('href="styles.css"') < html.index('href="motion.css"')
    assert html.index('src="app.js"') < html.index('src="motion.js"')


def test_fx_elements_hidden_from_screen_readers():
    html = text("index.html")
    body_first = re.search(r"<body>\s*(<[^>]+>)", html).group(1)
    assert 'id="fx-bg"' in body_first and "<canvas" in body_first  # the first child of body
    for ident in ("fx-bg", "fx-edge"):
        tag = re.search(rf'<[^>]*\bid="{ident}"[^>]*>', html)
        assert tag and 'aria-hidden="true"' in tag.group(0), ident


def test_motion_api_defined():
    js = text("motion.js")
    for name in MOTION_API:
        assert re.search(rf"\b{name}\b\s*[(:]", js), name
    for name in ("addLayer", "removeLayer"):
        assert f"function {name}(" in js, name
    for api in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert api not in js, api
    assert "://" not in js
    assert len(js.encode("utf-8")) <= 40 * 1024


def test_motion_stubs_are_safe():
    js = text("motion.js")
    for name in ("alertBurst", "chartAttach", "chartCross", "pageEnter"):
        assert re.search(rf"{name}: function[^{{]*\{{\s*try", js), name  # every method has its try


def test_app_calls_motion_only_through_guard():
    js = text("app.js")
    guard, rest = _fx_body(js)
    assert "try" in guard and "catch" in guard
    assert "Motion." not in rest.replace("globalThis.Motion", "")  # the one place is fx()
    for call in ('fx("init"', 'fx("mood"', 'fx("setOff"'):
        assert call in js, call


def test_motion_css_tokens_and_off_paths():
    css = text("motion.css")
    for decl in (
        "--fx-calm: var(--hud-line)",
        "--fx-watch: #f59e0b",
        "--fx-alert: var(--hud-alert)",
        "--fx-grid: rgba(0, 229, 255, .08)",
    ):
        assert decl in css, decl
    blocks = _css_blocks(css)
    reduced = [b for b in blocks if "prefers-reduced-motion: reduce" in b[0]]
    assert reduced and all(depth == 0 for _, depth, _, _ in reduced)
    assert "#fx-bg" in reduced[0][2] and "display: none" in reduced[0][2]
    off = [b for b in blocks if ".fx-off" in b[0] and "animation: none" in b[2]]
    assert off, "no .fx-off rule with animation: none"
    assert any("#fx-bg" in b[0] or "#fx-bg" in b[2] for b in blocks if ".fx-off" in b[0])
    for prelude, depth, _, parents in blocks:
        if prelude.startswith("@keyframes"):
            assert depth == 0 and not parents, prelude
    assert len(css.encode("utf-8")) <= 24 * 1024


def test_fx_switch_copy():
    html = text("index.html")
    assert "ลดเอฟเฟกต์" in html
    menu = html[html.index('class="user-menu"') :]
    menu = menu[: menu.index("</div>")]
    assert 'id="menu-fx"' in menu and 'aria-pressed="false"' in menu and "ลดเอฟเฟกต์" in menu


def test_base_background_is_the_flat_hud_ground():
    css = text("styles.css")
    assert re.search(r"(?m)^html\s*\{[^}]*background:\s*var\(--hud-bg\);", css)


def test_fx_off_is_an_accepted_pref():
    server = (WEB_DIR.parent / "api" / "app.py").read_text(encoding="utf-8")
    assert re.search(r"fx_off:\s*StrictBool", server)


def test_motion_files_have_balanced_braces():
    css = text("motion.css")
    _css_blocks(css)  # asserts balance
    assert _js_braces_balanced(text("motion.js"))


def test_motion_js_is_valid_javascript():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    path = str(WEB_DIR / "motion.js")
    r = subprocess.run([node, "--check", path], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


# ---- command-center motion: login CCTV scene ----


def _login_hero() -> str:
    html = text("index.html")
    page = re.search(r'<section id="page-login"[^>]*>(.*?)</section>', html, re.S).group(1)
    return page[page.index('class="login-hero"') : page.index('id="login-form"')]


def _login_page() -> str:
    html = text("index.html")
    return re.search(r'<section id="page-login"[^>]*>(.*?)</section>', html, re.S).group(1)


def test_login_corner_camera_and_beam_markup():
    page = _login_page()
    cam = re.search(r'<svg\b[^>]*\bid="login-cam"[^>]*>', page)
    assert cam and 'aria-hidden="true"' in cam.group(0)
    body = page[page.index('id="login-cam"') :]
    body = body[: body.index("</svg>")]
    assert 'id="login-head"' in body and 'id="login-lens"' in body
    beam = re.search(r'<div id="login-beam"[^>]*>(.*?)</div>\s*</div>', page, re.S)
    assert beam and 'class="cone"' in beam.group(1) and beam.group(1).count('class="edge') == 2
    # the decoration wrapper is aria-hidden as a whole, and the floor and scanlines are svg
    fx = re.search(r'<div class="login-fx"[^>]*>', page)
    assert fx and 'aria-hidden="true"' in fx.group(0)
    assert page.index('class="login-fx"') < page.index('class="login-hero"')
    for ident in ("login-floor", "login-scan"):
        tag = re.search(rf'<svg\b[^>]*\bid="{ident}"[^>]*>', page)
        assert tag and 'aria-hidden="true"' in tag.group(0), ident
    assert "<pattern" in page[page.index('id="login-scan"') :][:400]
    floor = page[page.index('id="login-floor"') : page.index('id="login-scan"')]
    assert len(re.findall(r"<line ", floor)) >= 30
    assert "-gradient" not in page.lower()  # no gradient anywhere on the page
    assert "<canvas" not in page  # no second plexus: the app's one canvas is the only one


def test_login_graph_lock_box_and_description():
    page = _login_page()
    graph = page[page.index('class="login-graph"') :]
    graph = graph[: graph.index("</svg>")]
    for needle in ("lg-corner", "lg-limit", "lg-price", 'id="login-hot"', 'id="login-lock"'):
        assert needle in graph, needle
    assert "ANOMALY · LOCKED" in graph
    assert graph.count("<polyline") == 2  # the line and its red segment
    meta = re.search(r'<div class="login-meta" aria-hidden="true">(.*?)</div>', page, re.S)
    assert meta
    for needle in ("REC", "CAM-00 · PUBLIC FEED", 'id="login-clock"', 'id="login-status"'):
        assert needle in meta.group(1), needle
    assert ">NORMAL<" in meta.group(1)
    assert '<p class="sr-only" id="login-desc">' in page
    keys = ('class="login-brand"', 'class="login-meta"', 'class="login-chart"')
    order = [page.index(k) for k in keys]
    assert order == sorted(order)


def _z(css: str, selector: str) -> int:
    for prelude, _, body, _ in _css_blocks(css):
        if selector in [x.strip() for x in prelude.split(",")]:
            m = re.search(r"z-index:\s*(\d+)", body)
            if m:
                return int(m.group(1))
    raise AssertionError(f"no z-index for {selector}")


def test_login_beam_is_flat_and_stacked_between_the_left_column_and_the_card():
    mcss, css = text("motion.css"), text("styles.css")
    assert "-gradient(" not in css
    assert "-gradient(" not in mcss.replace("conic-gradient(from 0deg, transparent 0 66%", "")
    beam = [b for b in _css_blocks(mcss) if b[0].strip() == ".login-beam .cone"]
    assert beam and re.search(r"background:\s*rgba\(255, 45, 85", beam[0][2])
    assert "gradient" not in beam[0][2] and "clip-path: polygon(" in beam[0][2]
    edges = [b for b in _css_blocks(mcss) if b[0].strip() == ".login-beam .edge"]
    assert len(edges) == 1 and "gradient" not in edges[0][2]
    # left column (3) < beam and camera (4) < card (5): the card is never covered by the beam
    assert _z(css, ".login-hero") < _z(mcss, ".login-beam") < _z(css, "#page-login .login-card")
    assert _z(mcss, ".login-cam") < _z(css, "#page-login .login-card")
    assert _z(mcss, ".login-floor") < _z(css, ".login-hero")
    # the camera, the beam, the floor and the scanlines belong to 900 px and wider
    assert re.search(r"\.login-fx\s*\{\s*display:\s*none", css)
    wide = re.search(r"@media \(min-width: 900px\) \{(.*?)\n\}", css, re.S).group(1)
    assert re.search(r"\.login-fx\s*\{\s*display:\s*contents", wide)
    assert "grid-template-columns: minmax(0, 1fr) minmax(320px, 440px)" in wide
    assert "max-width: 1540px" in wide and "align-items: stretch" in wide


def test_login_scene_is_static_with_effects_off():
    mcss = text("motion.css")
    reduced = [b for b in _css_blocks(mcss) if "prefers-reduced-motion: reduce" in b[0]]
    assert reduced and ".login-beam { display: none; }" in reduced[0][2]
    assert "animation: none !important" in reduced[0][2]
    off = " ".join(b[0] for b in _css_blocks(mcss) if ".fx-off" in b[0])
    for owned in (
        ".fx-off .login-floor-rows",
        ".fx-off .login-beam",
        ".fx-off .login-meta .rec::before",
    ):
        assert owned in off, owned
    beam_off = [b for b in _css_blocks(mcss) if b[0].strip() == ".fx-off .login-beam"]
    assert beam_off and "display: none" in beam_off[0][2]
    # a still scene has no lock: effects going off clears the lock and the glitch
    assert "loginRest(lp)" in _js_function(text("motion.js"), "function dropTransient(")


LOGIN_SCENE_HARNESS = r"""
const assert = require("assert");
function el(rect) {
  const cl = new Set();
  return {
    style: {}, attrs: {}, sets: 0, hidden: false, textContent: "", offsetWidth: 1,
    classList: {
      add: (...c) => c.forEach((x) => cl.add(x)),
      remove: (...c) => c.forEach((x) => cl.delete(x)),
      toggle: (c, on) => {
        if (on === undefined ? !cl.has(c) : on) cl.add(c); else cl.delete(c);
        return cl.has(c);
      },
      contains: (c) => cl.has(c),
    },
    setAttribute(k, v) { this.attrs[k] = v; this.sets += 1; },
    getBoundingClientRect: () => rect,
    querySelector(sel) { return (this.kids || {})[sel] || null; },
  };
}
const camRect = { left: 0, top: 0, width: 330, height: 260 };
const lockRect = { left: 500, top: 250, width: 128, height: 176 };
const E = {
  "page-login": el({ left: 0, top: 0, width: 1280, height: 800 }),
  "login-cam": el(camRect), "login-head": el(camRect),
  "login-beam": el({ left: 0, top: 0, width: 0, height: 0 }),
  "login-lock": el(lockRect), "login-brand": el(camRect),
  "login-status": el(camRect), "login-clock": el(camRect),
};
E["login-status"].textContent = "NORMAL";
// the app's one background canvas: a stub that accepts any call (without it motion stays off)
const ctx = new Proxy({}, {
  get: (t, k) => (k in t ? t[k] : () => {}),
  set: (t, k, v) => { t[k] = v; return true; },
});
E["fx-bg"] = Object.assign(el({ left: 0, top: 0, width: 1280, height: 800 }),
  { getContext: () => ctx, width: 1280, height: 800 });
globalThis.innerWidth = 1280; globalThis.innerHeight = 800; globalThis.devicePixelRatio = 1;
E["login-beam"].kids = { ".cone": el(camRect), ".e1": el(camRect), ".e2": el(camRect) };
let queue = [];
globalThis.requestAnimationFrame = (f) => { queue.push(f); return queue.length; };
globalThis.cancelAnimationFrame = () => {};
globalThis.setTimeout = () => 1;
globalThis.clearTimeout = () => {};
globalThis.document = {
  hidden: false,
  documentElement: { classList: { toggle() {} }, setAttribute() {} },
  getElementById: (id) => E[id] || null,
  querySelectorAll: () => [],
  addEventListener() {},
};
globalThis.addEventListener = () => {};
require(process.argv[2]);
const M = globalThis.Motion;
M.init({ off: false });
let now = 1000;
function frames(n) {
  for (let i = 0; i < n; i += 1) {
    const q = queue; queue = []; now += 40;
    q.forEach((f) => f(now));
  }
}
const page = E["page-login"];

// narrow screen: the camera is display:none (zero width), so nothing is scheduled at all
camRect.width = 0;
M.loginEnter();
frames(5);
assert.strictEqual(E["login-head"].sets, 0, "no sweep below 900 px");
camRect.width = 330;

M.loginEnter();
frames(3);
assert.ok(E["login-head"].sets > 0, "the sweep runs while the login page shows");
let locked = false, glitch = false, released = false;
for (let i = 0; i < 600; i += 1) {
  frames(1);
  if (page.classList.contains("is-locked")) {
    locked = true;
    assert.strictEqual(E["login-status"].textContent, "ANOMALY");
    if (E["login-brand"].classList.contains("is-glitch")) glitch = true;
  } else if (locked) {
    released = true;
    assert.strictEqual(E["login-status"].textContent, "NORMAL");
  }
}
assert.ok(locked, "the beam crosses the spike and the lock fires");
assert.ok(glitch, "the brand glitches on the lock");
assert.ok(released, "the lock releases");
assert.ok(E["login-head"].sets > 100, "the head pans every frame");
assert.ok(/^translate\(/.test(E["login-beam"].style.transform));

// routed away (or signed in): the layer ends and nothing is drawn or rescheduled
page.hidden = true;
frames(2);
const sets = E["login-head"].sets;
frames(5);
assert.strictEqual(E["login-head"].sets, sets, "no drawing while the login page is hidden");
assert.ok(!page.classList.contains("is-locked"));
assert.strictEqual(E["login-status"].textContent, "NORMAL");
const pending = queue.length; // only the background canvas still draws: the login layer is gone
frames(3);
assert.strictEqual(E["login-head"].sets, sets);
assert.strictEqual(queue.length, pending);

// back on the login page the sweep starts again
page.hidden = false;
M.loginEnter();
frames(3);
assert.ok(E["login-head"].sets > sets);

// a hidden tab stops it too
document.hidden = true;
frames(3);
const after = E["login-head"].sets;
frames(3);
assert.strictEqual(E["login-head"].sets, after);
"""


def test_login_scene_stops_when_hidden_and_locks_on_the_spike(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "scene.js"
    script.write_text(LOGIN_SCENE_HARNESS, encoding="utf-8")
    r = subprocess.run(
        [node, str(script), str(WEB_DIR / "motion.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr


def test_login_leave_always_continues():
    js = text("motion.js")
    start = js.index("function loginLeave(")
    leave = js[start : js.index("public API")]
    assert "setTimeout" in leave and "done" in leave
    assert re.search(r"setTimeout\([^;]*\b(fin|finish|cont)\b", leave), "a timer must call done"
    assert "catch" in leave
    app = text("app.js")
    sign_in = app[app.index("async function completeSignIn(") :]
    sign_in = sign_in[: sign_in.index("\n}\n")]
    assert 'fx("loginLeave"' in sign_in and "enterApp()" in sign_in
    assert "setTimeout" in sign_in  # app.js carries its own fallback if Motion never answers


def test_login_enter_called_when_login_shows():
    app = text("app.js")
    route = app[app.index("function route()") :]
    route = route[: route.index("\n}\n")]
    assert 'fx("loginEnter")' in route


def test_verified_copy():
    assert "ยืนยันตัวตนแล้ว" in text("index.html") + text("motion.js")


def test_login_scene_css():
    css = text("motion.css")
    for needle in (
        ".login-beam",
        ".login-cam",
        ".login-floor",
        ".login-scan",
        "@keyframes login-floor",
    ):
        assert needle in css, needle
    assert re.search(r"\.login-cam[^{]*\{[^}]*position:\s*fixed", css)
    assert re.search(r"\.login-beam\s*\{[^}]*mix-blend-mode:\s*screen", css)


def test_login_leave_calls_done_at_once_when_off(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "leave.js"
    script.write_text(
        """
const assert = require("assert");
const classes = new Set();
globalThis.document = {
  hidden: false,
  documentElement: {
    classList: { toggle: (c, on) => (on ? classes.add(c) : classes.delete(c)) },
    setAttribute() {},
  },
  getElementById: () => null,
  addEventListener() {},
};
globalThis.addEventListener = () => {};
require(process.argv[2]);
let n = 0;
globalThis.Motion.loginLeave(() => { n += 1; });
assert.strictEqual(n, 1, "done must run at once before init / when off");
globalThis.Motion.loginLeave(() => { n += 1; throw new Error("done may throw"); });
assert.strictEqual(n, 2);
globalThis.Motion.loginEnter();
globalThis.Motion.loginEnter();
""",
        encoding="utf-8",
    )
    cmd = [node, str(script), str(WEB_DIR / "motion.js")]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


# ---- command-center motion: hero radar, alert burst, card glow ----


def test_alert_burst_rate_limited():
    js = text("motion.js")
    assert "BURST_GAP_MS = 2000" in js
    start = js.index("function alertBurst(")
    assert "BURST_GAP_MS" in js[start : start + 600]
    app = text("app.js")
    fn = app[app.index("function onAlert(") :]
    fn = fn[: fn.index("\n}\n")]
    assert 'fx("alertBurst"' in fn and "severity" in fn[fn.index('fx("alertBurst"') :][:80]


def test_hero_radar_markup():
    html = text("index.html")
    hero = html[html.index('id="hero"') : html.index('class="home-cards"')]
    orb = re.search(r'<span id="hero-orb"[^>]*>(.*?)</span>\s*(?=<)', hero, re.S)
    assert orb is not None
    assert re.search(r'class="orb-radar"[^>]*aria-hidden="true"', hero)
    assert hero.index("orb-radar") > hero.index('id="hero-orb"')
    assert len(re.findall(r'class="orb-ring"[^>]*aria-hidden="true"', hero)) >= 2
    assert re.search(r'<svg\b[^>]*\bid="hero-cam"[^>]*aria-hidden="true"', hero)
    assert "<img" not in hero


def test_edge_flash_once():
    css = text("motion.css")
    blocks = _css_blocks(css)
    rules = [
        b
        for b in blocks
        if "fx-edge" in b[0] and "animation" in b[2] and b[0][0] != "@" and ".fx-off" not in b[0]
    ]
    assert rules, "#fx-edge needs an animation rule"
    for _, _, body, _ in rules:
        assert "infinite" not in body
        assert re.search(r"animation-iteration-count:\s*1\b", body) or re.search(
            r"animation:[^;]*\s1\s*(;|$)", body
        )
    assert "@keyframes fx-edge-flash" in css


def test_radar_rings_camera_and_card_glow_css():
    css = text("motion.css")
    needles = (".orb-radar", ".orb-ring", "#hero-cam", ".fx-sweep", ".stat-card")
    for needle in (*needles, "@keyframes fx-radar"):
        assert needle in css, needle
    # the old conic border light is gone: the HUD panel frame replaces it
    assert "fx-orbit" not in css and ".stat-card::before" not in css
    assert re.search(r"\.stat-card:hover[^{]*\{[^}]*translateY\(-2px\)", css)
    off = [b for b in _css_blocks(css) if ".fx-off" in b[0] and ".orb-radar" in b[0]]
    assert off, "the radar is hidden when effects are off"
    assert len(css.encode("utf-8")) <= 24 * 1024


# ---- command-center motion: chart overlay and crossing shockwave ----


def _js_function(src: str, header: str) -> str:
    start = src.index(header)
    depth, i = 0, src.index("{", start)
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[start : j + 1]
    raise AssertionError(f"{header} is not closed")


def test_crossed_up_contract():
    js = text("app.js")
    body = _js_function(js, "function crossedUp(prev, cur, limit)")
    assert "Number.isFinite" in body and "<= limit" in body
    assert "< cur" in body or "limit < cur" in body
    calls = [m.start() for m in re.finditer(r'fx\("chartCross"', js)]
    assert len(calls) == 1
    guard = js[: calls[0]].rstrip().splitlines()[-1]
    assert guard.lstrip().startswith("if (") and "crossedUp(" in guard  # the guard before the call
    assert (
        "chartCross" not in js[js.index("async function loadSeries") : js.index("function plot(")]
    )
    attach = js[js.index('fx("chartAttach"') :][:400]
    assert "chart.api" in attach and "chart.f" in attach and "limitLine" in attach


def test_chart_attach_replaces_previous():
    js = text("motion.js")
    body = _js_function(js, "function chartAttach(")
    assert "chartDetach()" in body and body.index("chartDetach()") < body.index("addLayer(")
    detach = _js_function(js, "function chartDetach(")
    assert (
        "removeLayer(" in detach
        and "disconnect()" in detach
        and "unsubscribeVisibleTimeRangeChange" in detach
    )
    assert "ResizeObserver" in body and "subscribeVisibleTimeRangeChange" in body
    cross = _js_function(js, "function chartCross(")
    assert "alertBurst" in cross and "=== null" in cross  # null coordinates: only the burst
    draw = _js_function(js, "function chartDraw(")
    assert (
        "getBoundingClientRect" not in draw and "offsetWidth" not in draw
    )  # no layout reads in the loop


def test_chart_overlay_canvas():
    html = text("index.html")
    tag = re.search(r'<canvas[^>]*id="fx-chart"[^>]*>', html)
    assert tag and 'aria-hidden="true"' in tag.group(0)
    assert html.index('id="chart"') < html.index('id="fx-chart"') < html.index('id="chart-empty"')
    css = text("motion.css")
    blocks = _css_blocks(css)
    reduced = [b for b in blocks if "prefers-reduced-motion: reduce" in b[0]]
    assert "#fx-chart" in reduced[0][2] and "display: none" in reduced[0][2]
    assert any(".fx-off #fx-chart" in b[0] and "display: none" in b[2] for b in blocks)
    own = [b for b in blocks if b[0].strip() == "#fx-chart"]
    assert own and "pointer-events: none" in own[0][2] and "position: absolute" in own[0][2]


def test_no_crossing_while_series_loads():
    js = text("app.js")
    call = js[js.index('fx("chartCross"') - 120 : js.index('fx("chartCross"')]
    assert "!chart.loading" in call and "crossedUp(" in call
    handler = js[js.index('$("symbol-select").addEventListener("change"') :][:700]
    assert "chart.loading = true" in handler and "loadSeries()" in handler
    load = js[js.index("async function loadSeries()") :][:420]
    assert "chart.loading = true" in load and "finally" in load and "chart.loading = false" in load


def test_page_enter_wired():
    app = text("app.js")
    body = app[app.index("function route()") :]
    body = body[: body.index("\n}\n")]
    assert 'fx("pageEnter"' in body
    assert "pageShown" in body and "let pageShown = false" in app
    # skipped on the first paint and right after sign-in
    assert re.search(r'pageShown && cameFrom !== "login"[^\n]*fx\("pageEnter"', body)
    js = text("motion.js")
    assert "function pageEnter(" in js and "void node;" not in js
    css = text("motion.css")
    needles = (".fx-wipe", "@keyframes fx-wipe", ".fx-rise", "@keyframes fx-rise")
    for needle in (*needles, "prefers-reduced-motion: no-preference"):
        assert needle in css, needle


def test_motion_size_budget():
    assert len(text("motion.js").encode("utf-8")) <= 40 * 1024
    assert len(text("hud.js").encode("utf-8")) <= 40 * 1024
    assert len(text("motion.css").encode("utf-8")) <= 24 * 1024


# ---- command-center motion: final-review fixes ----


def test_fx_off_does_not_kill_app_animations():
    css = text("motion.css")
    off = [b for b in _css_blocks(css) if ".fx-off" in b[0] and "animation: none" in b[2]]
    assert off
    for prelude, _, _, _ in off:
        assert not re.search(r"\.fx-off\s+\*", prelude), "must not target *"
        for app_class in (".page", ".rail-row", ".flash", ".orb-change", ".ci-line", ".toast"):
            assert app_class not in prelude, app_class
    joined = " ".join(b[0] for b in off)
    owned_all = (
        "#fx-edge",
        ".fx-wipe",
        ".fx-rise",
        ".fx-sweep",
        ".login-floor-rows",
        ".orb-radar",
        ".hud-rec",
    )
    for owned in owned_all:
        assert owned in joined, owned
    js = text("motion.js")
    drop = _js_function(js, "function dropTransient(")
    for cls in ("is-flash", "fx-sweep", "fx-rise", "fx-wipe"):
        assert cls in drop, cls
    assert "dropTransient()" in _js_function(js, "function apply(")
    assert '"animationcancel"' in js


def test_chart_shockwave_is_rate_limited():
    js = text("motion.js")
    cross = _js_function(js, "function chartCross(")
    assert "S.crossAt" in cross and "BURST_GAP_MS" in cross
    assert cross.index("BURST_GAP_MS") < cross.index("O.cross =")


def test_failed_series_load_resets_the_crossing_baseline():
    app = text("app.js")
    inner = _js_function(app, "async function loadSeriesInner(")
    catch = inner[inner.index("catch (e)") : inner.index("if (symbol !== state.symbol)")]
    assert "chart.now.f = null" in catch and "setTau(null)" in catch
    handler = app[app.index('$("symbol-select").addEventListener("change"') :][:700]
    assert "chart.now.f = null" in handler


def test_chart_overlay_stops_drawing_when_hidden():
    js = text("motion.js")
    attach = js[js.index("new G.ResizeObserver") :][:700]
    zero = attach[attach.index("r.width <= 0") :][:260]
    assert "O.w = 0" in zero and "O.h = 0" in zero and "return" in zero
    assert "!O.w || !O.h" in _js_function(js, "function chartDraw(")


def test_login_beam_returns_after_a_failed_sign_in():
    js = text("motion.js")
    leave = _js_function(js, "function loginLeave(")
    assert "Lg.leaving = false" in leave and "addLayer(loginDraw)" in leave


# ---- header: data ticker, CCTV-eye logo, sliding nav indicator ----

TICKER_BODY = r"""
const empty = m.tickerItems();
assert.ok(Array.isArray(empty) && empty.length >= 3);
for (const it of empty) {
  assert.strictEqual(typeof it.label, "string");
  assert.strictEqual(typeof it.value, "string");
  assert.ok(!/NaN|undefined|null/.test(it.label + it.value), JSON.stringify(it));
}
const by = (items, l) => items.find((i) => i.label === l);
assert.strictEqual(by(empty, "MODE").value, "–");
assert.strictEqual(by(empty, "HEALTH").value, "–");
assert.strictEqual(by(empty, "ALERTS 24H").value, "–");
m.setTickerState({
  mode: "replay",
  symbols: ["BTCUSDT", "ETHUSDT"],
  prices: { BTCUSDT: 100.5, ETHUSDT: NaN },
  health: { overall: "ok" },
  alertCountKnown: true,
  alertCount: 3,
});
const it = m.tickerItems();
assert.strictEqual(by(it, "BTCUSDT").value, "100.5");
assert.strictEqual(by(it, "ETHUSDT").value, "–");
assert.strictEqual(by(it, "MODE").value, "REPLAY");
assert.strictEqual(by(it, "HEALTH").value, "OK");
assert.strictEqual(by(it, "ALERTS 24H").value, "3");
m.setTickerState({ symbol: "ETHUSDT" });
assert.strictEqual(by(m.tickerItems(), "ALERTS 24H · ETHUSDT").value, "3");
for (const i of it) assert.ok(!/NaN|undefined/.test(i.label + i.value));
"""


def test_ticker_items_use_state_only(tmp_path):
    _run_motion(tmp_path, "false", TICKER_BODY)


def test_logo_eye_svg():
    html = text("index.html")
    header = re.search(r'<header id="topbar".*?</header>', html, re.S).group(0)
    svg = re.search(r'<svg[^>]*\sid="logo-eye"[^>]*>.*?</svg>', header, re.S)
    assert svg, "no svg#logo-eye in the header"
    assert 'aria-hidden="true"' in svg.group(0).split(">")[0]
    assert 'id="logo-iris"' in svg.group(0) and 'id="logo-ring"' in svg.group(0)
    assert "MARKET IDS" in header and 'class="brand-cur"' in header
    css = text("motion.css")
    assert 'html[data-mood="alert"]' in css and "logo-" in css
    styles = text("styles.css")
    red = re.search(r'html\[data-mood="alert"\] \.brand-mark\s*\{([^}]*)\}', styles)
    assert red and "var(--hud-alert)" in red.group(1)
    stare = re.search(r'html\[data-mood="alert"\] \.iris-core\s*\{([^}]*)\}', styles)
    assert stare and "scale(" in stare.group(1)


def test_ticker_reads_state():
    js = text("app.js")
    assert "function tickerItems(" in js
    body = _js_function(js, "function tickerItems(")
    assert "state." in body and "isNum(" in body and '"–"' in body
    assert 'fx("ticker"' in js
    html = text("index.html")
    strip = re.search(r'<div id="ticker"[^>]*>.*?</div>\s*</div>', html, re.S) or re.search(
        r'<div id="ticker".*?<header id="topbar"', html, re.S
    )
    assert strip and 'aria-hidden="true"' in strip.group(0).split(">")[0]
    assert not re.search(r"\d+\.\d|\d{3,}", strip.group(0)), "a number in the ticker markup"
    for sel in (".tk-track", ".tk-group"):
        assert sel in text("motion.css") or sel in text("styles.css"), sel


def test_nav_slider():
    html = text("index.html")
    nav = re.search(r'<nav class="nav".*?</nav>', html, re.S).group(0)
    ind_tag = nav.split('class="nav-ind"')[1].split(">")[0]
    assert 'class="nav-ind"' in nav and "aria-hidden" in ind_tag
    ind = re.search(r"(?m)^\.nav-ind\s*\{([^}]*)\}", text("styles.css")).group(1)
    assert "transform" in ind and "gradient" not in ind
    js = text("motion.js")
    assert "translate3d" in js or "translateX" in js
    assert 'fx("navTo"' in text("app.js")
    assert ".has-ind" in text("styles.css")  # the static underline is the fallback


def test_header_motion_off_paths():
    css = text("motion.css")
    off = css.split(".fx-off", 1)[1]
    for sel in (".brand-cur", "#logo-ring", ".tk-track", ".nav-ind"):
        assert sel in off, sel
    reduced = css.split("prefers-reduced-motion: reduce", 1)[1].split("}", 1)[0]
    for sel in (".nav-ind", ".brand-cur"):
        assert sel in reduced, sel


def test_header_follows_layout_shifts():
    js, css = text("motion.js"), text("styles.css")
    assert "ResizeObserver" in js and "requestAnimationFrame(run)" in js
    assert '".nav"' in js and "function tickerFit(" in js
    draw = _js_function(js, "function eyeDraw(")
    assert "navPlace" not in draw and "ResizeObserver" not in draw
    name = re.search(r"\.brand-name\s*\{([^}]*)\}", css).group(1)
    assert re.search(r"width:\s*calc\(10ch", name)
    mcss = text("motion.css")
    assert ".fx-off .tk-view.is-live .tk-static" in mcss
    assert ".fx-off .iris-core" in mcss


# ---- HUD redesign, task 3: Home layout, tilt, glint, wires, scramble, glitch (hud.js) ----


def test_home_grid_asymmetric():
    css = text("styles.css")
    block = re.search(r"#page-home:not\(\[hidden\]\)\s*\{([^}]*)\}", css).group(1)
    areas = re.search(r"grid-template-areas:([^;]*);", block).group(1)
    rows = re.findall(r'"([^"]+)"', areas)
    # the chart is the centre column on every row
    assert rows and all(r.split()[1] == "chart" for r in rows), rows
    assert "grid-area: chart" in css and "display: contents" in css
    assert "minmax(0, 2.5fr)" in block  # the centre column is the widest
    assert "@media (max-width: 1199px)" in css and "@media (max-width: 719px)" in css
    one = css.split("@media (max-width: 719px)", 1)[1]
    assert 'grid-template-areas: "hero" "chart"' in one


def test_scramble_api():
    hud, app = text("hud.js"), text("app.js")
    assert re.search(r"M\.scramble\s*=\s*function", hud)
    assert re.search(r"M\.scramble\s*=\s*function[^{]*\{\s*try", hud)
    assert "SCRAMBLE_MS = 400" in hud
    assert 'fx("scramble"' in app
    helper = _js_function(app, "function setKpiText(")
    assert "node.textContent = text" in helper  # the fallback without hud.js
    assert "setKpiText(box" in app and 'setKpiText($("symbol-price")' in app
    assert 'src="hud.js"' in text("index.html")
    html = text("index.html")
    assert html.index('src="motion.js"') < html.index('src="hud.js"')


def test_tilt_pointer_fine():
    hud = text("hud.js")
    assert 'matchMedia("(pointer: fine)")' in hud
    assert "TILT_SMALL = 6" in hud and "TILT_CHART = 2.5" in hud
    assert "e.buttons" in hud and "selecting()" in hud and "tiltReset" in hud
    # read once per panel entry, not per move
    assert "getBoundingClientRect" in _js_function(hud, "function onPointerMove(")
    # the only other read is the click ripple's, once per click (never per move or per frame)
    assert hud.count("getBoundingClientRect") == 2 and "getBoundingClientRect" in _js_function(
        hud, "function ripple("
    )


def test_wires_hidden_decoration():
    html, hud, mcss = text("index.html"), text("hud.js"), text("motion.css")
    tag = re.search(r'<svg[^>]*id="home-wires"[^>]*>', html).group(0)
    assert 'aria-hidden="true"' in tag
    assert "ResizeObserver" in hud
    assert "layoutWires" in hud and "getTotalLength" not in hud
    draw = _js_function(hud, "function drawScramble(")
    assert "layoutWires" not in draw and "offsetWidth" not in draw
    assert ".fx-off .hud-wires" in mcss
    reduced = mcss.split("prefers-reduced-motion: reduce", 1)[1].split("}", 1)[0]
    assert ".hud-wires" in reduced and ".fx-glint" in reduced
    off = mcss.split(".fx-off", 1)[1]
    for sel in (".hud-wire-pulse", ".fx-glint::before", ".hud-glitch"):
        assert sel in off, sel


def test_hud_js_rules():
    hud = text("hud.js")
    for api in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert api not in hud, api
    assert "://" not in hud.replace("http://www.w3.org/2000/svg", "")
    assert "fx-off" in hud and "removeLayer" in hud and "addLayer" in hud


def test_hero_glitch_once_per_alert_transition():
    hud, mcss = text("hud.js"), text("motion.css")
    assert "GLITCH_GAP_MS = 2000" in hud
    assert 'mood === "alert" && !wasAlert' in hud
    assert "@keyframes hud-glitch" in mcss


def test_scramble_fix_round_1():
    hud, app, mcss = text("hud.js"), text("app.js"), text("motion.css")
    kpi = _js_function(app, "function renderAlertsKpi(")
    assert 'box.textContent = "–"' not in kpi and 'setKpiText(box, "–")' in kpi
    # a job whose node was changed from outside abandons itself instead of writing over it
    draw = _js_function(hud, "function drawScramble(")
    assert "job.last" in draw and "abandon(job)" in draw
    assert "!job.abandoned" in _js_function(hud, "function settle(")
    # a 1 Hz value must not flicker: snaps stamp the node too and the gap is wide
    assert "SCRAMBLE_GAP_MS = 3000" in hud
    sc = _js_function(hud, "function scramble(")
    snap = sc[sc.index("isOff() ||") : sc.index("var job =")]
    assert "_hudScrambleAt = t" in snap
    # screen readers get the final value while it scrambles
    assert 'setAttribute("aria-label", to)' in sc
    assert 'removeAttribute("aria-label")' in _js_function(hud, "function settle(")
    assert "if (isOff()) return" in _js_function(hud, "function layoutWires(")
    assert "accepted exception to transform/opacity-only" in mcss


def test_scramble_behaviour_in_node(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    harness = r"""
const fs = require("fs"), vm = require("vm");
let layers = [], timers = [], clock = 0;
function mkNode(t) { const a = {}; return { textContent: t, setAttribute(k, v) { a[k] = v; }, removeAttribute(k) { delete a[k]; }, a }; }
const root = { classList: { contains: () => false }, getAttribute: () => null };
const doc = { documentElement: root, hidden: false, querySelectorAll: () => [], getElementById: () => null,
  addEventListener() {}, createElement: () => ({ setAttribute() {}, style: { setProperty() {} } }) };
doc.documentElement.addEventListener = () => {};
const M = { addLayer: f => layers.push(f), removeLayer: f => { layers = layers.filter(x => x !== f); } };
const g = { document: doc, Motion: M, performance: { now: () => clock }, setTimeout: (f, ms) => { timers.push(f); return timers.length; },
  matchMedia: () => ({ matches: false }), addEventListener() {}, getSelection: () => null };
g.globalThis = g;
vm.runInNewContext(fs.readFileSync(process.argv[2], "utf8"), g);
const out = {};
function frames(n) { for (let i = 0; i < n; i++) { clock += 50; layers.slice().forEach(f => f(null, clock)); } }
let n = mkNode("0"); M.scramble = g.Motion.scramble;
// normal job ends on its text
M.scramble(n, "1234"); frames(3); out.mid = n.textContent !== "1234"; frames(20); out.normal = n.textContent;
out.label1 = "aria-label" in n.a;
// external write mid-job survives (also through the safety timer)
clock += 5000; n = mkNode("0"); M.scramble(n, "5555"); frames(3); n.textContent = "-"; frames(20); timers.forEach(f => f()); out.external = n.textContent; out.label2 = "aria-label" in n.a;
// external write before the first frame survives
clock += 5000; n = mkNode("0"); M.scramble(n, "7777"); n.textContent = "-"; timers.forEach(f => f()); out.early = n.textContent;
// a new scramble mid-job ends on the new text
clock += 5000; n = mkNode("0"); M.scramble(n, "8888"); frames(3); clock += 10; M.scramble(n, "9999"); frames(30); timers.forEach(f => f()); out.replaced = n.textContent;
console.log(JSON.stringify(out));
"""  # noqa: E501
    script = tmp_path / "h.js"
    script.write_text(harness, encoding="utf-8")
    cmd = [node, str(script), str(WEB_DIR / "hud.js")]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["mid"] is True and out["normal"] == "1234" and out["label1"] is False
    assert out["external"] == "-" and out["label2"] is False
    assert out["early"] == "-"
    assert out["replaced"] == "9999"


# ---- HUD redesign, task 4: plexus background and neon chart ----


def test_plexus_layer():
    hud, js, css = text("hud.js"), text("motion.js"), text("motion.css")
    for const in ("PLEX_MIN = 40", "PLEX_MAX = 70", "PLEX_BEND = 120"):
        assert const in hud, const
    assert "PLEX_SMALL_W = 640" in hud and "pointerFine()" in hud
    assert "addLayer(drawPlexus" in hud.replace("M.addLayer", "addLayer")
    old_grid = ("perspective grid", "GRID_ALPHA", "seedDots", "createLinearGradient")
    for old in (*old_grid, "createRadialGradient"):
        assert old not in js, old
    assert "Gradient(" not in hud
    body = _js_function(hud, "function drawPlexus(")
    assert "getBoundingClientRect" not in body and "offsetWidth" not in body
    crt = re.search(r"(?m)^body::after\s*\{([^}]*)\}", css)
    assert crt and "pointer-events: none" in crt.group(1) and "animation" not in crt.group(1)
    assert "body::after" in css.split("prefers-reduced-motion: reduce")[1].split("}", 1)[0]
    assert ".fx-off body::after" in css


def test_chart_hud_colours():
    js = text("app.js")
    colours = _js_function(js, "function chartColors(")
    assert 'price: cssVar("--hud-line")' in colours
    assert 'f: cssVar("--hud-violet")' in colours
    assert 'alert: cssVar("--hud-alert")' in colours
    point = _js_function(js, "function fPoint(")
    assert "chart.tau" in point and "color" in point
    assert "fPoint" in _js_function(js, "function plot(")
    assert "Array.from(f, fPoint)" in js
    assert "LWC.LineStyle.Dashed" in _js_function(js, "function setTau(")


def test_chart_draw_in():
    hud, app = text("hud.js"), text("app.js")
    reveal = _js_function(hud, "function chartReveal(")
    assert "revealed" in reveal and "isOff()" in reveal and "REVEAL_MS" in hud
    assert "clipPath" in reveal and "inset(" in reveal
    assert reveal.index("revealed = true") < reveal.index("isOff()")  # one shot, even when off
    assert "revealAnim.cancel()" in hud  # effects going off finishes it at once
    load = _js_function(app, "async function loadSeriesInner(")
    assert 'fx("chartReveal")' in load
    assert 'fx("chartReveal")' not in _js_function(app, "function plot(")


# ---- HUD redesign, task 5: login page ----


def test_login_hud():
    html, css, mcss = text("index.html"), text("styles.css"), text("motion.css")
    start = html.index('<section id="page-login"')
    page = html[start : html.index("</section>", start)]
    assert 'data-tag="AUTH · SECURE CHANNEL"' in page
    assert re.search(r'<form id="login-form" class="[^"]*\bhud\b', page)
    assert re.search(r'<form id="signup-form" class="[^"]*\bhud\b', page)
    for ident in (
        "login-user",
        "login-pass",
        "login-remember",
        "login-submit",
        "login-error",
        "signup-form",
        "signup-user",
        "signup-name",
        "signup-pass",
        "signup-pass2",
        "signup-error",
        "signup-line",
        "signup-open",
        "signup-back",
        "login-cam",
        "login-beam",
        "login-lock",
    ):
        assert f'id="{ident}"' in page, ident
    assert "-gradient" not in page.lower()
    assert "-gradient(" not in mcss.replace("conic-gradient(from 0deg, transparent 0 66%", "")
    assert "-gradient(" not in css
    assert re.search(r'<svg class="login-mark"[^>]*aria-hidden="true"', page)  # the eye logo
    assert "login-iris" in page and ".login-iris" in mcss
    assert "ANOMALY · LOCKED" in page
    assert re.search(r"\.login-cam \.lc-lens-dot\s*\{[^}]*fill: var\(--hud-alert\)", mcss)
    # phone: the form comes before the tagline, and the decoration is gone
    assert ".login-hero { display: contents; }" in css


def test_login_typing_code_is_gone():
    html, hud, mcss = text("index.html"), text("hud.js"), text("motion.css")
    assert "typeTagline" not in hud and "typeEnd" not in hud and "login-tagline" not in hud
    assert "is-typing" not in mcss and "login-tagline" not in mcss + text("styles.css")
    assert 'id="login-tagline"' not in html


# ---- HUD redesign, final-review fixes ----


def test_panel_flash_drives_the_fill_not_the_hidden_background():
    css = text("styles.css")
    # a .hud paints its fill (::after) over its own background, so the flash animates the fill
    assert ".hud.flash::after" in css and "animation: hud-flash" in css
    assert re.search(r"@keyframes hud-flash\s*\{[^}]*rgba\(245, 158, 11", css)
    assert re.search(r"\.hud\.flash\s*\{\s*animation:\s*none", css)
    assert 'flash($("card-alerts"))' in text("app.js")


def test_login_description_has_a_permanent_sr_only_copy():
    html = text("index.html")
    full = "กล้องวงจรปิดของตลาดคริปโต เตือนเมื่อการซื้อขายผิดปกติทางสถิติ"
    assert f'<p class="sr-only" id="login-desc">{full}</p>' in html
    assert ".sr-only" in text("styles.css")


def test_cctv_svg_has_no_stray_whitespace_line():
    lines = text("index.html").split("\n")
    assert not [n for n, line in enumerate(lines, 1) if line and not line.strip()]


def test_hero_score_meter_markup_and_logic():
    html, js, css = text("index.html"), text("app.js"), text("styles.css")
    meter = re.search(r'<div class="hero-meter"[^>]*>', html)
    assert meter and 'aria-hidden="true"' in meter.group(0)
    for node in ("hero-meter-read", "hero-meter-fill", "hero-meter-tick"):
        assert f'id="{node}"' in html
    body = _js_function(js, "function renderHeroMeter(")
    assert (
        "chart.now.f" in body and "chart.tau" in body
    )  # the real score and limit, nothing invented
    assert "fmtNum(f, 2)" in body and "fmtNum(tau, 2)" in body  # unknown values read "–"
    assert "f > tau" in body and '"over"' in body
    assert "renderHeroMeter();" in _js_function(js, "function renderHero(")
    assert ".hm-fill.over" in css and "scaleX(" in body  # transform only


def test_live_clocks_on_live_panels_only():
    html = text("index.html")
    for tag in ("CAM-01 · STATUS · LIVE", "CAM-02 · MAIN FEED · LIVE", "CAM-07 · REPLAY"):
        head = re.search(
            rf'<span class="hud-tag" data-tag="{re.escape(tag)}"></span>(.*?)</div>', html
        )
        assert head and 'class="hud-clock" aria-hidden="true"' in head.group(1), tag
    assert html.count('class="hud-clock"') == 3
    js = text("app.js")
    assert 'fx("clockSource", () => thaiClock(eventNowUs(), true) ?? "–")' in js
    assert "setInterval" not in _js_function(js, "function renderHero(")


def test_motion_failure_fallback_and_nav_replace():
    js = text("app.js")
    assert 'classList.toggle("fx-off", fxOff())' in _js_function(js, "function fxApply(")
    assert "placeNavMark();" in _js_function(js, "function applyRoleGates(")
    assert 'fx("navTo"' in _js_function(js, "function placeNavMark(")
    apply_fn = _js_function(text("motion.js"), "function apply(off)")
    assert "tickerFit();" in apply_fn.split("} else {")[1]


def test_phone_home_has_no_empty_replay_row_and_glow_follows_violet():
    css = text("styles.css")
    phone = css.split("@media (max-width: 719px)")[1].split("\n}\n", 1)[0]
    hidden = (
        ':has(#replay-bar[hidden]) { grid-template-areas: "hero" "chart" "s1" "s2" "s3" "alerts"; }'
    )
    assert hidden in phone
    assert "--line-f-glow: rgba(124, 58, 237, 0.45)" in css and "167, 139, 250" not in css
    assert "--hud-violet: #7c3aed" in css


def test_glitch_is_slow_enough():
    mcss = text("motion.css")
    assert "steps(6)" not in mcss
    # at most 3 jumps in a second: a 0.8 s run holds each of its stops for 0.4 s
    anim = re.search(r"\.hud-glitch \{ animation: hud-glitch ([\d.]+)s steps\(1\) 1", mcss)
    assert anim and float(anim.group(1)) >= 0.7
    frames = re.search(r"@keyframes hud-glitch \{(.*?)\n\}", mcss, re.S).group(1)
    assert len(re.findall(r"\d+% \{", frames)) <= 3


HUD_HARNESS = r"""
const fs = require("fs"), vm = require("vm");
let layers = [], timers = [], intervals = [], cleared = [], clock = 0, off = false, observers = [];
const cls = () => { const s = new Set(); return { add: c => s.add(c), remove: c => s.delete(c), contains: c => s.has(c) }; };
function mk(o) {
  return Object.assign({ textContent: "", attrs: {}, children: [], l: {}, className: "", classList: cls(), hidden: false, disabled: false,
    style: { setProperty(k, v) { this[k] = v; }, removeProperty(k) { delete this[k]; } }, offsetHeight: 40,
    setAttribute(k, v) { this.attrs[k] = v; }, removeAttribute(k) { delete this.attrs[k]; },
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    appendChild(c) { this.children.push(c); c.parentNode = this; return c; },
    removeChild(c) { this.children = this.children.filter(x => x !== c); c.parentNode = null; return c; },
    addEventListener(t, f) { (this.l[t] = this.l[t] || []).push(f); },
    querySelector(sel) { return sel === ":scope > .fx-ripple" ? this.children.find(c => c.className === "fx-ripple") || null : null; },
    closest() { return this; }, getBoundingClientRect() { return { left: 10, top: 10, width: 100, height: 30 }; } }, o);
}
const root = mk({}); root.classList = { contains: c => c === "fx-off" && off, add() {}, remove() {} }; root.getAttribute = () => null;
const page = mk({}); const canvas = mk({}); const rec = { bent: 0 };
const ctx2d = ({ clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, fillRect() {},
  quadraticCurveTo() { rec.bent++; }, set strokeStyle(v) {}, set fillStyle(v) {}, set lineWidth(v) {}, set globalAlpha(v) {} });
canvas.getContext = () => ctx2d;
const clocks = [mk({ textContent: "-" }), mk({ textContent: "-" })];
const byId = { "page-login": page, "fx-bg": canvas };
const doc = { documentElement: root, hidden: false, getElementById: id => byId[id] || null, createElement: () => mk({}),
  querySelectorAll: sel => (sel === ".hud-clock" ? clocks : []), addEventListener(t, f) { (doc.l[t] = doc.l[t] || []).push(f); }, l: {} };
const M = { addLayer: f => layers.push(f), removeLayer: f => { layers = layers.filter(x => x !== f); }, bg: () => ({ w: 400, h: 400, rgb: [0, 229, 255] }) };
class MO { constructor(f) { this.f = f; observers.push(this); } observe() {} }
const wl = {};
const g = { document: doc, Motion: M, performance: { now: () => clock }, matchMedia: q => ({ matches: q.includes("pointer: fine") }),
  setTimeout: (f, ms) => { timers.push(f); return timers.length; }, clearTimeout() {},
  setInterval: (f, ms) => { intervals.push(f); return intervals.length; }, clearInterval: id => cleared.push(id),
  addEventListener(t, f) { (wl[t] = wl[t] || []).push(f); }, getSelection: () => null, getComputedStyle: () => ({ position: "static" }),
  MutationObserver: MO, Math: Object.assign(Object.create(Math), { random: () => 0.5 }) };
g.globalThis = g;
vm.runInNewContext(fs.readFileSync(process.argv[2], "utf8"), g);
const fire = () => observers.forEach(o => o.f());
const out = {};
// clock: one shared timer, written once a second, static while off
const before = intervals.length;
let now = "10:00:00";
M.clockSource(() => now);
out.c0 = [clocks[0].textContent, clocks[1].textContent];
now = "10:00:01"; intervals[intervals.length - 1]();
out.c1 = clocks[0].textContent;
off = true; fire(); now = "10:00:02"; intervals[intervals.length - 1]();
out.c2 = clocks[0].textContent; out.c2cleared = cleared.length > 0;
off = false;
out.oneTimer = intervals.length - before;
// ripple
const btn = mk({});
const click = (b, extra) => doc.l.click.forEach(f => f(Object.assign({ target: b, clientX: 60, clientY: 20, detail: 1 }, extra)));
click(btn);
const wrap = btn.children[0];
out.r0 = [btn.children.length, wrap && wrap.className, wrap && wrap.attrs["aria-hidden"], btn.style.position, wrap && wrap.children[0].style.left];
timers.slice().forEach(f => f());
out.r1 = [btn.children.length, "position" in btn.style];
off = true; click(btn); out.r2 = btn.children.length; off = false;
const dis = mk({ disabled: true }); click(dis); out.r3 = dis.children.length;
click(btn, { detail: 0 }); out.r4 = btn.children[0].children[0].style.left;
// plexus: lines bend toward the pointer, and stop bending when the pointer leaves the window
const draw = layers.find(f => f.name === "drawPlexus");
wl.pointermove.forEach(f => f({ clientX: 200, clientY: 200, pointerType: "mouse" }));
rec.bent = 0; draw(ctx2d, 0, 0.03); out.p0 = rec.bent > 0;
(root.l.mouseleave || []).forEach(f => f());
rec.bent = 0; draw(ctx2d, 0, 0.03); out.p1 = rec.bent;
out.pointerleaveOnDoc = !!(doc.l.pointerleave && doc.l.pointerleave.length);
console.log(JSON.stringify(out));
"""  # noqa: E501


def test_hud_behaviour_in_node(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    script = tmp_path / "hud_h.js"
    script.write_text(HUD_HARNESS, encoding="utf-8")
    cmd = [node, str(script), str(WEB_DIR / "hud.js")]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["c0"] == ["10:00:00", "10:00:00"] and out["c1"] == "10:00:01"
    assert out["c2"] == "10:00:01" and out["c2cleared"] is True  # off: static
    assert out["oneTimer"] == 1
    assert out["r0"][:4] == [1, "fx-ripple", "true", "relative"] and out["r0"][4] == "50px"
    assert out["r1"] == [0, False]  # removed, and the button's position restored
    assert out["r2"] == 0 and out["r3"] == 0  # off, and disabled: no ripple
    assert out["r4"] == "50px"  # a keyboard press ripples from the centre
    assert out["p0"] is True and out["p1"] == 0 and out["pointerleaveOnDoc"] is False


def test_naming_rule_badge_reads_technique_source():
    js = text("app.js")
    assert "a.technique_source" in js and "กฎระบุเทคนิค" in js
    assert js.count("sourceBadge(a)") == 3  # the definition's use plus card and detail head


# ---- the IDS assistant: floating button, panel, per-reply mode badge ----


def _chat_section(js: str) -> str:
    start = js.index("// ---- chat")
    return js[start : js.index("// ---- /chat", start)]


def test_chat_fab_and_panel_exist():
    html = text("index.html")
    fab = re.search(r"<button\b[^>]*\bid=\"chat-fab\"[^>]*>", html)
    assert fab and re.search(r'aria-label="[^"]+"', fab.group(0))
    assert 'aria-controls="chat-panel"' in fab.group(0) and 'aria-expanded="false"' in fab.group(0)
    assert re.search(r"\shidden[\s>]", fab.group(0))  # shown by app.js once the app is entered
    panel = re.search(r"<(?:aside|section|div)\b[^>]*\bid=\"chat-panel\"[^>]*>", html)
    assert panel and re.search(r"\shidden[\s>]", panel.group(0))
    for i in ("chat-log", "chat-chips", "chat-form", "chat-input", "chat-send", "chat-close"):
        assert f'id="{i}"' in html, i
    log = re.search(r"<div\b[^>]*\bid=\"chat-log\"[^>]*>", html).group(0)
    assert 'aria-live="polite"' in log
    assert re.search(r"<textarea\b[^>]*\bid=\"chat-input\"", html)
    assert re.search(r'<button\b[^>]*id="chat-send"[^>]*type="submit"', html) or re.search(
        r'<button\b[^>]*type="submit"[^>]*id="chat-send"', html
    )
    assert "ผู้ช่วย IDS" in html
    assert "ข้อมูลนี้ไม่ใช่คำแนะนำการลงทุน · อย่าพิมพ์ข้อมูลส่วนตัว" in html
    css = text("styles.css")
    assert "/* chat */" in css
    chat_css = css[css.index("/* chat */") :]
    assert ".chat-badge-llm" in chat_css and ".chat-badge-fallback" in chat_css
    assert "@media (max-width: 719px)" in chat_css  # the full-screen bottom sheet
    assert ".fx-off .chat-" in chat_css  # the ลดเอฟเฟกต์ switch stops the chat loops too


CHAT_HEAD = r"""
FakeNode.prototype.focus = function () { document.activeElement = this; };
const resp = (status, body) => ({ ok: status >= 200 && status < 300, status, json: async () => body });
let replies = [];
let cfg = { llm: true, provider: "gemini" };
const calls = [];
globalThis.fetch = (path, opts) => {
  calls.push({ path, opts });
  if (path === "/api/chat/config") return Promise.resolve(resp(200, cfg));
  const next = replies.shift();
  return typeof next === "function" ? next() : Promise.resolve(next);
};
const $ = (id) => document.getElementById(id);
const fire = (n, type, ev) => { for (const f of (n.listeners && n.listeners[type]) || []) f(ev); };
const has = (cls) => (n) => n.classList.contains(cls);
const inLog = (cls) => walk($("chat-log"), has(cls));
const chatCalls = () => calls.filter((c) => c.path === "/api/chat");
const reply = (o) => resp(200, { reply: "ตอบ", mode: "llm", intent: "general", sources: [], ...o });
$("chat-panel").hidden = true;
$("chat-fab").hidden = true;
m.setMe({ username: "u", role: "viewer", auth_enabled: true });
m.setView("app");
m.setRoute("home");
location.hash = "#/home";
m.bindChat();
m.chatSync();
const run = (f) => f().then(() => console.log("ok"), (e) => { console.error(e); process.exit(1); });
"""  # noqa: E501

CHAT_OPEN_BODY = r"""
run(async () => {
  const fab = $("chat-fab"), panel = $("chat-panel"), input = $("chat-input");
  assert.strictEqual(fab.hidden, false, "shown in the app");
  fab.click();
  assert.strictEqual(panel.hidden, false);
  assert.strictEqual(document.activeElement, input);
  assert.strictEqual(fab.getAttribute("aria-expanded"), "true");
  await tick(); await tick();
  assert.strictEqual($("chat-status").textContent, "เชื่อมต่อ AI แล้ว");
  const esc = { key: "Escape", preventDefault() { this.prevented = true; } };
  assert.strictEqual(m.onChatKey(esc), true);
  assert.ok(esc.prevented);
  assert.strictEqual(panel.hidden, true);
  assert.strictEqual(fab.hidden, false);
  assert.strictEqual(fab.getAttribute("aria-expanded"), "false");
  assert.strictEqual(document.activeElement, fab);
  assert.strictEqual(m.onChatKey({ key: "Escape", preventDefault() {} }), false, "closed: not ours");
  // the close button, and the config line without a key
  cfg = { llm: false, provider: null };
  fab.click();
  await tick(); await tick();
  assert.strictEqual($("chat-status").textContent, "ใช้คำตอบมาตรฐาน (ยังไม่ได้ตั้ง key)");
  $("chat-close").click();
  assert.strictEqual(panel.hidden, true);
  assert.strictEqual(document.activeElement, fab);
  // never on the sign-in page; an open panel closes and the talk is forgotten
  fab.click();
  m.renderChatMessage({ role: "user", text: "ลับ" });
  m.setRoute("login");
  m.chatSync();
  assert.strictEqual(fab.hidden, true);
  assert.strictEqual(panel.hidden, true);
  assert.strictEqual($("chat-log").children.length, 0);
  // a new alert while the panel is closed lights the dot; opening clears it
  m.setRoute("home");
  m.chatSync();
  m.chatNoteAlert();
  assert.strictEqual($("chat-fab-dot").hidden, false);
  fab.click();
  assert.strictEqual($("chat-fab-dot").hidden, true);
  m.chatNoteAlert();
  assert.strictEqual($("chat-fab-dot").hidden, true, "open: already seen");
});
"""  # noqa: E501

CHAT_CHIPS_BODY = r"""
run(async () => {
  location.hash = "#/alerts/a1";
  m.getState().alerts.set("a1", { alert_id: "a1", symbol: "PEPEUSDT" });
  const ctx = m.chatContext();
  assert.deepStrictEqual(ctx, { alert_id: "a1", symbol: "PEPEUSDT" });
  const chips = m.chatChips(ctx);
  assert.strictEqual(chips[0], "อธิบายการเตือนนี้");
  assert.ok(!chips.includes("เหรียญนี้เคยถูกเตือนบ่อยไหม"));
  location.hash = "#/home";
  assert.deepStrictEqual(m.chatContext(), {});
  assert.deepStrictEqual(m.chatChips({}), ["ตอนนี้มีอะไรผิดปกติบ้าง", "ควรซื้อ PEPE ไหม", "pump and dump คืออะไร"]);
  m.getState().symbols = ["DOGEUSDT", "BTCUSDT"];
  m.getState().checkSymbol = "DOGEUSDT";
  location.hash = "#/check";
  assert.deepStrictEqual(m.chatContext(), { symbol: "DOGEUSDT" });
  assert.deepStrictEqual(m.chatChips(m.chatContext()), [
    "เหรียญนี้เคยถูกเตือนบ่อยไหม", "ตอนนี้มีอะไรผิดปกติบ้าง", "ควรซื้อ DOGE ไหม", "pump and dump คืออะไร"]);
  // the panel draws them as buttons; a click asks that question
  location.hash = "#/home";
  $("chat-fab").click();
  const buttons = $("chat-chips").children;
  assert.deepStrictEqual(buttons.map((b) => b.textContent), m.chatChips({}));
  assert.ok(buttons.every((b) => b.tagName === "BUTTON"));
  replies = [reply({})];
  buttons[0].click();
  await tick(); await tick();
  assert.strictEqual(JSON.parse(chatCalls()[0].opts.body).message, "ตอนนี้มีอะไรผิดปกติบ้าง");
});
"""  # noqa: E501

CHAT_BADGE_BODY = r"""
run(async () => {
  $("chat-fab").click();
  replies = [reply({ reply: "คะแนน 3.41 สูงกว่าเส้น", mode: "llm" }), reply({ reply: "แม่แบบ", mode: "fallback", intent: "advice" })];
  await m.sendChat("อธิบาย");
  await m.sendChat("ควรซื้อไหม");
  const badges = inLog("chat-badge");
  assert.deepStrictEqual(badges.map((b) => b.textContent), ["AI", "คำตอบมาตรฐาน"]);
  assert.ok(badges[0].classList.contains("chat-badge-llm"));
  assert.ok(badges[1].classList.contains("chat-badge-fallback"));
  assert.deepStrictEqual(inLog("chat-num").map((n) => n.textContent), ["3.41"]);
  assert.deepStrictEqual(inLog("chat-user").map((n) => n.textContent), ["อธิบาย", "ควรซื้อไหม"]);
  // the body: message, the earlier turns (memory only), the page context; nothing about the user
  const first = JSON.parse(chatCalls()[0].opts.body);
  const second = JSON.parse(chatCalls()[1].opts.body);
  assert.deepStrictEqual(Object.keys(first).sort(), ["context", "history", "message"]);
  assert.deepStrictEqual(first.history, []);
  assert.deepStrictEqual(second.history, [
    { role: "user", text: "อธิบาย" }, { role: "assistant", text: "คะแนน 3.41 สูงกว่าเส้น" }]);
  assert.ok(!chatCalls()[0].opts.body.includes('"u"'));
  for (let i = 0; i < 5; i += 1) {
    replies.push(reply({}));
    await m.sendChat(`ข้อ ${i}`);
  }
  const last = JSON.parse(chatCalls()[chatCalls().length - 1].opts.body);
  assert.strictEqual(last.history.length, 6, "at most 6 turns go back");
});
"""  # noqa: E501

CHAT_XSS_BODY = r"""
run(async () => {
  $("chat-fab").click();
  const evil = "<img src=x onerror=1>";
  replies = [reply({ reply: evil, sources: [{ kind: "alert", id: "a1", label_th: evil }] })];
  await m.sendChat(evil);
  assert.strictEqual(walk($("chat-log"), (n) => n.tagName === "IMG").length, 0);
  assert.ok(inLog("chat-bot")[0].textContent.includes(evil));
  assert.strictEqual(inLog("chat-user")[0].textContent, evil);
});
"""  # noqa: E501

CHAT_SOURCES_BODY = r"""
run(async () => {
  $("chat-fab").click();
  m.getState().symbols = ["PEPEUSDT"];
  replies = [reply({ sources: [
    { kind: "alert", id: "a1", label_th: "การเตือน PEPE" },
    { kind: "check", id: "PEPEUSDT", label_th: "เช็กก่อนซื้อ PEPEUSDT" },
    { kind: "track", id: "track", label_th: "ผลย้อนหลังของระบบ" },
    { kind: "other", id: "x", label_th: "อื่นๆ" },
  ] })];
  await m.sendChat("ถาม");
  const links = walk($("chat-log"), (n) => n.tagName === "A");
  assert.deepStrictEqual(links.map((a) => [a.getAttribute("href"), a.textContent]), [
    ["#/alerts/a1", "การเตือน PEPE"], ["#/check", "เช็กก่อนซื้อ PEPEUSDT"], ["#/track", "ผลย้อนหลังของระบบ"]]);
  assert.ok(inLog("chat-sources")[0].textContent.includes("อื่นๆ"), "an unknown kind stays plain text");
  links[1].click(); // the check page opens on that coin
  assert.strictEqual(m.getState().checkSymbol, "PEPEUSDT");
});
"""  # noqa: E501

CHAT_PENDING_BODY = r"""
run(async () => {
  $("chat-fab").click();
  let release;
  replies = [() => new Promise((r) => { release = () => r(reply({ reply: "เสร็จ" })); })];
  const input = $("chat-input"), send = $("chat-send");
  const enter = () => ({ key: "Enter", shiftKey: false, preventDefault() { this.prevented = true; } });
  input.value = "ถามหนึ่ง";
  const e1 = enter();
  fire(input, "keydown", e1);
  assert.ok(e1.prevented, "Enter sends, not a newline");
  await tick();
  assert.strictEqual(send.disabled, true);
  assert.strictEqual(input.value, "");
  input.value = "ถามสอง";
  fire(input, "keydown", enter());
  fire($("chat-form"), "submit", enter());
  await tick();
  assert.strictEqual(inLog("chat-user").length, 1, "no second bubble while waiting");
  assert.strictEqual(chatCalls().length, 1);
  release();
  await tick(); await tick(); await tick();
  assert.strictEqual(send.disabled, false);
  assert.strictEqual(inLog("chat-bot").length, 1);
  const shift = { key: "Enter", shiftKey: true, preventDefault() { this.prevented = true; } };
  fire(input, "keydown", shift);
  assert.ok(!shift.prevented, "Shift+Enter keeps the newline");
  assert.strictEqual(chatCalls().length, 1);
  input.value = "   ";
  fire(input, "keydown", enter());
  await tick();
  assert.strictEqual(chatCalls().length, 1, "blank text is not sent");
});
"""  # noqa: E501

CHAT_TYPING_BODY = r"""
run(async () => {
  $("chat-fab").click();
  let release;
  replies = [() => new Promise((r) => { release = () => r(reply({ reply: "มาแล้ว" })); })];
  const done = m.sendChat("ถาม");
  await tick();
  const typing = inLog("chat-typing");
  assert.strictEqual(typing.length, 1);
  assert.strictEqual(walk(typing[0], has("chat-dot")).length, 3);
  release();
  await done;
  assert.strictEqual(inLog("chat-typing").length, 0);
  assert.ok(inLog("chat-bot")[0].textContent.includes("มาแล้ว"));
});
"""  # noqa: E501

CHAT_429_BODY = r"""
run(async () => {
  $("chat-fab").click();
  const busy = "ส่งข้อความถี่เกินไป กรุณารอสักครู่แล้วลองใหม่";
  replies = [
    resp(429, { detail: busy }),
    () => Promise.reject(new TypeError("Failed to fetch")),
    resp(500, { detail: "Internal Server Error" }),
  ];
  await m.sendChat("หนึ่ง");
  await m.sendChat("สอง");
  await m.sendChat("สาม");
  const errs = inLog("chat-err").map((n) => n.textContent);
  assert.deepStrictEqual(errs, [busy, "ส่งข้อความไม่สำเร็จ ลองใหม่อีกครั้ง", "ส่งข้อความไม่สำเร็จ ลองใหม่อีกครั้ง"]);
  assert.strictEqual($("chat-send").disabled, false);
  assert.strictEqual(inLog("chat-typing").length, 0);
  // a failed turn is not sent back as history
  replies = [reply({})];
  await m.sendChat("สี่");
  assert.deepStrictEqual(JSON.parse(chatCalls()[3].opts.body).history, []);
});
"""  # noqa: E501


def test_chat_open_close_and_escape(tmp_path):
    _run_dom(tmp_path, "false", CHAT_HEAD + CHAT_OPEN_BODY)
    js = text("app.js")
    body = _js_function(js, "function onPresenterKey(ev)")
    assert body.index("onOverlayKey(ev)") < body.index("onChatKey(ev)")


def test_chat_chips_follow_page(tmp_path):
    _run_dom(tmp_path, "false", CHAT_HEAD + CHAT_CHIPS_BODY)


def test_chat_renders_mode_badge_per_reply(tmp_path):
    _run_dom(tmp_path, "false", CHAT_HEAD + CHAT_BADGE_BODY)


def test_chat_no_innerhtml(tmp_path):
    chat = _chat_section(text("app.js"))
    for api in ("innerHTML", "outerHTML", "insertAdjacentHTML", "DOMParser"):
        assert api not in chat, api
    _run_dom(tmp_path, "false", CHAT_HEAD + CHAT_XSS_BODY)


def test_chat_sources_become_links(tmp_path):
    _run_dom(tmp_path, "false", CHAT_HEAD + CHAT_SOURCES_BODY)


def test_chat_send_disabled_while_pending(tmp_path):
    _run_dom(tmp_path, "false", CHAT_HEAD + CHAT_PENDING_BODY)


def test_chat_shows_typing_then_reply(tmp_path):
    _run_dom(tmp_path, "false", CHAT_HEAD + CHAT_TYPING_BODY)


def test_chat_429_shows_thai_message(tmp_path):
    _run_dom(tmp_path, "false", CHAT_HEAD + CHAT_429_BODY)


def test_chat_fields_read_by_app_js_exist(client):
    cfg = client.get("/api/chat/config").json()
    assert reads("chatCfg") and reads("chatCfg") <= set(cfg)
    r = client.post("/api/chat", json={"message": "ตอนนี้มีอะไรผิดปกติบ้าง", "history": []})
    assert r.status_code == 200
    body = r.json()
    assert reads("chatRes") and reads("chatRes") <= set(body)
    source = {"kind", "id", "label_th"}  # chat.context builds every source with these keys
    assert all(set(s) == source for s in body["sources"])
    assert reads("src") and reads("src") <= source


def _specificity(sel: str) -> tuple[int, int, int]:
    sel = re.sub(r"::[\w-]+", " ", sel)
    ids = len(re.findall(r"#[\w-]+", sel))
    classes = len(re.findall(r"\.[\w-]+|\[[^\]]+\]|:(?!not\()[\w-]+", sel))
    tags = len(re.findall(r"(?:^|[\s>+~])([a-z][\w-]*)", sel))
    return ids, classes, tags


def _fab_icon_display(css: str, icon: str, expanded: bool) -> str:
    """The display that wins for the fab's `icon` (an svg with that class) in the given state."""
    best = None
    for n, (prelude, depth, body, _) in enumerate(_css_blocks(css)):
        if depth or "display" not in body or prelude.startswith("@"):
            continue
        for sel in (s.strip() for s in prelude.split(",")):
            if not sel.startswith(".chat-fab") or "::" in sel or ":hover" in sel:
                continue
            open_only = '[aria-expanded="true"]' in sel
            if open_only and not expanded:
                continue
            last = sel.split()[-1] if " " in sel else ""
            if last not in (f".{icon}", "svg"):
                continue
            value = re.search(r"display:\s*([\w-]+)", body).group(1)
            key = (_specificity(sel), n)
            if best is None or key > best[0]:
                best = (key, value)
    assert best, icon
    return best[1]


def test_chat_fab_shows_one_icon_per_state():
    css = text("styles.css")
    assert _fab_icon_display(css, "chat-fab-icon", expanded=False) == "block"
    assert _fab_icon_display(css, "chat-fab-x", expanded=False) == "none"
    assert _fab_icon_display(css, "chat-fab-icon", expanded=True) == "none"
    assert _fab_icon_display(css, "chat-fab-x", expanded=True) == "block"
    js = text("app.js")
    assert 'setAttribute("aria-expanded", "true")' in _js_function(js, "function openChat()")
    assert 'setAttribute("aria-expanded", "false")' in _js_function(js, "function closeChat(")


def test_chat_sheet_is_opaque_on_a_phone():
    css = text("styles.css")
    chat = css[css.index("/* chat */") :]
    phone = re.search(r"@media \(max-width: 719px\) \{(.*?)\n\}", chat, re.S).group(1)
    assert re.search(r"\.chat-panel\s*\{[^}]*background:\s*var\(--hud-bg\)", phone)
    assert re.search(r"\.chat-panel::after\s*\{[^}]*background:\s*var\(--glass-solid\)", phone)

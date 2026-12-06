"""Server-side context for the IDS assistant: the system's own data for one question.

Everything here comes from functions the API already uses, so the template reply (Task 3) and the
LLM (Task 5) answer from the same facts. `allowed` lists every finite number placed into `data`
(plus what the alert explainer allows), so a reply's numbers can be checked against it. Raw
microsecond stamps are never put into `data`; times are Thai clock strings.
"""

import copy
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from idsai.detection.taxonomy import load_taxonomy
from idsai.product.chat.intent import Intent
from idsai.product.check import check, coin_history, now_us_of
from idsai.product.explainer import explain, history_line
from idsai.product.explainer.template import allowed_numbers, numbers_in
from idsai.product.outcomes import track_record

if TYPE_CHECKING:  # the API will import this package: no import cycle at runtime
    from idsai.product.api.state import AppState

BANGKOK = timezone(timedelta(hours=7), "Asia/Bangkok")  # no DST in Thailand
RECENT_ALERTS = 5
NEWS_MAX = 5
TAXONOMY_DESC_CHARS = 100
# free text from outside (news) and ids: their digits are not quotable facts
_NO_SCAN_KEYS = {"news", "alert_id", "id", "symbol", "url", "glossary"}


@dataclass(frozen=True)
class ChatContext:
    intent: Intent
    symbol: str | None
    data: dict[str, Any]
    allowed: list[float]
    sources: list[dict[str, str]]


def th_time(t_us: int) -> str:
    """Thai date and clock (UTC+7): '02/03 15:05 น.'."""
    return datetime.fromtimestamp(t_us / 1_000_000, BANGKOK).strftime("%d/%m %H:%M") + " น."


def _numbers(x: Any, out: list[float], key: str | None = None) -> None:
    if key in _NO_SCAN_KEYS:
        return
    if isinstance(x, bool) or x is None:
        return
    if isinstance(x, (int, float)):
        if math.isfinite(x):
            out.append(float(x))
    elif isinstance(x, str):
        out.extend(numbers_in(x))
    elif isinstance(x, dict):
        for k, v in x.items():
            _numbers(v, out, k)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _numbers(v, out)


def _clean(x: Any) -> Any:
    """`x` with every non-finite float replaced by None, so strict JSON never raises."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _news_item(item: Any) -> dict[str, Any]:
    """A headline without its raw microsecond stamp: the time is a Thai clock string."""
    d = dict(item) if isinstance(item, dict) else {"title": str(item)}
    t = d.pop("published_us", None)
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        try:
            if math.isfinite(t):
                d["published_th"] = th_time(int(t))
        except (ValueError, OverflowError, OSError, TypeError):
            pass  # an impossible stamp: drop it
    return d


def _alert_row(a: Any) -> dict[str, Any]:
    return {
        "alert_id": a.alert_id,
        "symbol": a.symbol,
        "time_th": th_time(a.ts_event_us),
        "technique_id": a.technique_id,
        "phase": a.phase,
        "severity": a.severity,
        "status": a.status,
    }


def _alert_source(a: Any) -> dict[str, str]:
    return {
        "kind": "alert",
        "id": a.alert_id,
        "label_th": f"การเตือน {a.symbol} {th_time(a.ts_event_us)}",
    }


def _check_data(state: "AppState", symbol: str) -> dict[str, Any]:
    tau = None if state.pipeline is None else state.pipeline.chief.tau
    c = check(state.store, symbol, state.pipeline, tau, state.cfg.features.stride_s)
    latest = c["alerts_24h"]["latest"]
    return {
        "label": c["label"],
        "reasons_th": c["reasons_th"],
        "score": None
        if c["score"] is None
        else {"F_now": c["score"]["F_now"], "tau": c["score"]["tau"]},
        "alerts_24h": {
            "count": c["alerts_24h"]["count"],
            "latest": None
            if latest is None
            else {
                "alert_id": latest["alert_id"],
                "time_th": th_time(latest["ts_event_us"]),
                "technique_id": latest["technique_id"],
                "phase": latest["phase"],
                "status": latest["status"],
            },
        },
        "liquidity": c["liquidity"],
    }


def _track_data(state: "AppState") -> dict[str, Any]:
    s = track_record(state.store, RECENT_ALERTS)["summary"]
    keys = ("n_alerts", "n_done", "share_lower_1h", "median_change_1h_pct")
    return {k: s[k] for k in keys}


GLOSSARY: tuple[dict[str, str], ...] = (
    {
        "term": "คะแนนความผิดปกติ (F)",
        "desc_th": "ค่าที่รวมสัญญาณจากหลายชั้นตรวจจับ ยิ่งสูงยิ่งผิดปกติจากภาวะปกติของเหรียญนั้น",
    },
    {
        "term": "เส้นเตือน (τ)",
        "desc_th": "ระดับที่ระบบตั้งไว้ ถ้าคะแนนความผิดปกติข้ามเส้นนี้ ระบบจะแจ้งเตือน",
    },
    {
        "term": "ค่า p",
        "desc_th": "ค่าวัดทางสถิติว่าสถานการณ์ตอนนี้ผิดปกติแค่ไหนเมื่อเทียบกับช่วงปกติ "
        "ยิ่งน้อยยิ่งผิดปกติ ไม่ใช่ตัวเลขบอกโอกาสที่จะเกิดเหตุการณ์ใด",
    },
    {
        "term": "งบแจ้งเตือนต่อวัน",
        "desc_th": "จำนวนการแจ้งเตือนสูงสุดที่ตั้งไว้ต่อเหรียญต่อวัน เพื่อไม่ให้เตือนถี่เกินไป",
    },
    {
        "term": "ทำไมถึงเตือนผิดได้",
        "desc_th": "ระบบจับความผิดปกติทางสถิติ ซึ่งไม่ได้พิสูจน์ว่ามีการปั่นราคา "
        "ตลาดผันผวนตามข่าวหรือสภาพคล่องก็ทำให้เตือนได้ จึงควรดูประกอบกับข้อมูลอื่น",
    },
    {
        "term": "isolation forest",
        "desc_th": "โมเดลชั้น AI ของระบบ ช่วยหาจุดข้อมูลที่แตกต่างจากปกติมาก "
        "โดยดูว่าแยกจุดนั้นออกจากข้อมูลอื่นได้ง่ายแค่ไหน ใช้เป็นหนึ่งในหลายชั้นตรวจจับ",
    },
    {
        "term": "live กับ replay",
        "desc_th": "live คือข้อมูลตลาดจริงที่เข้ามาตอนนี้ replay คือการเล่นข้อมูลย้อนหลังซ้ำเพื่อทดสอบระบบ",
    },
    {
        "term": "หน้าเช็กก่อนซื้อ",
        "desc_th": "หน้าสรุปว่าเหรียญหนึ่งผิดปกติทางสถิติหรือไม่ พร้อมเหตุผล ประวัติการเตือน และสภาพคล่อง "
        "ไม่ได้ชี้ว่าต้องทำรายการใด",
    },
)


def _taxonomy_data() -> list[dict[str, str]]:
    out = []
    for tid, e in load_taxonomy().items():
        desc = " ".join(str(e.get("definition_th", "")).split())
        if len(desc) > TAXONOMY_DESC_CHARS:
            desc = desc[:TAXONOMY_DESC_CHARS].rstrip() + "…"
        out.append({"id": tid, "name_th": e.get("name_th", ""), "desc_th": desc})
    return out


async def build_context(
    state: "AppState", intent: Intent, symbol: str | None, alert_id: str | None
) -> ChatContext:
    """Gather what the answer may use. Unknown alert ids and symbols are ignored, never errors."""
    data: dict[str, Any] = {}
    sources: list[dict[str, str]] = []
    extra: list[float] = []

    alert = state.store.get_alert(alert_id) if alert_id else None
    if alert is not None:
        if symbol is None:
            symbol = alert.symbol
        tech = load_taxonomy().get(alert.technique_id, {})
        data["alert"] = {
            **_alert_row(alert),
            "technique_name_th": tech.get("name_th"),
            "explanation": explain(alert).text_th,
            "history_th": history_line(alert),
        }
        extra.extend(allowed_numbers(alert))
        sources.append(_alert_source(alert))

    if symbol is not None and state.symbols is not None and symbol not in state.symbols:
        symbol = None  # a coin the API does not know

    if symbol is not None and intent in ("coin", "advice", "alert", "overview"):
        now_us = now_us_of(state.pipeline)
        h = coin_history(state.store, symbol, now_us)
        data["history"] = {"d7": h["d7"], "d30": h["d30"], "by_phase_d30": h["by_phase_d30"]}
        data["check"] = _check_data(state, symbol)
        sources.append({"kind": "coin", "id": symbol, "label_th": f"ประวัติการเตือน {symbol}"})
        sources.append({"kind": "check", "id": symbol, "label_th": f"เช็กก่อนซื้อ {symbol}"})
        if alert is None:
            for a in state.store.list_alerts(RECENT_ALERTS, symbol):
                data.setdefault("alerts", []).append(_alert_row(a))
                sources.append(_alert_source(a))
        if state.news is not None:
            try:
                items = await state.news.headlines(symbol)
            except Exception:
                items = []
            data["news"] = [_news_item(i) for i in list(items)[:NEWS_MAX]]
    elif alert is None and intent != "learn":  # learn is about terms: keep room for them
        recent = state.store.list_alerts(RECENT_ALERTS)
        data["alerts"] = [_alert_row(a) for a in recent]
        sources.extend(_alert_source(a) for a in recent)

    if intent == "other":
        data["track"] = _track_data(state)
        sources.append({"kind": "track", "id": "track", "label_th": "ผลย้อนหลังของระบบ"})
    if intent in ("learn", "other"):
        data["glossary"] = [dict(g) for g in GLOSSARY]
    if intent == "learn":
        data["taxonomy"] = _taxonomy_data()

    data = _clean(data)
    allowed: list[float] = []
    _numbers(data, allowed)
    allowed.extend(extra)
    return ChatContext(
        intent=intent,
        symbol=symbol,
        data=data,
        allowed=list(dict.fromkeys(allowed)),
        sources=sources,
    )


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _lists(x: Any, out: list[list]) -> None:
    if isinstance(x, list):
        out.append(x)
        for v in x:
            _lists(v, out)
    elif isinstance(x, dict):
        for v in x.values():
            _lists(v, out)


def context_json(ctx: ChatContext, limit: int = 3000) -> str:
    """Compact JSON of the context (intent, symbol, data). Over `limit`, list tails are dropped
    (largest list first), then whole top-level keys from the end; a value is never cut midway."""
    data = copy.deepcopy(ctx.data)
    obj = {"intent": ctx.intent, "symbol": ctx.symbol, "data": data}
    out = _dumps(obj)
    while len(out) > limit:
        found: list[list] = []
        _lists(data, found)
        found = [x for x in found if x]
        if found:
            max(found, key=lambda x: len(_dumps(x))).pop()
        elif data:
            data.popitem()
        else:
            break
        out = _dumps(obj)
    return out

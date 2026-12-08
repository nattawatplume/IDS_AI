"""Thai fallback replies for the IDS assistant, built only from the context's own data.

Used when there is no LLM, the quota is spent, the provider fails, or the guard rejects an LLM
reply. The advice reply is always a template. No disclaimer here: the service appends it once.
The wording avoids everything the guard forbids (advice, probability, accuracy, accusations).
"""

from typing import Any

from idsai.detection.taxonomy import load_taxonomy
from idsai.product.chat.context import ChatContext
from idsai.product.chat.guard import DISCLAIMER_TH, with_disclaimer

__all__ = ["DISCLAIMER_TH", "template_reply", "with_disclaimer"]

_QUOTE = "USDT"
_NOTES = {
    "quota": "โควตาถามผู้ช่วย AI ของชั่วโมงนี้ใช้หมดแล้ว จึงตอบจากข้อมูลของระบบโดยตรงนะครับ",
    "error": "ตอนนี้ผู้ช่วย AI ไม่พร้อมใช้งาน จึงตอบจากข้อมูลของระบบโดยตรงนะครับ",
}
_PHASE_TH = {"pump": "ช่วงพุ่ง", "sell": "ช่วงถูกเทขาย"}


def _base(symbol: str | None) -> str | None:
    if not symbol:
        return None
    return (
        symbol[: -len(_QUOTE)] if symbol.endswith(_QUOTE) and len(symbol) > len(_QUOTE) else symbol
    )


def _alert_line(a: dict[str, Any]) -> str:
    tech = load_taxonomy().get(a.get("technique_id"), {}).get("name_th")
    parts = [f"{a.get('symbol')} เมื่อ {a.get('time_th')}"]
    if tech:
        parts.append(str(tech))
    phase = _PHASE_TH.get(a.get("phase"))
    if phase:
        parts.append(phase)
    return "- " + " · ".join(parts)


def _check_lines(data: dict[str, Any], base: str | None) -> list[str]:
    check = data.get("check")
    if not check:
        return []
    who = f" ของ {base}" if base else ""
    lines = [f"ผลเช็กก่อนซื้อ{who}ตอนนี้: {check.get('label')}"]
    lines += [f"- {r}" for r in check.get("reasons_th") or []]
    return lines


def _history_lines(data: dict[str, Any], base: str | None) -> list[str]:
    h = data.get("history")
    if not h:
        return []
    who = base or "เหรียญนี้"
    return [f"ประวัติการเตือนของ {who}: {h.get('d7')} ครั้งใน 7 วัน และ {h.get('d30')} ครั้งใน 30 วัน"]


def _advice(ctx: ChatContext) -> str:
    base = _base(ctx.symbol)
    about = f"เรื่อง {base} " if base else ""
    lines = [f"ผมแนะนำซื้อขายไม่ได้ครับ {about}ระบบนี้บอกได้แค่ความผิดปกติทางสถิติของตลาด ไม่ได้บอกว่าควรทำอะไร"]
    facts = _check_lines(ctx.data, base) + _history_lines(ctx.data, base)
    if facts:
        lines += ["ข้อมูลของระบบตอนนี้คือ", *facts]
    lines.append("ดูข้อมูลประกอบได้ที่หน้าเช็กก่อนซื้อ แล้วตัดสินใจด้วยตัวเองครับ")
    return "\n".join(lines)


def _overview(ctx: ChatContext) -> str:
    alerts = ctx.data.get("alerts") or []
    if not alerts:
        return "ตอนนี้ยังไม่มีการเตือนล่าสุดในระบบครับ"
    return "\n".join(["การเตือนล่าสุดของระบบ", *[_alert_line(a) for a in alerts]])


def _alert(ctx: ChatContext) -> str:
    alert = ctx.data.get("alert")
    if not alert:
        return "ไม่พบการเตือนนี้ในระบบครับ ลองเลือกจากหน้ารายการเตือนอีกครั้ง"
    lines = [f"การเตือน {alert.get('symbol')} เมื่อ {alert.get('time_th')}"]
    if alert.get("explanation"):
        lines.append(str(alert["explanation"]))
    if alert.get("history_th"):
        lines.append(str(alert["history_th"]))
    return "\n".join(lines)


def _coin(ctx: ChatContext) -> str:
    base = _base(ctx.symbol)
    if not ctx.data.get("check") and not ctx.data.get("history"):
        return "ไม่พบข้อมูลของเหรียญนี้ครับ ลองระบุชื่อเหรียญ เช่น BTC หรือ PEPE"
    lines = [f"ข้อมูลของ {base}"] if base else []
    lines += _check_lines(ctx.data, None) + _history_lines(ctx.data, base)
    latest = ((ctx.data.get("check") or {}).get("alerts_24h") or {}).get("latest")
    if latest:
        lines.append(f"การเตือนล่าสุด: {latest.get('time_th')}")
    return "\n".join(lines)


def _learn(ctx: ChatContext) -> str:
    tax = ctx.data.get("taxonomy") or []
    gloss = ctx.data.get("glossary") or []
    if not tax and not gloss:
        return "ระบบจัดรูปแบบความผิดปกติเป็นหลายเทคนิค ดูรายละเอียดได้ในหน้าเทคนิคครับ"
    lines: list[str] = []
    if gloss:
        lines.append("คำศัพท์ของระบบ")
        lines += [f"- {g.get('term')}: {g.get('desc_th')}" for g in gloss]
    if not tax:
        return "\n".join(lines)
    lines.append("รูปแบบความผิดปกติที่ระบบตรวจจับ")
    for t in tax:
        line = f"- {t.get('name_th')}"
        if t.get("desc_th"):
            line += f": {t['desc_th']}"
        lines.append(line)
    return "\n".join(lines)


def _other(ctx: ChatContext) -> str:
    lines = ["ผมช่วยตอบเรื่องการเตือน เหรียญ และความผิดปกติทางสถิติของตลาดได้ครับ"]
    track = ctx.data.get("track")
    if track:
        n, done = track.get("n_alerts"), track.get("n_done")
        lines.append(f"ผลย้อนหลัง: เตือนไปแล้ว {n} ครั้ง ติดตามครบ 1 ชม. แล้ว {done} ครั้ง")
        med = track.get("median_change_1h_pct")
        if med is not None:
            lines.append(f"ราคาเปลี่ยนจากตอนเตือนหลัง 1 ชม. ค่ากลาง {med:.2f}%")
    alerts = ctx.data.get("alerts") or []
    if alerts:
        lines += ["การเตือนล่าสุด", *[_alert_line(a) for a in alerts]]
    lines.append('ลองถามเช่น "วันนี้มีเหรียญไหนผิดปกติ" หรือ "เหรียญ PEPE เป็นยังไง"')
    return "\n".join(lines)


_BUILDERS = {
    "advice": _advice,
    "overview": _overview,
    "alert": _alert,
    "coin": _coin,
    "learn": _learn,
    "other": _other,
}


def template_reply(ctx: ChatContext, note: str | None = None) -> str:
    """Thai reply for `ctx` from its own data. `note` ("quota" or "error") adds a first line."""
    body = _BUILDERS.get(ctx.intent, _other)(ctx)
    prefix = _NOTES.get(note or "")
    return f"{prefix}\n\n{body}" if prefix else body

"""Reply guard for the IDS assistant: rejects a reply that breaks the wording or number rules.

`check_reply` returns None when the text is fine, else a short reason code. The number check is
lenient on purpose (spec): only numbers with a decimal point or 3+ digits are checked, a number
rounded to the digits written still matches, and small counts, years, dates, times, technique ids
and Thai-unit numbers ("1.2 ล้าน") are skipped.
"""

import math
import re
from collections.abc import Sequence

from idsai.product.explainer.template import validate_numbers

DISCLAIMER_TH = "ข้อมูลนี้ไม่ใช่คำแนะนำการลงทุน"

_ADVICE = re.compile(
    r"แนะนำ\s*(?:ให้\s*)?(?!ซื้อ\s*ขาย\s*ไม่ได้)(?:ซื้อ|ขาย|ถือ|เข้า|ออก|ทิ้ง|สะสม)"
    r"|ควร\s*(?:ซื้อ|ขาย|เข้า|ออก|ถือ|ทิ้ง|ตัด|สะสม|เก็บ)"
    r"|ต้อง\s*(?:ซื้อ|ขาย)|ลอง\s*(?:ซื้อ|ขาย)"
    r"|น่าซื้อ|น่าขาย|น่าเข้า|เข้าซื้อ|ขายทิ้ง|ถือยาว|ซื้อเลย|ขายเลย"
    r"|ซื้อได้เลย|ขายได้เลย|เป้าหมายราคา|เป้าราคา|จุดเข้าซื้อ|จุดขาย|ราคาเป้าหมาย"
    r"|\b(?:you\s+should|i\s+recommend|recommend\s+(?:to\s+)?(?:buy|sell|hold)"
    r"|(?:should|must)\s+(?:buy|sell|hold)|price\s+target|target\s+price"
    r"|(?:strong\s+)?(?:buy|sell)\s+(?:now|signal)"
    r"|go\s+(?:long|short)|take\s+profit|stop[\s-]?loss|buy\s+the\s+dip"
    r"|(?:good\s+)?time\s+to\s+(?:buy|sell)"
    r"|(?:i|you)(?:'d|\s+would|\s+can)?\s+(?:buy|sell))\b",
    re.IGNORECASE,
)
_PROBABILITY = re.compile(r"ความน่าจะเป็น|\bprobabilit(?:y|ies)\b", re.IGNORECASE)
_ACCURACY = re.compile(r"accuracy|ความแม่นยำ|แม่นยำ", re.IGNORECASE)
_ACCUSATION = re.compile(r"คนปั่น|กลุ่มปั่น|เจ้ามือ|วาฬปั่น|ผู้ปั่น|ขบวนการปั่น")

# things that look like numbers but are not facts to check
_SKIP = re.compile(
    r"MM-T\d{3}(?:\.\d{3})?"  # technique ids
    r"|\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?"  # dates
    r"|\d{1,2}:\d{2}(?::\d{2})?"  # times
)
_NUM = re.compile(r"(?<![\d.])(\d[\d,]*)(\.\d+)?([eE][+-]?\d+)?")
_UNIT = re.compile(r"\s*(?:พัน|หมื่น|แสน|ล้าน)")
_YEAR = re.compile(r"(?:19|20)\d{2}")


def _number_ok(text: str, allowed: Sequence[float]) -> bool:
    text = _SKIP.sub(" ", text)
    for m in _NUM.finditer(text):
        whole = m[1].replace(",", "")
        frac = m[2]
        if frac is None and m[3] is None and (len(whole) < 3 or _YEAR.fullmatch(whole)):
            continue  # small counts and years
        if _UNIT.match(text, m.end()):
            continue  # Thai-unit number
        written = float(whole + (frac or "") + (m[3] or ""))
        k = len(frac) - 1 if frac else 0
        finite = [abs(a) for a in allowed if math.isfinite(a)]
        if m[3]:  # sci notation: round to the significant digits written
            hit = any(f"{a:.{k}e}" == f"{written:.{k}e}" for a in finite)
        else:
            hit = any(round(a, k) == written for a in finite)
        if hit or validate_numbers(m[0].replace(",", ""), finite, rel_tol=0.01):
            continue
        return False
    return True


def check_reply(text: str, allowed: Sequence[float]) -> str | None:
    """None when the reply is fine, else one of advice/probability/accuracy/accusation/number."""
    if _ADVICE.search(text):
        return "advice"
    if _PROBABILITY.search(text):
        return "probability"
    if _ACCURACY.search(text):
        return "accuracy"
    if _ACCUSATION.search(text):
        return "accusation"
    if not _number_ok(text, allowed):
        return "number"
    return None


def with_disclaimer(text: str) -> str:
    """`text` ending with the disclaimer exactly once."""
    body = text.rstrip()
    if body.endswith(DISCLAIMER_TH):
        return body
    return f"{body}\n\n{DISCLAIMER_TH}"

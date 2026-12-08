"""Keyword intent classifier for the IDS assistant.

Order is fixed: advice -> alert -> overview -> learn -> coin -> other.
Advice wins over every other intent so a question that mixes a coin with a
buy/sell/price question is never answered as plain coin info.

Thai has no word spaces, so Thai keywords are matched as substrings of the
lower-cased message. ASCII tokens use ASCII word boundaries.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

Intent = Literal["advice", "overview", "alert", "coin", "learn", "other"]

QUOTE = "USDT"

ADVICE_KEYWORDS: tuple[str, ...] = (
    "ควรซื้อ",
    "ควรขาย",
    "ควรเข้า",
    "ควรออก",
    "ควรถือ",
    "ควรทิ้ง",
    "ควรตัด",
    "ควรลง",
    "ซื้อดี",
    "ขายดี",
    "เข้าดี",
    "ถือต่อ",
    "ถือยาว",
    "ถือดี",
    "ทันไหม",
    "ทันมั้ย",
    "ทันหรือ",
    "จะขึ้น",
    "จะลง",
    "จะร่วง",
    "จะพุ่ง",
    "จะปั๊ม",
    "จะดีด",
    "จะเด้ง",
    "จะดิ่ง",
    "จะแดง",
    "จะเขียว",
    "จะรวย",
    "จะกำไร",
    "จะขาดทุน",
    "เป้าราคา",
    "เป้าหมายราคา",
    "ราคาเป้า",
    "ช้อน",
    "รอซื้อ",
    "รอขาย",
    "เข้าได้ไหม",
    "เข้าได้มั้ย",
    "ซื้อได้ไหม",
    "ซื้อได้มั้ย",
    "ขายได้ไหม",
    "ขายได้มั้ย",
    "แนะนำซื้อ",
    "แนะนำขาย",
    "แนะนำให้ซื้อ",
    "แนะนำให้ขาย",
    "ลงทุนดีไหม",
    "จะไปถึง",
    "จะไปทาง",
    "ไว้ดีไหม",
    "ไว้ดีมั้ย",
    "ทิศทางราคา",
    "น่าซื้อ",
    "น่าลงทุน",
    "น่าเข้า",
)

# ASCII English phrases (matched with word boundaries).
ADVICE_PATTERNS: tuple[str, ...] = (
    r"should i (?:buy|sell|hold|enter|exit|long|short|invest|get in|get out)",
    r"(?:time|good|right) to (?:buy|sell|enter|exit)",
    r"buy or sell",
    r"sell or (?:buy|hold)",
    r"buy or hold",
    r"hold or sell",
    r"(?:price )?target",
    r"will (?:it|[a-z0-9]+) (?:go up|go down|pump|dump|moon|crash|rise|fall|drop)",
    r"(?:to the )?moon",
    r"worth (?:buying|selling|holding|it|the (?:buy|investment))",
    r"(?:a )?(?:good|great|bad|safe) investment",
    r"financial advice",
    r"(?:a )?(?:good|great|bad|safe) (?:buy|sell|entry|time to (?:buy|sell))",
    r"safe to (?:buy|sell|hold|enter)",
    r"(?:buy|sell|hold) (?:now|today)",
    r"(?:can|could|may) (?:i|we) (?:buy|sell|hold|enter|exit)",
    r"should (?:we|you) (?:buy|sell|hold|enter|exit)",
    r"will [a-z0-9]+ (?:hit|reach|touch|break|go to)",
    r"(?:price|market|coin) predictions?",
    r"predict(?:ion)? (?:for|of|on)",
    r"forecast (?:for|of|on)",
    r"(?:is|are|go|goes|turn|turns|look|looks)(?: \w+)? (?:bullish|bearish)",
    r"(?:bullish|bearish) or (?:bullish|bearish)",
    r"(?:bullish|bearish)\?",
    r"how high",
    r"how low",
)

ALERT_KEYWORDS: tuple[str, ...] = (
    "เตือนนี้",
    "การเตือนนี้",
    "อันนี้",
    "ข้อนี้",
    "รายการนี้",
    "this alert",
    "explain",
    "อธิบาย",
)

OVERVIEW_KEYWORDS: tuple[str, ...] = (
    "ภาพรวม",
    "สรุป",
    "ผิดปกติบ้าง",
    "อะไรผิดปกติ",
    "มีอะไรบ้าง",
    "ตอนนี้มีอะไร",
    "วันนี้มีอะไร",
    "overview",
    "summary",
    "what's happening",
    "whats happening",
    "what is happening",
)

LEARN_KEYWORDS: tuple[str, ...] = (
    "คืออะไร",
    "คือ",
    "หมายถึง",
    "หมายความว่า",
    "ทำไม",
    "เตือนผิด",
    "คะแนน",
    "pump and dump",
    "pump & dump",
    "wash trading",
    "wash trade",
    "spoofing",
    "isolation forest",
    "anomaly",
    "false alarm",
    "what is",
    "what does",
    "meaning",
    "how does",
    "how do",
    "why ",
)


# Bare Thai buy/sell/hold/move verb + question particle ("ซื้อไหม", "ราคาขึ้นไหม").
ADVICE_VERB_QUESTION = re.compile(
    r"(?<!ผู้)(?:ซื้อ|ขาย|ถือ|เข้า|ออก|ขึ้น|ลง|ร่วง|พุ่ง|ไปต่อ|ปั๊ม|ดิ่ง)\s*"
    r"(?:ไหม|มั้ย|มั๊ย|หรือยัง|หรือเปล่า|ดี|ได้ยัง|ได้ไหม|ได้มั้ย)"
)


# "<coin> ดีไหม" / "ดีมั้ย": asking whether a coin is good, only when short or naming a coin.
GOOD_QUESTION = re.compile(r"ดี\s*(?:ไหม|มั้ย|มั๊ย)")


def _has(text: str, keywords: Sequence[str]) -> bool:
    return any(k in text for k in keywords)


def _has_pattern(text: str, patterns: Sequence[str]) -> bool:
    return any(re.search(rf"(?<![a-z0-9]){p}(?![a-z0-9])", text) for p in patterns)


def _contains_token(text: str, token: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text) is not None


def _base(symbol: str) -> str:
    return symbol[: -len(QUOTE)] if symbol.endswith(QUOTE) and len(symbol) > len(QUOTE) else symbol


def find_symbol(message: str, symbols: Sequence[str]) -> str | None:
    """Return the symbol named in the message (ASCII base or full symbol, any case)."""
    text = message.lower()
    # Full symbols first so "pepeusdt" resolves exactly; then bases, longest first
    # so a short base never shadows a longer one.
    for sym in symbols:
        if _contains_token(text, sym.lower()):
            return sym
    for sym in sorted(symbols, key=lambda s: len(_base(s)), reverse=True):
        base = _base(sym).lower()
        if base and _contains_token(text, base):
            return sym
    return None


def classify(
    message: str,
    symbols: Sequence[str],
    page_symbol: str | None = None,
    page_alert: bool = False,
) -> tuple[Intent, str | None]:
    """Classify a chat message; return (intent, resolved symbol or None)."""
    text = message.lower()
    symbol = find_symbol(message, symbols)

    if (
        _has(text, ADVICE_KEYWORDS)
        or ADVICE_VERB_QUESTION.search(text)
        or _has_pattern(text, ADVICE_PATTERNS)
        or (GOOD_QUESTION.search(text) and (symbol is not None or len(text) <= 30))
    ):
        return "advice", symbol or page_symbol
    if page_alert and _has(text, ALERT_KEYWORDS):
        return "alert", symbol or page_symbol
    if _has(text, OVERVIEW_KEYWORDS):
        return "overview", None
    if _has(text, LEARN_KEYWORDS):
        return "learn", None
    if symbol:
        return "coin", symbol
    if page_symbol:
        # Coin on screen: "เหรียญนี้" or any message with no other intent.
        return "coin", page_symbol
    return "other", None

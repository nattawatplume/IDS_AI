"""IDS assistant service: intent -> context -> (template | LLM) -> guard -> disclaimer.

Never raises on a bad provider or bad context: it falls back to the template. Logs only a short
reason, never the message, the user or any key.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from idsai.product.chat.context import ChatContext, build_context, context_json
from idsai.product.chat.guard import check_reply, strip_disclaimer, with_disclaimer
from idsai.product.chat.intent import Intent, classify
from idsai.product.chat.provider import ChatProvider, ProviderError
from idsai.product.chat.templates import template_reply

if TYPE_CHECKING:
    from idsai.product.api import AppState

log = logging.getLogger(__name__)

HISTORY_MAX = 6

SYSTEM_PROMPT_TH = (
    'คุณคือ "ผู้ช่วย IDS" ผู้ช่วยอธิบายข้อมูลของระบบตรวจจับความผิดปกติของตลาดคริปโต '
    "ตอบเป็นภาษาไทย สั้น ไม่เกิน 120 คำ ตอบจากข้อมูล CONTEXT เท่านั้น "
    "ห้ามแต่งตัวเลข ถ้า CONTEXT ตอบได้ ให้ตอบอย่างเดียว ไม่ต้องบอกว่าไม่มีข้อมูล "
    "แต่ถ้า CONTEXT ไม่มีอะไรตอบคำถามเลย ให้ตอบเป็นประโยคสุภาพเต็มประโยคว่าระบบนี้ไม่มีข้อมูลเรื่องนั้น "
    "แล้วแนะนำสิ่งที่ตอบได้ เช่น การเตือน ประวัติการเตือนของเหรียญ และคำศัพท์ของระบบ "
    "อย่าตอบแค่ว่าไม่มีข้อมูล\n"
    "ข้อห้าม: ห้ามแนะนำซื้อ ขาย ถือ เข้า หรือออก และห้ามให้ราคาเป้าหมาย "
    'ห้ามเรียกค่า p หรือ F ว่า "ความน่าจะเป็น" ห้ามพูดถึง accuracy หรือ "ความแม่นยำ" '
    'ห้ามกล่าวหาบุคคลหรือกลุ่ม เช่น "คนปั่น" "กลุ่มปั่น" "เจ้ามือ" "วาฬปั่น" '
    'ให้ใช้คำว่า "ความผิดปกติทางสถิติ" แทน '
    "ห้ามคาดการณ์ทิศทางราคา หรือบอกว่าราคาจะขึ้นหรือลง"
)

ERROR_LINE_TH = "ขออภัย ตอนนี้ตอบไม่ได้ ลองใหม่อีกครั้ง"


class ChatLimiter:
    """In-memory sliding windows per user: `llm_per_hour` provider calls and `msgs_per_minute`
    messages. Each `allow_*` records a hit only when it lets it through; idle users are dropped."""

    def __init__(self, llm_per_hour: int = 20, msgs_per_minute: int = 60) -> None:
        self.llm_per_hour = llm_per_hour
        self.msgs_per_minute = msgs_per_minute
        self._llm: dict[str, deque[float]] = {}
        self._msg: dict[str, deque[float]] = {}

    @staticmethod
    def _allow(
        book: dict[str, deque[float]], user: str, now: float, limit: int, window: float
    ) -> bool:
        cutoff = now - window
        for k, q in list(book.items()):  # drop idle users: the dict stays bounded
            while q and q[0] <= cutoff:
                q.popleft()
            if not q:
                del book[k]
        q = book.get(user)
        if q is not None and len(q) >= limit:
            return False
        book.setdefault(user, deque()).append(now)
        return True

    def allow_message(self, user: str, now: float) -> bool:
        return self._allow(self._msg, user, now, self.msgs_per_minute, 60.0)

    def allow_llm(self, user: str, now: float) -> bool:
        return self._allow(self._llm, user, now, self.llm_per_hour, 3600.0)


@dataclass(frozen=True)
class ChatReply:
    reply: str
    mode: Literal["llm", "fallback"]
    intent: Intent
    sources: list[dict[str, str]]


def _provider_messages(history: list[dict]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for h in history:
        if not isinstance(h, dict):
            continue
        role, text = h.get("role"), h.get("text")
        if role in ("user", "assistant") and isinstance(text, str):
            if role == "assistant":
                text = strip_disclaimer(text)  # the model must not copy it back
            out.append({"role": role, "content": text})
    return out[-HISTORY_MAX:]


class ChatService:
    def __init__(self, provider: ChatProvider | None, limiter: ChatLimiter) -> None:
        self.provider = provider
        self.limiter = limiter

    @property
    def llm_enabled(self) -> bool:
        return self.provider is not None

    async def answer(
        self,
        state: AppState,
        user: str,
        message: str,
        history: list[dict],
        alert_id: str | None,
        symbol: str | None,
        now: float | None = None,
    ) -> ChatReply:
        t = time.time() if now is None else now
        intent, sym = classify(
            message, list(state.symbols or []), page_symbol=symbol, page_alert=alert_id is not None
        )
        ctx_ok = True
        try:
            ctx = await build_context(state, intent, sym, alert_id)
        except Exception as e:
            log.warning("chat context failed: %s", type(e).__name__)
            ctx_ok = False  # no data to ground an LLM answer: template only
            ctx = ChatContext(intent, None, {}, [], [])

        note: str | None = None
        text: str | None = None
        if ctx_ok and intent != "advice" and self.provider is not None:
            if not self.limiter.allow_llm(user, t):
                note = "quota"
            else:
                text = await self._ask_llm(message, history, ctx)
                if text is None:
                    note = "error"
        if text is None:
            try:
                text = template_reply(ctx, note=note)
            except Exception as e:  # last resort: never a 500
                log.warning("chat template failed: %s", type(e).__name__)
                text = ERROR_LINE_TH
            mode: Literal["llm", "fallback"] = "fallback"
        else:
            mode = "llm"
        return ChatReply(with_disclaimer(text), mode, intent, list(ctx.sources))

    async def _ask_llm(self, message: str, history: list[dict], ctx: ChatContext) -> str | None:
        assert self.provider is not None
        messages: list[dict[str, Any]] = [
            *_provider_messages(history),
            {"role": "user", "content": f"{message}\n\nCONTEXT:\n{context_json(ctx)}"},
        ]
        try:
            raw = await self.provider.complete(SYSTEM_PROMPT_TH, messages)
        except ProviderError as e:
            # a fixed short reason ("timeout", "http 503", "bad json"): never a body or a key
            log.warning("chat provider failed: ProviderError %s", str(e))
            return None
        except Exception as e:
            log.warning("chat provider failed: %s", type(e).__name__)
            return None
        reason = check_reply(raw, ctx.allowed)
        if reason is not None:
            log.warning("chat reply rejected: %s", reason)
            return None
        return raw

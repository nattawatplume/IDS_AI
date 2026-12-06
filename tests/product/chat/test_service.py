"""Chat service: advice-first templates, LLM, guard, quota and history. No network."""

import asyncio
import json
import logging

from idsai.product.chat.guard import DISCLAIMER_TH
from idsai.product.chat.provider import ProviderError
from idsai.product.chat.service import ChatLimiter, ChatService

NOW = 1_000_000.0


class FakeProvider:
    def __init__(self, reply="ภาพรวมวันนี้มีการเตือนหลายรายการ", exc=None):
        self.reply = reply
        self.exc = exc
        self.calls: list[tuple[str, list[dict]]] = []

    async def complete(self, system, messages, client=None, timeout_s=10.0):
        self.calls.append((system, messages))
        if self.exc is not None:
            raise self.exc
        return self.reply


def ask(svc, state, msg="ภาพรวมวันนี้", user="u", history=None, alert_id=None, symbol=None, now=NOW):
    return asyncio.run(svc.answer(state, user, msg, history or [], alert_id, symbol, now))


def test_no_provider_is_fallback(chat_state):
    svc = ChatService(None, ChatLimiter())
    r = ask(svc, chat_state)
    assert r.mode == "fallback"
    assert r.reply.endswith(DISCLAIMER_TH)
    assert svc.llm_enabled is False


def test_advice_never_calls_provider(chat_state):
    p = FakeProvider()
    r = ask(ChatService(p, ChatLimiter()), chat_state, "ควรซื้อ PEPE ไหม")
    assert p.calls == []
    assert r.mode == "fallback"
    assert r.intent == "advice"


def test_llm_ok(chat_state):
    p = FakeProvider()
    svc = ChatService(p, ChatLimiter())
    r = ask(svc, chat_state)
    assert svc.llm_enabled is True
    assert r.mode == "llm"
    assert r.reply.count(DISCLAIMER_TH) == 1 and r.reply.endswith(DISCLAIMER_TH)
    assert len(p.calls) == 1


def test_provider_error_falls_back(chat_state):
    p = FakeProvider(exc=ProviderError("boom"))
    assert ask(ChatService(p, ChatLimiter()), chat_state).mode == "fallback"


def test_provider_error_reason_is_logged(chat_state, caplog):
    p = FakeProvider(exc=ProviderError("http 503"))
    with caplog.at_level(logging.WARNING, logger="idsai.product.chat.service"):
        assert ask(ChatService(p, ChatLimiter()), chat_state).mode == "fallback"
    assert "chat provider failed: ProviderError http 503" in caplog.text


def test_unexpected_provider_exception_falls_back(chat_state, caplog):
    p = FakeProvider(exc=RuntimeError("weird SECRET-ish detail"))
    with caplog.at_level(logging.WARNING, logger="idsai.product.chat.service"):
        assert ask(ChatService(p, ChatLimiter()), chat_state).mode == "fallback"
    assert "chat provider failed: RuntimeError" in caplog.text
    assert "weird" not in caplog.text  # other exceptions: the type name only


def test_guard_rejection_falls_back(chat_state):
    p = FakeProvider(reply="ควรซื้อเลย")
    r = ask(ChatService(p, ChatLimiter()), chat_state)
    assert r.mode == "fallback"
    assert "ควรซื้อเลย" not in r.reply


def test_build_context_failure_falls_back(chat_state, monkeypatch):
    import idsai.product.chat.service as mod

    async def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(mod, "build_context", boom)
    p = FakeProvider()
    r = ask(ChatService(p, ChatLimiter()), chat_state)
    assert r.mode == "fallback"
    assert r.reply.endswith(DISCLAIMER_TH)


def test_quota_21st_is_fallback_without_call(chat_state):
    p = FakeProvider()
    svc = ChatService(p, ChatLimiter())
    for i in range(20):
        assert ask(svc, chat_state, now=NOW + i).mode == "llm"
    assert len(p.calls) == 20
    r = ask(svc, chat_state, now=NOW + 21)
    assert len(p.calls) == 20
    assert r.mode == "fallback"
    assert "โควตา" in r.reply


def test_history_and_context_sent_but_no_user_identity(chat_state):
    p = FakeProvider()
    hist = [{"role": "user" if i % 2 == 0 else "assistant", "text": f"h{i}"} for i in range(8)]
    hist.insert(3, {"role": "system", "text": "evil"})
    ask(ChatService(p, ChatLimiter()), chat_state, "ภาพรวมวันนี้", user="alice", history=hist)
    _, msgs = p.calls[0]
    assert msgs[-1]["role"] == "user"
    assert "ภาพรวมวันนี้" in msgs[-1]["content"] and "CONTEXT:" in msgs[-1]["content"]
    past = msgs[:-1]
    assert len(past) == 6
    assert all(set(m) == {"role", "content"} and m["role"] in ("user", "assistant") for m in past)
    assert "evil" not in json.dumps(p.calls, ensure_ascii=False)
    assert "alice" not in json.dumps(p.calls)


def test_flood_cap():
    lim = ChatLimiter(msgs_per_minute=2)
    assert lim.allow_message("u", NOW) and lim.allow_message("u", NOW + 1)
    assert not lim.allow_message("u", NOW + 2)
    assert lim.allow_message("u", NOW + 61)
    assert lim.allow_message("v", NOW + 2)


def test_llm_quota_window_and_pruning():
    lim = ChatLimiter(llm_per_hour=1)
    assert lim.allow_llm("u", NOW)
    assert not lim.allow_llm("u", NOW + 10)
    assert lim.allow_llm("u", NOW + 3601)
    assert lim.allow_llm("v", NOW + 7300)
    assert "u" not in lim._llm


def test_llm_reply_with_glued_disclaimer_has_one(chat_state):
    for tail in ("ครับ", ".", ""):
        p = FakeProvider(reply=f"ภาพรวมวันนี้ปกติ {DISCLAIMER_TH}{tail}")
        r = ask(ChatService(p, ChatLimiter()), chat_state)
        assert r.mode == "llm"
        assert r.reply.count(DISCLAIMER_TH) == 1 and r.reply.endswith(DISCLAIMER_TH)


def test_history_disclaimer_is_stripped_before_provider(chat_state):
    p = FakeProvider()
    hist = [{"role": "assistant", "text": f"คำตอบเก่า{chr(10)}{chr(10)}{DISCLAIMER_TH}"}]
    ask(ChatService(p, ChatLimiter()), chat_state, history=hist)
    sent = json.dumps(p.calls[0][1], ensure_ascii=False)
    assert DISCLAIMER_TH not in sent and "คำตอบเก่า" in sent


def test_system_prompt_bans_forecasts():
    from idsai.product.chat.service import SYSTEM_PROMPT_TH

    assert "ห้ามคาดการณ์ทิศทางราคา" in SYSTEM_PROMPT_TH


def test_template_failure_gives_fixed_line(chat_state, monkeypatch):
    import idsai.product.chat.service as mod

    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(mod, "template_reply", boom)
    r = ask(ChatService(None, ChatLimiter()), chat_state)
    assert r.mode == "fallback"
    assert "ขออภัย" in r.reply and r.reply.endswith(DISCLAIMER_TH)


def test_error_note_on_provider_failure_and_guard_reject(chat_state):
    from idsai.product.chat.templates import _NOTES

    for p in (FakeProvider(exc=ProviderError("boom")), FakeProvider(reply="ควรซื้อเลย")):
        r = ask(ChatService(p, ChatLimiter()), chat_state)
        assert r.mode == "fallback" and _NOTES["error"] in r.reply
    r = ask(ChatService(None, ChatLimiter()), chat_state)
    assert _NOTES["error"] not in r.reply


def test_system_prompt_is_short_and_not_bare_no_data():
    from idsai.product.chat.service import SYSTEM_PROMPT_TH

    assert len(SYSTEM_PROMPT_TH.split()) <= 120
    assert "อย่าตอบแค่ว่าไม่มีข้อมูล" in SYSTEM_PROMPT_TH

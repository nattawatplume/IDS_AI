import asyncio

import pytest

from idsai.product.chat.context import ChatContext, build_context
from idsai.product.chat.guard import check_reply
from idsai.product.chat.templates import template_reply
from tests.product.chat.conftest import SYM

INTENTS = ["advice", "overview", "alert", "coin", "learn", "other"]


def bc(state, intent, symbol=None, alert_id=None):
    return asyncio.run(build_context(state, intent, symbol, alert_id))


def test_advice_template_refuses_and_points_to_check():
    ctx = ChatContext("advice", "PEPEUSDT", {}, [], [])
    text = template_reply(ctx)
    assert "แนะนำซื้อขายไม่ได้" in text
    assert "เช็กก่อนซื้อ" in text
    assert "PEPE" in text
    assert check_reply(text, ctx.allowed) is None


@pytest.mark.parametrize("intent", INTENTS)
def test_every_intent_has_a_template(chat_state, intent):
    for symbol, alert_id in [(None, None), (SYM, None), (None, "a1"), (None, "missing")]:
        ctx = bc(chat_state, intent, symbol, alert_id)
        text = template_reply(ctx)
        assert text.strip()
        assert check_reply(text, ctx.allowed) is None, text


def test_empty_data_templates_do_not_crash():
    for intent in INTENTS:
        ctx = ChatContext(intent, None, {}, [], [])
        text = template_reply(ctx)
        assert text.strip()
        assert check_reply(text, ctx.allowed) is None


def test_template_uses_context_facts(chat_state):
    assert SYM in template_reply(bc(chat_state, "coin", SYM))
    assert "TESTBTC" in template_reply(bc(chat_state, "overview"))


def test_over_quota_note(chat_state):
    ctx = bc(chat_state, "overview")
    text = template_reply(ctx, note="quota")
    assert "โควตา" in text
    assert check_reply(text, ctx.allowed) is None
    assert "โควตา" not in template_reply(ctx)


def test_glossary_for_learn_and_other_passes_guard(chat_state):
    from idsai.product.chat.context import GLOSSARY

    for intent in ("learn", "other"):
        ctx = bc(chat_state, intent)
        terms = {g["term"] for g in ctx.data["glossary"]}
        assert {"เส้นเตือน (τ)", "ค่า p", "isolation forest", "live กับ replay"} <= terms
    assert "glossary" not in bc(chat_state, "coin", SYM).data
    for g in GLOSSARY:
        assert check_reply(g["desc_th"], []) is None, g


def test_learn_template_uses_glossary(chat_state):
    ctx = bc(chat_state, "learn")
    text = template_reply(ctx)
    assert "คะแนนความผิดปกติ" in text and "เส้นเตือน" in text
    assert "ไม่ใช่ตัวเลขบอกโอกาส" in text
    assert check_reply(text, ctx.allowed) is None

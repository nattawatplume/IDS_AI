import asyncio
import json
import math

import pytest

from idsai.product.chat.context import ChatContext, _clean, build_context, context_json
from idsai.product.explainer.template import allowed_numbers
from tests.product.chat.conftest import D_US, SYM, make_alert


def bc(*a):
    return asyncio.run(build_context(*a))


def _finite_numbers(x):
    if isinstance(x, bool):
        return
    if isinstance(x, (int, float)):
        if math.isfinite(x):
            yield float(x)
    elif isinstance(x, dict):
        for v in x.values():
            yield from _finite_numbers(v)
    elif isinstance(x, list):
        for v in x:
            yield from _finite_numbers(v)


def test_overview_lists_recent_alerts(chat_state):
    ctx = bc(chat_state, "overview", None, None)
    assert isinstance(ctx, ChatContext)
    alerts = ctx.data["alerts"]
    assert 0 < len(alerts) <= 5
    assert all(isinstance(a["time_th"], str) and "น." in a["time_th"] for a in alerts)
    assert ctx.sources and all(s["kind"] == "alert" for s in ctx.sources)
    assert all(s["label_th"] and s["id"] for s in ctx.sources)


def test_alert_context_has_explanation_and_allowed_numbers(chat_state):
    alert = chat_state.store.get_alert("a1")
    ctx = bc(chat_state, "alert", None, "a1")
    assert ctx.data["alert"]["explanation"]
    assert set(allowed_numbers(alert)) <= set(ctx.allowed)
    assert ctx.symbol == SYM
    assert {"kind": "alert", "id": "a1"}.items() <= ctx.sources[0].items()


def test_unknown_alert_id_is_ignored(chat_state):
    ctx = bc(chat_state, "alert", None, "nope")
    assert "alert" not in ctx.data


def test_coin_context_includes_history_and_check(chat_state):
    ctx = bc(chat_state, "coin", SYM, None)
    assert "history" in ctx.data and "check" in ctx.data
    assert ctx.data["history"]["d30"] >= 1
    assert set(_finite_numbers(ctx.data)) <= set(ctx.allowed)
    assert 3.5 in ctx.allowed
    assert {s["kind"] for s in ctx.sources} >= {"coin", "check"}


def test_advice_with_symbol_points_to_check(chat_state):
    ctx = bc(chat_state, "advice", SYM, None)
    assert "check" in ctx.data


def test_other_is_light_overview(chat_state):
    ctx = bc(chat_state, "other", None, None)
    assert "alerts" in ctx.data


def test_learn_has_taxonomy(chat_state):
    ctx = bc(chat_state, "learn", None, None)
    assert any(t["id"] == "MM-T001" and t["name_th"] for t in ctx.data["taxonomy"])


def test_other_adds_track_record(chat_state):
    ctx = bc(chat_state, "other", None, None)
    assert "track" in ctx.data
    assert any(s["kind"] == "track" for s in ctx.sources)


class FakeNews:
    async def headlines(self, symbol):
        return [{"title": "t1", "url": "u"}, {"title": "t2", "url": "u"}]


def test_news_only_when_service_present(chat_state):
    chat_state.news = None
    assert "news" not in bc(chat_state, "coin", SYM, None).data
    chat_state.news = FakeNews()
    ctx = bc(chat_state, "coin", SYM, None)
    assert len(ctx.data["news"]) == 2


@pytest.mark.parametrize("limit", [500, 1200])
def test_context_json_respects_limit(chat_state, limit):
    ctx = bc(chat_state, "overview", None, None)
    out = context_json(ctx, limit)
    assert len(out) <= limit
    json.loads(out)


class DigitNews:
    async def headlines(self, symbol):
        return [
            {
                "title": "BTC to 100000",
                "source": "x7",
                "published_us": 1741000000123456,
                "url": "u9",
            }
        ]


def test_news_digits_and_raw_stamps_stay_out(chat_state):
    chat_state.news = DigitNews()
    ctx = bc(chat_state, "coin", SYM, None)
    assert 100000.0 not in ctx.allowed and 1741000000123456.0 not in ctx.allowed
    item = ctx.data["news"][0]
    assert "published_us" not in item and "น." in item["published_th"]
    assert "1741000000123456" not in json.dumps(ctx.data)


def test_ids_and_nonfinite_are_not_quotable(chat_state):
    chat_state.store.upsert_alert(
        make_alert("x1", symbol="1000PEPEUSDT", ts=D_US + 9000 * 1_000_000)
    )
    chat_state.symbols.append("1000PEPEUSDT")
    ctx = bc(chat_state, "coin", "1000PEPEUSDT", None)
    assert 1000.0 not in ctx.allowed
    json.loads(context_json(ctx))


class BadStampNews:
    async def headlines(self, symbol):
        return [
            {"title": "a", "published_us": float("nan")},
            {"title": "b", "published_us": float("inf")},
            {"title": "c", "published_us": 10**30},
            {"title": "d", "published_us": 10**400},
        ]


def test_bad_news_stamps_are_dropped(chat_state):
    chat_state.news = BadStampNews()
    ctx = bc(chat_state, "coin", SYM, None)
    assert len(ctx.data["news"]) == 4
    assert all("published_th" not in i and "published_us" not in i for i in ctx.data["news"])
    json.loads(context_json(ctx))


def test_clean_turns_nonfinite_into_none():
    out = _clean({"a": float("nan"), "b": [float("inf"), 1.5], "c": {"d": float("-inf")}})
    assert out == {"a": None, "b": [None, 1.5], "c": {"d": None}}


def test_nonfinite_from_check_becomes_none_in_data(chat_state, monkeypatch):
    from idsai.product.chat import context as mod

    real = mod.check

    def bad_check(*a, **k):
        c = real(*a, **k)
        c["score"] = {"F_now": float("nan"), "tau": float("inf")}
        return c

    monkeypatch.setattr(mod, "check", bad_check)
    ctx = bc(chat_state, "coin", SYM, None)
    assert ctx.data["check"]["score"] == {"F_now": None, "tau": None}
    assert all(math.isfinite(x) for x in ctx.allowed)
    json.loads(context_json(ctx))


def test_learn_context_json_keeps_all_terms(chat_state):
    from idsai.detection.taxonomy import load_taxonomy
    from idsai.product.chat.context import GLOSSARY, context_json

    ctx = bc(chat_state, "learn", None, None)
    assert "alerts" not in ctx.data
    out = context_json(ctx)
    for tid in load_taxonomy():
        assert tid in out
    for g in GLOSSARY:
        assert g["term"] in out

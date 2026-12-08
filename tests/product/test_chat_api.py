"""POST /api/chat and GET /api/chat/config: auth, origin, limits, flood cap, no key leaks."""
# ruff: noqa: F401, F811  (imported pytest fixtures)

import json
import logging

from idsai.product.chat.provider import ChatProvider
from idsai.product.chat.service import ChatLimiter, ChatService
from tests.product.test_api import SYM, client, env
from tests.product.test_api_auth import aenv, auth_client, send

EVIL = {"origin": "http://evil.example"}


def chat(c, message="สวัสดี", **extra):
    return send(c, "POST", "/api/chat", {"message": message, **extra})


def test_chat_requires_sign_in(auth_client):
    c = auth_client()
    assert chat(c).status_code == 401
    assert c.get("/api/chat/config").status_code == 401


def test_chat_requires_same_origin(auth_client):
    c = auth_client("viewer")
    r = send(c, "POST", "/api/chat", {"message": "hi"}, headers=EVIL)
    assert r.status_code == 403


def test_chat_validation(client):
    assert chat(client, "").status_code == 422
    assert chat(client, "ก" * 501).status_code == 422
    assert chat(client, "   ").status_code == 422
    hist = [{"role": "user", "text": "x"}] * 7
    assert chat(client, history=hist).status_code == 422
    assert chat(client, history=[{"role": "system", "text": "x"}]).status_code == 422
    assert chat(client, history=[{"role": "user", "text": "x" * 1001}]).status_code == 422
    assert chat(client, context={"symbol": "x" * 33}).status_code == 422
    assert chat(client, context={"alert_id": "x" * 65}).status_code == 422
    ok = [{"role": "user", "text": "x"}] * 6
    assert chat(client, history=ok).status_code == 200


def test_chat_fallback_without_key(env, client):
    env.state.chat = ChatService(None, ChatLimiter())
    r = chat(client)
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "fallback"
    assert set(body) == {"reply", "mode", "intent", "sources"}
    assert "ข้อมูลนี้ไม่ใช่คำแนะนำการลงทุน" in body["reply"]


def test_chat_works_when_state_chat_is_none(env, client):
    assert env.state.chat is None
    assert client.get("/api/chat/config").json() == {"llm": False, "provider": None}
    r = chat(client)
    assert r.status_code == 200 and r.json()["mode"] == "fallback"


def test_unknown_symbol_and_alert_are_ignored(env, client):
    env.state.chat = ChatService(None, ChatLimiter())
    r = chat(client, context={"symbol": "XXXUSDT", "alert_id": "nope"})
    assert r.status_code == 200
    r = chat(client, context={"symbol": SYM})
    assert r.status_code == 200


def test_flood_cap_429(env, client):
    env.state.chat = ChatService(None, ChatLimiter(msgs_per_minute=1))
    assert chat(client).status_code == 200
    r = chat(client)
    assert r.status_code == 429
    assert any("฀" <= ch <= "๿" for ch in r.json()["detail"])


def test_config_reports_mode_without_key_material(env, client, caplog):
    prov = ChatProvider(name="gemini", base_url="http://x", model="m", key="SECRET")
    env.state.chat = ChatService(prov, ChatLimiter())
    with caplog.at_level(logging.DEBUG):
        r = client.get("/api/chat/config")
        r2 = chat(client)
    assert r.json() == {"llm": True, "provider": "gemini"}
    assert "SECRET" not in r.text and "SECRET" not in r2.text
    assert "SECRET" not in caplog.text


def test_audit_has_no_message_text(env, client):
    env.state.chat = ChatService(None, ChatLimiter())
    msg = "ข้อความลับของผู้ใช้ 12345"
    assert chat(client, msg).status_code == 200
    rows = [r for r in env.store.list_audit(50) if r["action"] == "chat"]
    assert len(rows) == 1
    raw = json.dumps(rows[0], ensure_ascii=False, default=str)
    assert "ข้อความลับ" not in raw
    detail = rows[0]["detail"]
    detail = json.loads(detail) if isinstance(detail, str) else detail
    assert set(detail) == {"intent", "mode"}

"""Provider client tests: no network, httpx.MockTransport only."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from idsai.product.chat.provider import (
    DEFAULT_MODELS,
    ChatProvider,
    ProviderError,
)


def _provider(key: str = "k") -> ChatProvider:
    return ChatProvider(name="gemini", base_url="https://example.test/v1", model="m", key=key)


def _run(handler, provider: ChatProvider | None = None) -> str:
    async def go() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await (provider or _provider()).complete(
                "sys", [{"role": "user", "content": "hi"}], client=c
            )

    return asyncio.run(go())


def test_from_env_none_without_key():
    assert ChatProvider.from_env({}) is None
    env = {"IDSAI_CHAT_PROVIDER": "groq", "GEMINI_API_KEY": "x"}
    assert ChatProvider.from_env(env) is None
    assert ChatProvider.from_env({"GEMINI_API_KEY": "   "}) is None


def test_from_env_picks_provider():
    p = ChatProvider.from_env({"GROQ_API_KEY": "k", "IDSAI_CHAT_PROVIDER": "groq"})
    assert p is not None and p.name == "groq"
    assert p.base_url == "https://api.groq.com/openai/v1"
    assert p.model == DEFAULT_MODELS["groq"] == "llama-3.3-70b-versatile"
    p = ChatProvider.from_env(
        {"GROQ_API_KEY": "k", "IDSAI_CHAT_PROVIDER": " GROQ ", "IDSAI_CHAT_MODEL": "x"}
    )
    assert p is not None and p.name == "groq" and p.model == "x"


def test_from_env_default_and_unknown_are_gemini():
    for env in (
        {"GEMINI_API_KEY": "k"},
        {"GEMINI_API_KEY": "k", "IDSAI_CHAT_PROVIDER": "bogus"},
    ):
        p = ChatProvider.from_env(env)
        assert p is not None and p.name == "gemini"
        assert p.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
        assert p.model == "gemini-flash-lite-latest"


def test_complete_ok():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["auth"] = req.headers["Authorization"]
        seen["path"] = req.url.path
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": " สวัสดี "}}]})

    assert _run(handler) == "สวัสดี"
    assert seen["auth"] == "Bearer k"
    assert seen["path"].endswith("/chat/completions")
    body = seen["body"]
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][1]["role"] == "user"
    assert body["model"] == "m"
    assert body["temperature"] == 0.3
    assert body["max_tokens"] == 400


def _resp(status: int, **kw):
    return lambda req: httpx.Response(status, **kw)


def _raise_timeout(req):
    raise httpx.ReadTimeout("slow", request=req)


def _raise_connect(req):
    raise httpx.ConnectError("down", request=req)


@pytest.mark.parametrize(
    "handler",
    [
        _resp(429, text="rate limited k"),
        _resp(500, text="boom"),
        _resp(200, json={}),
        _resp(200, json={"choices": []}),
        _resp(200, json={"choices": [{"message": {"content": "   "}}]}),
        _resp(200, json={"choices": [{"message": {"content": None}}]}),
        _resp(200, json={"choices": ["x"]}),
        _resp(200, json=[1, 2]),
        _resp(200, text="<html>not json</html>"),
        _raise_timeout,
        _raise_connect,
    ],
)
def test_complete_errors_raise(handler):
    p = _provider(key="SECRETKEY")
    with pytest.raises(ProviderError) as ei:
        _run(handler, p)
    assert "SECRETKEY" not in str(ei.value)


def test_error_hides_key_even_if_body_echoes_it():
    p = _provider(key="SECRETKEY")
    with pytest.raises(ProviderError) as ei:
        _run(_resp(401, text="bad key SECRETKEY"), p)
    assert "SECRETKEY" not in str(ei.value)
    assert "401" in str(ei.value)


def test_repr_hides_key():
    assert "SECRETKEY" not in repr(_provider(key="SECRETKEY"))

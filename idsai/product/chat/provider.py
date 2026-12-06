"""OpenAI-compatible chat-completions client over httpx (Gemini / Groq).

No SDK, no retry. Errors carry only a short reason; never the key or the body.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

import httpx

BASE_URLS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "groq": "https://api.groq.com/openai/v1",
}
DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-flash-lite-latest",
    "groq": "llama-3.3-70b-versatile",
}
_KEY_ENV: dict[str, str] = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
_DEFAULT_PROVIDER = "gemini"


class ProviderError(Exception):
    """Provider call failed. The message never contains the API key."""


@dataclass(frozen=True)
class ChatProvider:
    name: str
    base_url: str
    model: str
    key: str = field(repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> ChatProvider | None:
        name = (env.get("IDSAI_CHAT_PROVIDER") or "").strip().lower()
        if name not in BASE_URLS:
            name = _DEFAULT_PROVIDER
        key = (env.get(_KEY_ENV[name]) or "").strip()
        if not key:
            return None
        model = (env.get("IDSAI_CHAT_MODEL") or "").strip() or DEFAULT_MODELS[name]
        return cls(name=name, base_url=BASE_URLS[name], model=model, key=key)

    async def complete(
        self,
        system: str,
        messages: list[dict[str, str]],
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 10.0,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "temperature": 0.3,
            "max_tokens": 400,
        }
        headers = {"Authorization": f"Bearer {self.key}"}
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        try:
            if client is not None:
                resp = await client.post(url, json=payload, headers=headers, timeout=timeout_s)
            else:
                async with httpx.AsyncClient(timeout=timeout_s) as c:
                    resp = await c.post(url, json=payload, headers=headers)
        except httpx.TimeoutException:
            raise ProviderError("timeout") from None
        except httpx.HTTPError:
            raise ProviderError("http error") from None
        if not 200 <= resp.status_code < 300:
            raise ProviderError(f"http {resp.status_code}")
        try:
            data = resp.json()
        except ValueError:
            raise ProviderError("bad json") from None
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError("empty") from None
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("empty")
        return content.strip()

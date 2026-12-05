"""News tags (ROADMAP 3.2): recent CryptoPanic headlines for the coin of an alert, as context only.

`CRYPTOPANIC_TOKEN` turns it on; without it `NewsService.from_env` gives None and nothing here runs.
News never feeds the detection, the Chief or the alerts: it is fetched only when someone opens an
alert's page (`GET /api/symbols/{symbol}/news`), and the page shows it as context, never as the
reason for the alert.

The token goes in the query string of every request, so it must never reach a log line, an
exception text or an API answer: every failure is caught here and logged with the currency and the
HTTP status (or the exception type) only, and `RedactFilter` (from the Telegram module) scrubs it,
raw and URL-encoded, from the `httpx` / `httpcore` request logs. A whole fetch is capped at
`TIMEOUT_S`, so a server that trickles bytes cannot hold the fetch lock. Failures give an empty
list; nothing here raises into a caller.

Free-tier limits: answers are cached per currency for `CACHE_TTL_S` (failures for `FAIL_TTL_S`),
one fetch runs at a time, fetches are at least `MIN_GAP_S` apart and at most `MAX_PER_HOUR` an hour,
and an HTTP 429 pauses fetching for `BACKOFF_S`. A fetch the guard refuses gives the stale cache
entry if there is one, else an empty list.

The fields read from each post (`title`, `published_at`, `url` / `original_url`, `source.title` /
`source.domain` / `domain`) are read defensively: the developer v2 docs page could not be fetched
when this was written, so any of them may be missing and a post without a title is skipped.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from idsai.product.notify.telegram import install_redaction

log = logging.getLogger(__name__)

TOKEN_ENV = "CRYPTOPANIC_TOKEN"
API_URL = "https://cryptopanic.com/api/developer/v2/posts/"
TIMEOUT_S = 5.0
CACHE_TTL_S = 600  # a currency's headlines are fetched at most once in this many seconds
FAIL_TTL_S = 120  # a failed fetch is not retried for this long
MIN_GAP_S = 2.0  # between two fetches, whatever the currency
MAX_PER_HOUR = 30
BACKOFF_S = 900  # after an HTTP 429
MAX_ITEMS = 5
TITLE_MAX = 300
SOURCE_MAX = 80
USER_AGENT = "market-ids-news/1"

# longest first, so "FDUSD" is cut before "USD"
QUOTES = ("FDUSD", "USDT", "USDC", "BUSD", "TUSD", "USD", "EUR", "TRY", "BTC", "ETH", "BNB")
_BASE = re.compile(r"[A-Z0-9]{2,15}")


def currency_of(symbol: str) -> str | None:
    """The base asset of an exchange symbol: `PEPEUSDT` -> `PEPE`, `ETHBTC` -> `ETH`, else None."""
    s = (symbol or "").strip().upper()
    for q in QUOTES:
        if s.endswith(q) and len(s) > len(q):
            s = s[: -len(q)]
            break
    else:
        return None
    if s.startswith("1000") and len(s) > 4:  # 1000PEPE-style multiplier names
        s = s[4:]
    return s if _BASE.fullmatch(s) and not s.isdigit() else None


def _text(x: Any, limit: int) -> str | None:
    if not isinstance(x, str):
        return None
    x = " ".join(x.split())
    return x[:limit] if x else None


def _link(x: Any) -> str | None:
    if not isinstance(x, str) or len(x) > 2000:
        return None
    try:
        parts = urlsplit(x.strip())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    return x.strip()


def _time_us(x: Any) -> int | None:
    if not isinstance(x, str):
        return None
    try:
        t = datetime.fromisoformat(x.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=UTC)
    return int(t.timestamp() * 1_000_000)


def parse_posts(body: Any, limit: int = MAX_ITEMS) -> list[dict[str, Any]]:
    """The newest `limit` posts of a CryptoPanic answer as `{title, source, published_us, url}`."""
    results = body.get("results") if isinstance(body, dict) else None
    if not isinstance(results, list):
        return []
    out: list[dict[str, Any]] = []
    for p in results:
        if not isinstance(p, dict):
            continue
        title = _text(p.get("title"), TITLE_MAX)
        if title is None:
            continue
        src = p.get("source") if isinstance(p.get("source"), dict) else {}
        source = (
            _text(src.get("title"), SOURCE_MAX)
            or _text(src.get("domain"), SOURCE_MAX)
            or _text(p.get("domain"), SOURCE_MAX)
        )
        url = _link(p.get("original_url")) or _link(p.get("url"))
        out.append(
            {
                "title": title,
                "source": source,
                "published_us": _time_us(p.get("published_at")),
                "url": url,
            }
        )
    out.sort(key=lambda n: n["published_us"] or 0, reverse=True)
    return out[:limit]


class NewsService:
    """Fetches and caches headlines per currency. All methods run on the event loop."""

    def __init__(
        self,
        token: str,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not token:
            raise ValueError("a token is required")
        self._token = token
        self._transport = transport
        self._clock = clock
        self._cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._lock = asyncio.Lock()
        self._sent: deque[float] = deque()
        self._paused_until = 0.0
        # httpx logs every request URL at INFO, with the token as encoded in the query string
        self._filters = [install_redaction(t) for t in {token, quote(token, safe="")}]

    @classmethod
    def from_env(cls, environ: Any = None) -> NewsService | None:
        token = (environ if environ is not None else os.environ).get(TOKEN_ENV, "").strip()
        return cls(token) if token else None

    def _allowed(self, now: float) -> bool:
        while self._sent and now - self._sent[0] >= 3600:
            self._sent.popleft()
        if now < self._paused_until or len(self._sent) >= MAX_PER_HOUR:
            return False
        return not (self._sent and now - self._sent[-1] < MIN_GAP_S)

    async def headlines(self, symbol: str) -> list[dict[str, Any]]:
        """Up to `MAX_ITEMS` recent headlines for the coin of `symbol`; [] on any failure.

        A symbol with no known quote currency (`currency_of` gives None, so the API answers
        `currency: null`) gives [] without a request.
        """
        try:
            cur = currency_of(symbol)
            if cur is None:
                return []
            hit = self._cache.get(cur)
            if hit is not None and hit[0] > self._clock():
                return list(hit[1])
            async with self._lock:
                now = self._clock()
                hit = self._cache.get(cur)
                if hit is not None and hit[0] > now:
                    return list(hit[1])
                if not self._allowed(now):
                    return list(hit[1]) if hit is not None else []
                self._sent.append(now)
                items = await self._fetch(cur)
                ok = items is not None
                if not ok and hit is not None:
                    items = hit[1]  # keep showing what we had
                ttl = CACHE_TTL_S if ok else FAIL_TTL_S
                self._cache[cur] = (self._clock() + ttl, items or [])
                return list(items or [])
        except Exception:  # never into the API: the type only, the text may hold the URL
            log.warning("news: unexpected failure for %s", symbol[:32] if symbol else symbol)
            return []

    async def _fetch(self, cur: str) -> list[dict[str, Any]] | None:
        params = {"auth_token": self._token, "currencies": cur, "public": "true"}
        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=httpx.Timeout(TIMEOUT_S),
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                follow_redirects=False,
            ) as http:
                # httpx's timeout is per phase; this caps the whole fetch under the lock
                async with asyncio.timeout(TIMEOUT_S):
                    r = await http.get(API_URL, params=params)
        except (
            httpx.HTTPError,
            OSError,
            TimeoutError,
        ) as e:  # the text holds the URL with the token: drop it
            log.warning("news: fetch for %s failed (%s)", cur, type(e).__name__)
            return None
        if r.status_code == 429:
            self._paused_until = self._clock() + BACKOFF_S
        if r.status_code != 200:
            log.warning("news: fetch for %s failed (HTTP %s)", cur, r.status_code)
            return None
        try:
            body = r.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("results"), list):
            log.warning("news: fetch for %s gave no posts list", cur)
            return None
        return parse_posts(body)

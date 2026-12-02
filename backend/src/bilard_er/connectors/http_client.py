from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from bilard_er.config import SYNC_CONFIG


class RateLimiter:
    """Simple async token-bucket rate limiter for polite scraping / API access."""

    def __init__(self, rps: float):
        self.min_interval = 1.0 / max(rps, 0.1)
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                await asyncio.sleep(self._next_allowed - now)
                now = time.monotonic()
            self._next_allowed = now + self.min_interval


class PoliteAsyncClient:
    def __init__(self, max_concurrency: int = 6, rps: float = 5.0):
        self.sem = asyncio.Semaphore(max_concurrency)
        self.limiter = RateLimiter(rps)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(SYNC_CONFIG.request_timeout_s),
            headers={
                "User-Agent": SYNC_CONFIG.user_agent,
                "Accept-Language": "pl-PL,pl;q=0.9,en;q=0.8",
            },
            follow_redirects=True,
            limits=httpx.Limits(max_connections=max_concurrency * 2, max_keepalive_connections=max_concurrency),
        )

    async def __aenter__(self) -> PoliteAsyncClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self._client.aclose()

    async def get_text(self, url: str, params: dict[str, Any] | list[tuple[str, Any]] | None = None) -> str | None:
        for attempt in range(SYNC_CONFIG.max_retries):
            async with self.sem:
                await self.limiter.acquire()
                try:
                    resp = await self._client.get(url, params=params)
                    if resp.status_code == 200:
                        return resp.text
                    if resp.status_code in (404, 410):
                        return None
                    if resp.status_code in (429, 500, 502, 503, 504):
                        await asyncio.sleep(min(2.0 ** attempt, 12.0))
                        continue
                    return None
                except (httpx.TimeoutException, httpx.TransportError):
                    await asyncio.sleep(min(1.5 * (attempt + 1), 10.0))
        return None

    async def get_json(self, url: str, params: dict[str, Any] | list[tuple[str, Any]] | None = None) -> Any | None:
        for attempt in range(SYNC_CONFIG.max_retries):
            async with self.sem:
                await self.limiter.acquire()
                try:
                    resp = await self._client.get(url, params=params)
                    if resp.status_code == 200:
                        try:
                            return resp.json()
                        except Exception:
                            return None
                    if resp.status_code in (404, 410):
                        return None
                    if resp.status_code in (429, 500, 502, 503, 504):
                        await asyncio.sleep(min(2.0 ** attempt, 12.0))
                        continue
                    return None
                except (httpx.TimeoutException, httpx.TransportError):
                    await asyncio.sleep(min(1.5 * (attempt + 1), 10.0))
        return None

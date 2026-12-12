"""Protection for a public demo: a shared access password and LLM cost limits.

This is a demo gate, not user accounts. One password (DEMO_PASSWORD) is shared
with the people you send the link to; it is exchanged for a bearer token the
browser sends on every API call. The token is an HMAC of the password, so
changing DEMO_PASSWORD revokes every token at once, and no server-side session
store is needed. A header (not a cookie) keeps it working when a host embeds the
app in an iframe (e.g. Hugging Face Spaces), where third-party cookies are often blocked.

Rate limits protect the LLM bill: a token bucket per client IP, plus a global
daily cap. The counters live in Postgres (`rate_limit_buckets`), not in process
memory, so every instance sees the same counts, a restart does not reset them,
and the app stays stateless: instances can be added or replaced freely. Postgres
rather than Redis because every instance already shares it and the load is one
small upsert per chat turn.
"""

import asyncio
import hashlib
import hmac
import logging
import math
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.db.session import SessionLocal

logger = logging.getLogger(__name__)

TOKEN_CONTEXT = b"recall-demo-token-v1"


def make_token(password: str) -> str:
    """The bearer token for a password (deterministic, so it needs no storage)."""
    return hmac.new(password.encode(), TOKEN_CONTEXT, hashlib.sha256).hexdigest()


def password_matches(given: str, expected: str) -> bool:
    """Constant-time comparison, so response timing leaks nothing about the password."""
    return hmac.compare_digest(given.encode(), expected.encode())


def require_access(request: Request, settings: Annotated[Settings, Depends(get_settings)]) -> None:
    """Dependency: allow the request if no password is configured or the token is valid."""
    if not settings.demo_password:
        return
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    expected = make_token(settings.demo_password)
    if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "This demo is password-protected.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def client_ip(request: Request, trusted_hops: int = 0) -> str:
    """The caller's IP for rate limiting.

    Behind a reverse proxy the socket peer is the proxy, so the real client is
    in X-Forwarded-For. That header is client-controlled, though: each proxy
    *appends* the address it saw, so only the last `trusted_hops` entries were
    written by our own infrastructure. Reading the leftmost entry (a common
    mistake) would let anyone dodge the limit by sending a fake header.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if trusted_hops > 0 and forwarded:
        entries = [e.strip() for e in forwarded.split(",") if e.strip()]
        if entries:
            return entries[-min(trusted_hops, len(entries))]
    return request.client.host if request.client else "unknown"


# Token bucket, refilled continuously at `rate` tokens/s up to `capacity`, in one
# atomic statement. The row lock taken by ON CONFLICT DO UPDATE serialises
# concurrent requests for the same key across every instance, and the WHERE
# clause makes "refill, check, spend" all-or-nothing: no row comes back when the
# bucket holds less than one token, and nothing is written.
# The refill expression appears three times below; keep the copies identical.
_SPEND_TOKEN = text("""
    INSERT INTO rate_limit_buckets AS b (key, tokens, updated_at)
    VALUES (:key, CAST(:capacity AS float8) - 1, CAST(:now AS timestamptz))
    ON CONFLICT (key) DO UPDATE
        SET tokens = LEAST(CAST(:capacity AS float8), b.tokens + GREATEST(0,
                CAST(EXTRACT(EPOCH FROM (CAST(:now AS timestamptz) - b.updated_at)) AS float8))
                * CAST(:rate AS float8)) - 1,
            updated_at = CAST(:now AS timestamptz)
        WHERE LEAST(CAST(:capacity AS float8), b.tokens + GREATEST(0,
                CAST(EXTRACT(EPOCH FROM (CAST(:now AS timestamptz) - b.updated_at)) AS float8))
                * CAST(:rate AS float8)) >= 1
    RETURNING b.tokens
""")
_TOKENS_NOW = text("""
    SELECT LEAST(CAST(:capacity AS float8), b.tokens + GREATEST(0,
            CAST(EXTRACT(EPOCH FROM (CAST(:now AS timestamptz) - b.updated_at)) AS float8))
            * CAST(:rate AS float8))
    FROM rate_limit_buckets AS b WHERE b.key = :key
""")

# Daily cap: `tokens` counts turns used today; the increment happens only under the cap.
_COUNT_TODAY = text("""
    INSERT INTO rate_limit_buckets AS b (key, tokens, updated_at)
    VALUES (:key, 1, CAST(:now AS timestamptz))
    ON CONFLICT (key) DO UPDATE
        SET tokens = b.tokens + 1, updated_at = CAST(:now AS timestamptz)
        WHERE b.tokens < CAST(:limit AS float8)
    RETURNING b.tokens
""")

DAILY_LIMIT_MESSAGE = "The demo has reached today's message limit. Please try again tomorrow."


class ChatRateLimiter:
    """Per-IP token bucket plus a global per-UTC-day cap, shared through Postgres.

    `rate_limit_chat_per_ip` turns per `rate_limit_window_s`: a client can send
    that many at once (the bucket's capacity), then one more each
    window/capacity seconds as it refills.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession] = SessionLocal) -> None:
        self._session_factory = session_factory

    async def check(self, ip: str, settings: Settings, now: datetime | None = None) -> None:
        """Record one chat turn for `ip`, or raise 429 if a limit is reached.

        Fails open: if the database cannot answer within the timeout, the turn
        is allowed (and logged). The turn itself needs the database, so an
        outage cannot turn this into unlimited LLM spend.
        """
        if not settings.rate_limit_chat_per_ip and not settings.daily_chat_limit:
            return
        now = now or datetime.now(UTC)
        try:
            async with asyncio.timeout(settings.rate_limit_db_timeout_s):
                await self._check(ip, settings, now)
        except (SQLAlchemyError, OSError, TimeoutError) as exc:
            logger.warning(
                "Rate limiter unavailable (%s); allowing the request", type(exc).__name__
            )

    async def _check(self, ip: str, settings: Settings, now: datetime) -> None:
        # One transaction: if the IP is refused after the daily count went up,
        # the rollback undoes the count, so a refused request spends nothing.
        async with self._session_factory() as session, session.begin():
            if settings.daily_chat_limit:
                used = await session.scalar(
                    _COUNT_TODAY,
                    {
                        "key": f"day:{now.astimezone(UTC).date().isoformat()}",
                        "now": now,
                        "limit": settings.daily_chat_limit,
                    },
                )
                if used is None:
                    raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, DAILY_LIMIT_MESSAGE)

            if settings.rate_limit_chat_per_ip:
                capacity = settings.rate_limit_chat_per_ip
                rate = capacity / settings.rate_limit_window_s  # tokens per second
                params = {"key": f"ip:{ip}", "now": now, "capacity": capacity, "rate": rate}
                if await session.scalar(_SPEND_TOKEN, params) is None:
                    tokens = await session.scalar(_TOKENS_NOW, params) or 0.0
                    retry = max(1, math.ceil((1 - tokens) / rate))
                    raise HTTPException(
                        status.HTTP_429_TOO_MANY_REQUESTS,
                        f"Too many messages. Please wait {retry}s and try again.",
                        headers={"Retry-After": str(retry)},
                    )


chat_limiter = ChatRateLimiter()


async def limit_chat(
    request: Request, settings: Annotated[Settings, Depends(get_settings)]
) -> None:
    """Dependency for POST /chat: apply the chat rate limits."""
    await chat_limiter.check(client_ip(request, settings.trusted_proxy_hops), settings)

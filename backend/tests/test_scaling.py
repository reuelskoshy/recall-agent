"""Scaling hygiene: shared rate limits, jitter, static caching, the ranking index."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text, update

from app.core.backoff import with_jitter
from app.core.config import Settings, get_settings
from app.core.reaper import reap_orphans
from app.core.security import ChatRateLimiter
from app.core.static import IMMUTABLE, REVALIDATE
from app.db.models import RateLimitBucket
from app.db.session import SessionLocal, engine
from app.main import create_app

T0 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def limits(per_ip: int = 0, window_s: int = 60, daily: int = 0) -> Settings:
    return Settings(
        rate_limit_chat_per_ip=per_ip, rate_limit_window_s=window_s, daily_chat_limit=daily
    )


async def allowed(limiter: ChatRateLimiter, ip: str, settings: Settings, now: datetime) -> bool:
    try:
        await limiter.check(ip, settings, now=now)
    except HTTPException as exc:
        assert exc.status_code == 429
        return False
    return True


# ---- Jitter --------------------------------------------------------------------


@pytest.mark.parametrize(("rand", "expected"), [(0.0, 2.0), (0.5, 3.0), (0.999999, 4.0)])
def test_jitter_stays_between_half_and_the_full_step(rand: float, expected: float) -> None:
    assert with_jitter(4.0, lambda: rand) == pytest.approx(expected, abs=1e-5)


def test_jitter_actually_spreads_retries() -> None:
    delays = {with_jitter(4.0) for _ in range(50)}
    assert len(delays) > 1 and all(2.0 <= d <= 4.0 for d in delays)


# ---- Token bucket in Postgres ----------------------------------------------------

db = pytest.mark.usefixtures("db")


@db
async def test_bucket_allows_a_burst_then_refills_at_the_steady_rate() -> None:
    limiter, settings = ChatRateLimiter(), limits(per_ip=3, window_s=60)  # 1 token / 20 s

    burst = [await allowed(limiter, "1.1.1.1", settings, at(0)) for _ in range(4)]
    assert burst == [True, True, True, False]

    assert not await allowed(limiter, "1.1.1.1", settings, at(19))  # 0.95 tokens
    assert await allowed(limiter, "1.1.1.1", settings, at(21))  # refilled one
    assert await allowed(limiter, "2.2.2.2", settings, at(21))  # buckets are per IP


@db
async def test_refusal_carries_retry_after_until_the_next_token() -> None:
    limiter, settings = ChatRateLimiter(), limits(per_ip=1, window_s=60)
    await limiter.check("1.1.1.1", settings, now=at(0))

    with pytest.raises(HTTPException) as refused:
        await limiter.check("1.1.1.1", settings, now=at(45))

    assert refused.value.headers == {"Retry-After": "15"}


@db
async def test_two_instances_share_one_bucket() -> None:
    """Two limiters stand in for two app servers: the count is in the database."""
    settings = limits(per_ip=2, window_s=600)
    server_a, server_b = ChatRateLimiter(), ChatRateLimiter()

    assert await allowed(server_a, "1.1.1.1", settings, at(0))
    assert await allowed(server_b, "1.1.1.1", settings, at(1))
    assert not await allowed(server_a, "1.1.1.1", settings, at(2))


@db
async def test_concurrent_requests_never_overspend_the_bucket() -> None:
    settings = limits(per_ip=3, window_s=600)
    limiters = [ChatRateLimiter() for _ in range(10)]

    results = await asyncio.gather(*(allowed(lim, "9.9.9.9", settings, at(0)) for lim in limiters))

    assert sum(results) == 3


@db
async def test_daily_cap_is_global_and_a_refused_turn_spends_nothing() -> None:
    limiter, settings = ChatRateLimiter(), limits(per_ip=1, window_s=600, daily=2)

    assert await allowed(limiter, "1.1.1.1", settings, at(0))
    # Refused by its own bucket: the transaction rolls back the daily count too.
    assert not await allowed(limiter, "1.1.1.1", settings, at(1))
    assert await allowed(limiter, "2.2.2.2", settings, at(2))  # still 2nd of 2 today
    with pytest.raises(HTTPException, match="today's message limit"):
        await limiter.check("3.3.3.3", settings, now=at(3))
    assert await allowed(limiter, "3.3.3.3", settings, at(86_400))  # a new UTC day


async def test_limiter_fails_open_when_the_database_is_unreachable() -> None:
    def broken_factory() -> None:
        raise OSError("connection refused")

    limiter = ChatRateLimiter(session_factory=broken_factory)  # type: ignore[arg-type]

    await limiter.check("1.1.1.1", limits(per_ip=1, daily=1), now=at(0))  # no 429, no crash


async def test_no_limits_configured_means_no_database_call() -> None:
    def must_not_be_called() -> None:
        raise AssertionError("the database was queried")

    limiter = ChatRateLimiter(session_factory=must_not_be_called)  # type: ignore[arg-type]
    await limiter.check("1.1.1.1", limits(), now=at(0))


@db
async def test_reaper_deletes_idle_buckets_but_keeps_todays_count() -> None:
    settings = limits(per_ip=1, window_s=60, daily=10)
    await ChatRateLimiter().check("1.1.1.1", settings, now=datetime.now(UTC))
    async with SessionLocal() as session:
        session.add(RateLimitBucket(key="ip:idle", tokens=0.0))
        session.add(RateLimitBucket(key="day:2026-01-01", tokens=5.0))
        await session.flush()
        # Backdate the idle ones (today's day row stays as written).
        old = datetime.now(UTC) - timedelta(days=3)
        await session.execute(
            update(RateLimitBucket)
            .where(RateLimitBucket.key.in_(["ip:idle", "day:2026-01-01"]))
            .values(updated_at=old)
        )
        await session.commit()

    result = await reap_orphans(SessionLocal, settings)

    async with SessionLocal() as session:
        keys = set((await session.scalars(select(RateLimitBucket.key))).all())
    assert result.rate_limit_rows == 2
    assert keys == {"ip:1.1.1.1", f"day:{datetime.now(UTC).date().isoformat()}"}


# ---- Static files: cache hashed assets forever, revalidate the page -------------------


async def test_hashed_assets_are_immutable_and_the_page_revalidates(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<!doctype html><title>Recall</title>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-3f9a1c.js").write_text("console.log(1)")
    get_settings.cache_clear()
    import os

    os.environ["STATIC_DIR"] = str(tmp_path)
    try:
        app = create_app()
    finally:
        del os.environ["STATIC_DIR"]
        get_settings.cache_clear()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        page = await c.get("/")
        asset = await c.get("/assets/index-3f9a1c.js")
        missing = await c.get("/assets/nope.js")
        revisit = await c.get("/", headers={"If-None-Match": page.headers["etag"]})

    assert page.headers["cache-control"] == REVALIDATE
    assert asset.headers["cache-control"] == IMMUTABLE
    assert missing.status_code == 404 and "cache-control" not in missing.headers
    assert revisit.status_code == 304  # no-cache still lets the browser reuse its copy


# ---- The ranking index ------------------------------------------------------------


@db
async def test_ranking_query_can_use_the_partial_score_index() -> None:
    async with engine.connect() as conn:
        await conn.execute(text("SET LOCAL enable_seqscan = off"))  # tiny table: force the choice
        plan = (
            await conn.execute(
                text(
                    "EXPLAIN SELECT id, score FROM job_analyses "
                    "WHERE score IS NOT NULL ORDER BY score DESC LIMIT 20"
                )
            )
        ).scalars()
        plan_text = "\n".join(plan)
    assert "ix_job_analyses_score_ranked" in plan_text

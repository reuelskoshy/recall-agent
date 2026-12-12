"""Retry delays with jitter.

Exponential backoff alone keeps clients in lockstep: if a dependency drops a
hundred connections at once, all hundred retry after exactly 0.5 s, then 1 s,
then 2 s, and hit it together each time. Jitter spreads them out.

"Equal jitter": each wait is a random point between half and all of its
exponential step. Keeping the lower half means the wait still grows with each
attempt (unlike "full jitter", which can retry almost at once), and the upper
bound keeps the worst case the same as plain backoff.
"""

import asyncio
import random
from collections.abc import Awaitable, Callable

Rand = Callable[[], float]
"""Returns a float in [0, 1); injectable so tests can pin the delay."""


def with_jitter(delay_s: float, rand: Rand = random.random) -> float:
    """A random delay in [delay_s / 2, delay_s]."""
    return delay_s * (0.5 + 0.5 * rand())


Sleep = Callable[[float], Awaitable[None]]


async def wait(delay_s: float) -> None:
    """The one real wait in app code: retry backoff and fixed-interval loops."""
    await asyncio.sleep(delay_s)

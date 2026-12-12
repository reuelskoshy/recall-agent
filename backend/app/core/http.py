"""The one way to make an outbound HTTP client.

Every client gets an explicit timeout (httpx's 5 s default is easy to forget
and wrong for most calls) and ignores proxy environment variables, which would
otherwise route requests around the SSRF transport.
"""

import httpx

HttpClient = httpx.AsyncClient


def http_client(
    *,
    timeout: float | httpx.Timeout,
    transport: httpx.AsyncBaseTransport | None = None,
    headers: dict[str, str] | None = None,
    follow_redirects: bool = False,
    max_redirects: int = 20,
) -> HttpClient:
    return httpx.AsyncClient(
        timeout=timeout,
        transport=transport,
        headers=headers,
        follow_redirects=follow_redirects,
        max_redirects=max_redirects,
        trust_env=False,
    )

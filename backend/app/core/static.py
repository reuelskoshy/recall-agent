"""Serving the built frontend with the right browser caching.

Vite names every built JS/CSS file after a hash of its content
(`assets/index-3f9a1c.js`) and puts them under `assets/`. A changed file gets a
new name, so these can be cached for a year and never revalidated. Everything
else, above all `index.html`, keeps its name across deploys and must be
revalidated on each load (`no-cache` still lets the browser keep it and send
If-None-Match; the server answers 304 when it hasn't changed). Otherwise a
browser could keep an old index.html pointing at assets the new deploy no
longer has.
"""

from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

HASHED_ASSETS_PREFIX = "assets/"
IMMUTABLE = "public, max-age=31536000, immutable"
REVALIDATE = "no-cache"


def cache_control_for(path: str) -> str:
    """The Cache-Control value for a path relative to the static root."""
    return IMMUTABLE if path.startswith(HASHED_ASSETS_PREFIX) else REVALIDATE


class CachedStaticFiles(StaticFiles):
    """StaticFiles that sets Cache-Control by file kind (see module docstring)."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code < 400:
            response.headers["Cache-Control"] = cache_control_for(path.replace("\\", "/"))
        return response

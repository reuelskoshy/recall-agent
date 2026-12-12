"""Start the backend for the end-to-end driver on a fresh database.

Recreates `<dev db>_e2e` (never the dev data), migrates it, then serves the app
with the scripted fake LLM and fake embeddings, so runs are repeatable and free.
Run from backend/: uv run python ../scripts/e2e_server.py PORT
"""

import asyncio
import os
import subprocess
import sys

import asyncpg
from sqlalchemy.engine import make_url

from app.core.config import get_settings


async def recreate(name: str) -> None:
    dev = make_url(get_settings().database_url)
    admin = await asyncpg.connect(
        host=dev.host, port=dev.port, user=dev.username, password=dev.password, database="postgres"
    )
    try:
        await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()


def main() -> int:
    port = sys.argv[1]
    dev = make_url(get_settings().database_url)
    name = f"{dev.database}_e2e"
    asyncio.run(recreate(name))
    env = {
        **os.environ,
        "DATABASE_URL": dev.set(database=name).render_as_string(False),
        "LLM_PROVIDER": "fake",
        "EMBEDDING_PROVIDER": "fake",
        "DEMO_PASSWORD": "",
        "WEB_SEARCH_API_KEY": "",
        "SQL_BACKEND": "postgres",
    }
    migrated = subprocess.run(["alembic", "upgrade", "head"], env=env, check=False)
    if migrated.returncode != 0:
        return migrated.returncode
    serve = ["uvicorn", "app.main:app", "--port", port]
    return subprocess.run(serve, env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())

"""Test environment, set before anything imports the app (pytest imports this
package before conftest).

DB-backed tests use a separate `<db>_test` database, so they never touch development data.
"""

import os

from sqlalchemy.engine import make_url

from app.core.config import get_settings

# Point the app at the test database BEFORE anything creates the engine.
DEV_URL = make_url(get_settings().database_url)
TEST_DB_NAME = f"{DEV_URL.database}_test"
os.environ["DATABASE_URL"] = DEV_URL.set(database=TEST_DB_NAME).render_as_string(
    hide_password=False
)
os.environ["ENVIRONMENT"] = "test"
# Never download/load the real embedding model in tests.
os.environ["EMBEDDING_PROVIDER"] = "fake"
# SQL tests use the local Postgres dataset, whatever .env selects (never a real warehouse).
os.environ["SQL_BACKEND"] = "postgres"
# Opt in per test: background extraction would consume scripted fake-LLM turns.
os.environ["MEMORY_AUTO_EXTRACT"] = "false"
# No real web searches from tests, whatever .env says.
os.environ["WEB_SEARCH_API_KEY"] = ""
get_settings.cache_clear()

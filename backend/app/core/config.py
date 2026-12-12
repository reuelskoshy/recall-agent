"""Application settings loaded from environment variables (and an optional .env file)."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url


class Settings(BaseSettings):
    """Typed, validated configuration. Every value can be overridden by an env var."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Recall"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    database_url: str = Field(
        default="postgresql+asyncpg://recall:recall@localhost:5433/recall",
        description="SQLAlchemy async URL (asyncpg driver).",
    )
    cors_origins: list[str] = ["http://localhost:5173"]

    # ---- Database resilience ----
    db_connect_timeout_s: float = Field(default=10.0, gt=0, description="Per connection attempt.")
    db_connect_retries: int = Field(
        default=3, ge=0, description="Retries for a failed connect (cold start, network blip)."
    )
    db_command_timeout_s: float = Field(
        default=30.0, gt=0, description="Client-side limit for any single statement."
    )
    db_pool_timeout_s: float = Field(
        default=10.0, gt=0, description="Wait for a free pooled connection before failing."
    )
    health_db_timeout_s: float = Field(
        default=3.0, gt=0, description="Readiness reports the database down after this long."
    )
    db_pool_recycle_s: int = Field(
        default=300,
        ge=-1,
        description="Replace connections older than this (Neon drops idle ones; -1 = never).",
    )

    # ---- Public demo deployment ----
    demo_password: str | None = Field(
        default=None,
        description="If set, every API call except /health and /auth needs a token "
        "obtained with this password (POST /api/auth/login).",
    )
    rate_limit_chat_per_ip: int = Field(
        default=20, ge=0, description="Chat turns per client IP per window (0 = unlimited)."
    )
    rate_limit_window_s: int = Field(
        default=600, ge=1, description="The per-IP bucket refills fully over this many seconds."
    )
    rate_limit_db_timeout_s: float = Field(
        default=2.0, gt=0, description="Past this, the limiter lets the request through."
    )
    trusted_proxy_hops: int = Field(
        default=0,
        ge=0,
        description="Reverse proxies in front of the app (1 on Cloud Run/HF Spaces). Their "
        "X-Forwarded-For entries identify the client; 0 = use the socket address.",
    )
    daily_chat_limit: int = Field(
        default=0, ge=0, description="Chat turns per UTC day across everyone (0 = unlimited)."
    )
    static_dir: str | None = Field(
        default=None, description="Serve the built frontend from here (production image)."
    )

    # ---- query_database (read-only SQL) ----
    readonly_db_user: str = Field(
        default="recall_reader",
        pattern=r"^[a-z_][a-z0-9_]{0,62}$",
        description="Login role the SQL tool connects as; it may only SELECT the dataset.",
    )
    readonly_db_password: str = "recall_reader"
    database_readonly_url: str | None = Field(
        default=None,
        description="Explicit URL for the SQL tool. Default: DATABASE_URL with the "
        "read-only user and password swapped in.",
    )
    sql_backend: Literal["postgres", "snowflake"] = Field(
        default="postgres",
        description="Where query_database runs: the local Postgres dataset, or a Snowflake "
        "warehouse loaded with the same dataset (see app/datasets/snowflake_setup.py).",
    )
    snowflake_account: str = Field(default="", description="Account identifier, ORG-ACCOUNT.")
    snowflake_user: str = "RECALL_AGENT"
    snowflake_private_key_path: str = Field(
        default="secrets/snowflake_rsa_key.p8",
        description="PKCS#8 private key for key-pair auth (relative paths are also tried "
        "from the repository root).",
    )
    snowflake_private_key_passphrase: str | None = None
    snowflake_role: str = "RECALL_READER"
    snowflake_warehouse: str = "RECALL_WH"
    snowflake_database: str = "RECALL"
    snowflake_schema: str = "ACME"
    sql_max_rows: int = Field(default=50, ge=1, le=500, description="Rows returned per query.")
    sql_statement_timeout_ms: int = Field(
        default=5000, ge=100, description="Postgres statement_timeout for the SQL tool."
    )

    # ---- Web tools ----
    web_search_provider: Literal["tavily", "fake"] = Field(
        default="tavily", description="Search API behind web_search (see app/web/search.py)."
    )
    web_search_api_key: str | None = Field(
        default=None, description="Enables web_search (Tavily keys start with tvly-)."
    )
    web_search_max_results: int = Field(default=5, ge=1, le=10)
    web_fetch_enabled: bool = Field(
        default=True, description="Offer fetch_url (public addresses only; needs no key)."
    )
    web_fetch_max_bytes: int = Field(
        default=2_000_000, ge=10_000, description="Stop downloading a page after this many bytes."
    )
    web_fetch_max_chars: int = Field(
        default=3500, ge=500, description="Page text passed to the model (fits the tool limit)."
    )
    web_timeout_s: float = Field(default=10.0, gt=0, description="Per web request.")

    llm_provider: str = Field(default="openai", description="openai | fake (see llm/factory.py)")
    llm_timeout_s: float = 60.0
    llm_max_retries: int = Field(
        default=4, ge=0, description="Retries on 429/5xx/network errors, with exponential backoff."
    )
    llm_api_key: str = ""
    llm_chat_model: str = "gpt-5.4-mini"
    llm_base_url: str | None = Field(
        default=None, description="Point at any OpenAI-compatible server, e.g. Ollama's /v1."
    )

    llm_reasoning_field: str | None = Field(
        default=None,
        description="Send each assistant message's reasoning back under this key "
        "(e.g. 'reasoning' for IFM K2). Leave unset for OpenAI.",
    )

    llm_breaker_failure_threshold: int = Field(
        default=3,
        ge=0,
        description="Transient LLM failures in a row that open the circuit breaker "
        "(fail fast / go to the fallback). 0 = no breaker.",
    )
    llm_breaker_reset_s: float = Field(
        default=30.0, gt=0, description="How long the breaker stays open before a probe."
    )
    llm_fallback_model: str | None = Field(
        default=None,
        description="Model to use when the primary is down (unset = no fallback). Same "
        "OpenAI-compatible protocol; base URL and key default to the primary's.",
    )
    llm_fallback_base_url: str | None = None
    llm_fallback_api_key: str | None = None
    llm_fallback_reasoning_field: str | None = Field(
        default=None, description="Like LLM_REASONING_FIELD, for the fallback (not inherited)."
    )

    chat_history_limit: int = Field(
        default=20, description="Max past messages sent to the model (token-aware in Phase 5)."
    )

    agent_max_iterations: int = Field(
        default=6, ge=1, description="Max LLM calls per turn; the last one gets no tools."
    )
    agent_turn_timeout_s: float = Field(default=120.0, description="Wall-clock budget per turn.")
    memory_recall_timeout_s: float = Field(
        default=5.0, gt=0, description="Memory recall budget; past it, the turn goes on without."
    )
    tool_timeout_s: float = Field(default=15.0, description="Default per-tool-call timeout.")
    tool_max_result_chars: int = Field(
        default=4000, description="Tool output longer than this is truncated before the LLM."
    )

    # ---- Embeddings & RAG ----
    embedding_provider: str = Field(
        default="sentence_transformers", description="sentence_transformers | fake"
    )
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(
        default=384, description="Must match the vector(N) column; changing it needs a migration."
    )
    embedding_query_prefix: str = Field(
        default="Represent this sentence for searching relevant passages: ",
        description="BGE's retrieval instruction, prepended to queries (not documents).",
    )
    rag_chunk_size: int = Field(default=1000, description="Max characters per chunk.")
    rag_chunk_overlap: int = Field(default=150, description="Characters shared by neighbours.")
    rag_top_k: int = Field(default=5, description="Passages returned by search_documents.")
    rag_min_similarity: float = Field(
        default=0.5,
        description="Cosine similarity below which a passage counts as irrelevant "
        "(calibrated for bge-small-en-v1.5: on-topic ~0.55-0.8, off-topic <0.48).",
    )
    rag_candidates: int = Field(
        default=20, description="Candidates fetched from each of vector and keyword search."
    )
    max_upload_mb: int = 20
    ingest_timeout_s: float = Field(
        default=600.0, gt=0, description="A document still not ingested after this is failed."
    )

    # ---- Recovery ----
    reaper_interval_s: float = Field(
        default=60.0,
        ge=0,
        description="How often to fail runs and ingestions orphaned by a crash or restart "
        "(0 = never).",
    )

    # ---- Recall Jobs (docs/jobs-plan.md) ----
    jobs_enabled: bool = Field(
        default=False,
        description="The private job-search pipeline. Keep false on the public demo.",
    )
    jobs_run_timeout_s: float = Field(
        default=900.0, gt=0, description="Hard deadline for one ingestion run."
    )
    jobs_feed_timeout_s: float = Field(
        default=60.0, gt=0, description="Deadline for one feed (one board, thread or query)."
    )
    jobs_http_timeout_s: float = Field(default=15.0, gt=0, description="Per source request.")
    jobs_http_max_attempts: int = Field(
        default=3, ge=1, le=5, description="Tries per request on transient errors only."
    )
    jobs_feed_concurrency: int = Field(default=4, ge=1, le=16)
    jobs_hn_enabled: bool = Field(default=True, description="Read HN 'Who is hiring?'.")
    jobs_hn_keywords: list[str] = Field(
        default_factory=list,
        description="Keep only HN posts containing one of these (case-insensitive); "
        'empty keeps all. JSON list, e.g. ["bengaluru", "remote"].',
    )
    jobs_search_queries: list[str] = Field(
        default_factory=list,
        description="Web searches for listings (uses WEB_SEARCH_*). JSON list. Never logged.",
    )
    jobs_search_max_results: int = Field(default=10, ge=1, le=20)
    jobs_extract_max_per_run: int = Field(
        default=50, ge=0, description="New listings sent to the LLM per run (bounds the bill)."
    )
    jobs_prefilter_enabled: bool = Field(
        default=True,
        description="Skip, before extraction, listings whose title or raw location the "
        "rules would certainly reject, and extract senior titles last.",
    )
    jobs_extract_concurrency: int = Field(default=3, ge=1, le=10)
    jobs_extract_timeout_s: float = Field(
        default=120.0, gt=0, description="Per listing (reasoning models are slow)."
    )
    jobs_extract_max_attempts: int = Field(
        default=3, ge=1, description="Give up on a listing the model fails to parse this often."
    )
    # Ranking (app/jobs/scoring.py explains each component and the defaults).
    # Weights are relative: they are rescaled over the components that apply.
    jobs_score_w_semantic: float = Field(default=0.30, ge=0)
    jobs_score_w_technology: float = Field(default=0.25, ge=0)
    jobs_score_w_experience: float = Field(default=0.20, ge=0)
    jobs_score_w_location: float = Field(default=0.10, ge=0)
    jobs_score_w_salary: float = Field(default=0.05, ge=0)
    jobs_score_w_freshness: float = Field(default=0.10, ge=0)
    jobs_score_freshness_half_life_days: float = Field(default=14.0, gt=0)
    jobs_score_similarity_floor: float = Field(
        default=0.55, description="Cosine similarity that maps to a semantic value of 0."
    )
    jobs_score_similarity_ceiling: float = Field(
        default=0.80, description="Cosine similarity that maps to a semantic value of 1."
    )
    # Drafting (app/jobs/drafting.py): a draft that fails the claims check is
    # regenerated, with the failures as feedback, up to this many times in total.
    jobs_draft_max_attempts: int = Field(default=3, ge=1, le=5)
    jobs_draft_timeout_s: float = Field(
        default=120.0, gt=0, description="Deadline for one drafting LLM call."
    )
    jobs_draft_max_words: int = Field(
        default=120, ge=30, le=300, description="Word limit for an outreach email's body."
    )
    jobs_denied_domains: list[str] = Field(
        default_factory=list,
        description="Extra domains never used (LinkedIn is always denied). JSON list.",
    )

    # ---- Long-term memory ----
    # score = w_sim * similarity + w_rec * recency + w_imp * importance, each term in [0, 1].
    memory_weight_similarity: float = Field(default=0.7, ge=0)
    memory_weight_recency: float = Field(default=0.2, ge=0)
    memory_weight_importance: float = Field(default=0.1, ge=0)
    memory_half_life_days: float = Field(
        default=30.0, gt=0, description="Recency halves every N days since last use."
    )
    memory_min_similarity: float = Field(
        default=0.5, description="Memories less similar than this to the query are never used."
    )
    memory_dedup_similarity: float = Field(
        default=0.9, description="A new memory this similar to an existing one updates it instead."
    )
    memory_inject_k: int = Field(
        default=5, ge=0, description="Top-ranked memories added to the system prompt each turn."
    )
    memory_core_min_importance: int = Field(
        default=4,
        ge=1,
        le=6,
        description="Memories this important (and all instructions) are always in the prompt.",
    )
    memory_core_limit: int = Field(default=10, ge=0, description="Max always-on memories.")
    memory_auto_extract: bool = Field(
        default=True, description="After each turn, ask the LLM to extract memories."
    )

    @property
    def readonly_url(self) -> str:
        """Connection URL for the read-only SQL role."""
        if self.database_readonly_url:
            return self.database_readonly_url
        return (
            make_url(self.database_url)
            .set(username=self.readonly_db_user, password=self.readonly_db_password)
            .render_as_string(hide_password=False)
        )

    @field_validator(
        "llm_base_url",
        "llm_reasoning_field",
        "llm_fallback_model",
        "llm_fallback_base_url",
        "llm_fallback_api_key",
        "llm_fallback_reasoning_field",
        "database_readonly_url",
        "snowflake_private_key_passphrase",
        "demo_password",
        "static_dir",
        "web_search_api_key",
        mode="before",
    )
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        """Treat blank values in .env (e.g. `LLM_BASE_URL=`) as unset."""
        return None if value == "" else value

    @field_validator("database_url", "database_readonly_url", mode="after")
    @classmethod
    def _asyncpg_url(cls, value: str | None) -> str | None:
        """Accept provider URLs as pasted (Neon, Supabase, Heroku style) and adapt them.

        `postgres://` / `postgresql://` get the asyncpg driver; libpq's `sslmode`
        becomes asyncpg's `ssl`; `channel_binding` (unsupported) is dropped.
        """
        if value is None:
            return None
        url = make_url(value)
        if url.drivername in ("postgres", "postgresql"):
            url = url.set(drivername="postgresql+asyncpg")
        query = dict(url.query)
        if "sslmode" in query:
            query["ssl"] = query.pop("sslmode")
        query.pop("channel_binding", None)
        return url.set(query=query).render_as_string(hide_password=False)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read the environment once per process)."""
    return Settings()

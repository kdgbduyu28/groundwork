"""Runtime configuration.

Every knob that costs money or changes retrieval quality lives here, so the
ablation runs in `evals/` can sweep them without touching application code.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Model IDs are pinned per-node rather than globally. triage and grade are cheap
# classification and are the bulk of eval spend; they are the first thing to dial
# down (claude-sonnet-5-5, or claude-haiku-4-5) if a full ablation sweep gets
# expensive.
ModelId = Literal["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-4-5"]
# Thinking is always on for Opus 5.5 — effort is the depth/cost dial. Ignored for
# Haiku 4.5, which doesn't take it.
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    # Every field reads GROUNDWORK_<FIELD> from the environment (e.g.
    # GROUNDWORK_USE_RERANKER=false) except the few with an explicit alias.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="GROUNDWORK_",
        extra="ignore",
        populate_by_name=True,
    )

    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    database_url: str = Field(
        default="postgresql://groundwork:groundwork@localhost:5433/groundwork",
        alias="DATABASE_URL",
    )

    # --- Models, per graph node -------------------------------------------------
    triage_model: ModelId = "claude-opus-5-5"
    expand_model: ModelId = "claude-opus-5-5"
    grade_model: ModelId = "claude-opus-5-5"
    generate_model: ModelId = "claude-opus-5-5"
    verify_model: ModelId = "claude-opus-5-5"
    judge_model: ModelId = "claude-opus-5-5"

    # Classification and query rewriting are shallow; drafting a cited answer
    # and checking one claim-by-claim are where reasoning pays for itself.
    triage_effort: Effort = "low"
    expand_effort: Effort = "low"
    grade_effort: Effort = "low"
    generate_effort: Effort = "medium"
    verify_effort: Effort = "medium"
    judge_effort: Effort = "medium"

    # On a safety-classifier decline, re-run the request server-side on a model
    # chosen for the refusal category instead of failing the turn. A docs Q&A bot
    # should essentially never trip one; this is the backstop for when it does.
    use_refusal_fallback: bool = True

    # How many prior messages (user + assistant) triage and generate see. Bounds
    # per-turn cost on long threads; older turns stay in the checkpoint.
    history_window: int = 12

    # --- Embedding / rerank models (local ONNX via fastembed, no API key) --------
    dense_model: str = "BAAI/bge-base-en-v1.5"
    dense_dimensions: int = 768
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    # fastembed downloads ~0.5-1GB of ONNX weights here. Defaults onto the
    # external SSD to keep the near-full internal disk clear; reviewers on
    # another machine set GROUNDWORK_MODEL_CACHE_DIR (or let fastembed default).
    model_cache_dir: str = Field(
        default="/Volumes/SSD/groundwork-models", alias="GROUNDWORK_MODEL_CACHE_DIR"
    )

    # --- Chunking ---------------------------------------------------------------
    chunk_target_tokens: int = 512
    chunk_overlap_tokens: int = 64

    # --- Retrieval --------------------------------------------------------------
    # Each arm returns `retrieval_candidates`; RRF fuses them; the cross-encoder
    # reranks the union down to `rerank_top_k`.
    retrieval_candidates: int = 40
    rerank_top_k: int = 8
    rrf_k: int = 60
    # How many rewrites triage (first attempt) or expand (CRAG retry) adds to the
    # question before fusion.
    query_expansions: int = 3
    # Most of one chunk a prompt will carry. Chunks target ~2,000 characters, so
    # this only bites on something odd, like a page with one enormous line.
    passage_max_chars: int = 6000

    # Ablation switches. The README's ablation table is produced by flipping these.
    use_sparse_arm: bool = True
    use_reranker: bool = True
    use_query_expansion: bool = True
    use_crag_loop: bool = True

    # --- Cycle guards -----------------------------------------------------------
    # Without these, a bad corpus turns the CRAG loop into an unbounded spend.
    max_retrieval_attempts: int = 2
    max_regenerations: int = 1

    # --- Corpus -----------------------------------------------------------------
    # The LangGraph/LangChain OSS docs live under docs.langchain.com/oss/python/*
    # and each page is served as clean markdown at <url>.md. The root llms.txt
    # there indexes only LangSmith + API-reference pages, so the sitemap is the
    # canonical way to enumerate the OSS docs. ~190 pages.
    sitemap_url: str = "https://docs.langchain.com/sitemap.xml"
    corpus_url_prefix: str = "https://docs.langchain.com/oss/python/"
    ingest_concurrency: int = 8

    # --- API --------------------------------------------------------------------
    # Comma-separated browser origins allowed to call the streaming API. The
    # Next.js dev server is :3000; override for a deployed frontend.
    api_cors_origins: str = Field(default="http://localhost:3000", alias="GROUNDWORK_CORS_ORIGINS")
    # Load the ONNX models at API startup instead of on the first question.
    warmup_models: bool = True
    # Spend guards for a public deploy (0 = off). Every question is several
    # Claude calls; see api/limits.py.
    rate_limit_per_minute: int = 0
    daily_question_cap: int = 0
    # Longest one turn may run before it is stopped, and how often a quiet stream
    # sends a keep-alive comment so proxies don't drop it.
    turn_timeout_seconds: float = 180.0
    stream_heartbeat_seconds: float = 15.0

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.api_cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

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
# down to claude-haiku-4-5 if a full ablation sweep gets expensive.
ModelId = Literal["claude-opus-4-8", "claude-sonnet-5", "claude-haiku-4-5"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    database_url: str = Field(
        default="postgresql://groundwork:groundwork@localhost:5433/groundwork",
        alias="DATABASE_URL",
    )

    # --- Models, per graph node -------------------------------------------------
    triage_model: ModelId = "claude-opus-4-8"
    expand_model: ModelId = "claude-opus-4-8"
    grade_model: ModelId = "claude-opus-4-8"
    generate_model: ModelId = "claude-opus-4-8"
    verify_model: ModelId = "claude-opus-4-8"
    judge_model: ModelId = "claude-opus-4-8"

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
    # How many rewrites the expand node adds to the original query before fusion.
    query_expansions: int = 3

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

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.api_cors_origins.split(",") if o.strip()]

    @property
    def sync_database_url(self) -> str:
        """psycopg-style DSN. Identical here, but kept explicit so callers read clearly."""
        return self.database_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

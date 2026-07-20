# Groundwork

**A self-correcting, citation-verified RAG agent that answers questions about LangGraph — built with LangGraph.**

The corpus is the official LangChain/LangGraph open-source documentation (~190 pages under [`docs.langchain.com/oss/python`](https://docs.langchain.com/oss/python/langgraph/overview)), so every answer this thing gives is checkable against the source by anyone reading this repo.

> 🚧 **Under construction.** Phase 4 of 7. See [Build status](#build-status).

---

## Why this exists

Most RAG demos are a vector store, a `similarity_search()` call, and a prompt. They demo well and fall over on contact with a real corpus. This one is built to answer the question that actually gets asked in interviews: **"how do you know your retrieval is any good?"**

The answer is the [ablation table](#does-any-of-it-help) — every component in the pipeline has to earn its place with a number, and every row is reproducible with one command.

## Why LangGraph, and not a chain

Because the graph has **cycles**, and a chain can't express them:

```
              ┌──────────────── retry w/ feedback (max 2) ─────────┐
              ↓                                                    │
START → triage → expand → retrieve → grade ────────────────────────┘
          │                            │ sufficient
          │ direct/refuse              ↓
          └──────────────────────→ generate → verify ──→ END
                                       ↑                   │
                                       └── regenerate ─────┘
                                          (unsupported claims, max 1)
```

- **The CRAG cycle.** If `grade` decides the retrieved chunks don't actually answer the question, control flows *backwards* to `expand`, which rewrites the query using what we learned from the failure — rather than confidently answering from bad context.
- **The verification cycle.** `verify` checks each claim in the drafted answer against the chunk it cites. Unsupported claim → back to `generate` with the specific violations.

Both cycles are bounded (`max_retrieval_attempts`, `max_regenerations` in [`config.py`](backend/src/groundwork/config.py)). Unbounded agent loops are how you get a surprise API bill.

## Retrieval

Hybrid, because dense and lexical fail in different directions:

- **Dense** — `bge-base-en-v1.5` over pgvector, HNSW/cosine. Good at paraphrase, bad at exact identifiers.
- **Lexical** — Postgres native full-text. This is what finds `AsyncPostgresSaver` when the dense arm has blurred it into "some database checkpoint thing".
- **Fusion** — Reciprocal Rank Fusion across both arms and all expanded query variants.
- **Rerank** — a cross-encoder over the fused top-40, cut to top-8.

Embeddings and reranking run **locally via fastembed** (ONNX). No API key, no per-token cost — clone the repo and the whole retrieval stack runs for free. Only generation costs money.

## Does any of it help?

Each row is one flag in `config.py`. Numbers land here once the golden set is built (Phase 6).

| Config | recall@10 | MRR | faithfulness |
|---|---|---|---|
| dense only | — | — | — |
| + lexical arm (RRF hybrid) | — | — | — |
| + cross-encoder rerank | — | — | — |
| + CRAG retry loop | — | — | — |

## Stack

| | |
|---|---|
| Agent | LangGraph 1.2 · Claude Opus 4.8 (adaptive thinking) |
| Retrieval | fastembed (local ONNX) · pgvector · Postgres FTS · RRF |
| Backend | FastAPI · SSE streaming · psycopg 3 |
| State | Postgres checkpointer — real multi-turn, survives restarts |
| Frontend | Next.js 15 · TypeScript · Tailwind |
| Quality | pytest · ruff · mypy --strict · GitHub Actions |

## Quickstart

```bash
cp .env.example .env      # add your ANTHROPIC_API_KEY
make init                 # one-time: create the Postgres cluster + load schema
make install              # backend deps (uv)
make ingest               # fetch, chunk, embed, index (~5 min, no API cost)
make api                  # backend on :8000
make web                  # frontend on :3000
```

`make up` / `make down` start and stop the database on subsequent sessions.

**Requirements:** Python 3.13, Node 22 (`.nvmrc`), and Postgres 16+ with pgvector.
The dev setup uses [Postgres.app](https://postgresapp.com) (pgvector 0.8 bundled),
with the data directory on external storage — `backend/scripts/pg.sh` drives it.
No Postgres.app? `docker compose up -d --wait` gives you the identical schema and
DSN ([docker-compose.yml](docker-compose.yml)); the app doesn't care which one
is running.

## Build status

- [x] **Phase 0** — scaffold, Docker, pgvector schema, config
- [x] **Phase 1** — ingestion: sitemap → markdown → header-aware chunks → embed → index
- [x] **Phase 2** — hybrid retrieval: dense + lexical arms, RRF fusion, cross-encoder rerank
- [x] **Phase 3** — the LangGraph agent: triage → expand → retrieve → grade (CRAG) → generate → verify
- [x] **Phase 4** — streaming API: FastAPI + SSE over the graph (`/chat`, `/health`, `/history`)
- [ ] **Phase 5** — frontend with live graph trace
- [ ] **Phase 6** — evals + ablation table
- [ ] **Phase 7** — tests, CI, deploy

## License

MIT

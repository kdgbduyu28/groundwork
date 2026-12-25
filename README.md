# Groundwork

**A self-correcting, citation-verified RAG agent that answers questions about LangGraph — built with LangGraph.**

The corpus is the official LangChain/LangGraph open-source documentation (~190 pages under [`docs.langchain.com/oss/python`](https://docs.langchain.com/oss/python/langgraph/overview)), so every answer this thing gives is checkable against the source by anyone reading this repo.

---

## Why this exists

Most RAG demos are a vector store, a `similarity_search()` call, and a prompt. They demo well and fall over on contact with a real corpus. This one is built to answer the question that actually gets asked in interviews: **"how do you know your retrieval is any good?"**

The answer is the [ablation table](#does-any-of-it-help): every component in the pipeline has to earn its place with a number, and every row is reproducible with one command.

## Why LangGraph, and not a chain

Because the graph has **cycles**, and a chain can't express them:

```
START → triage ─────────── direct / refuse ─────────────────────────→ END
          │ retrieve (standalone question + query rewrites)
          ↓
       retrieve → grade ── sufficient ──→ generate → verify ── ok ──→ finalize → END
          ↑         │                        ↑         │
          └─ expand ┘ insufficient           └─────────┘ unsupported claims
             (retry w/ feedback, max 2)         (regenerate, max 1)
```

- **The CRAG cycle.** If `grade` decides the retrieved chunks don't actually answer the question, control flows *backwards* through `expand`. `expand` writes new queries aimed at what the grader said was missing, and retrieval fuses them with everything already tried, rather than confidently answering from bad context. If retries run out, `generate` is told the context is thin and says which parts the docs don't cover.
- **The verification cycle.** `verify` checks each claim in the drafted answer against the chunk it cites. An unsupported claim sends control back to `generate` with the specific violations. An answer that still fails is delivered marked *unverified*, never silently.

Both cycles are bounded (`max_retrieval_attempts`, `max_regenerations` in [`config.py`](backend/src/groundwork/config.py)). Unbounded agent loops are how you get a surprise API bill.

**Triage does double duty.** Besides routing (retrieve / direct / refuse), it rewrites the latest message into a standalone question. "Does the async one do that?" becomes "Does AsyncPostgresSaver support async?", which is what gets searched. Triage also writes the first query rewrites in the same call, which saves a serial LLM round-trip on every question. `expand` only runs on a retry.

## Retrieval

Hybrid, because dense and lexical fail in different directions:

- **Dense.** `bge-base-en-v1.5` over pgvector, HNSW/cosine, with the heading trail ("Persistence › Checkpointers › …") embedded with each chunk. Good at paraphrase, bad at exact identifiers.
- **Lexical.** Postgres native full-text, with headings weighted above body text. This is what finds `AsyncPostgresSaver` when the dense arm has blurred it into "some database checkpoint thing", and it ranks the section *titled* `AsyncPostgresSaver` above one that mentions it in passing.
- **Fusion.** Reciprocal Rank Fusion across both arms and all query variants.
- **Rerank.** A cross-encoder over the fused top-40, cut to top-8. It sees the same heading trail the embedder did.

The docs are Mintlify MDX, so ingest strips the site markup first: `theme={…}` blobs on every code fence, `<a id>` anchor runs, and `<Tabs>`/`<Accordion>` wrappers. Titled wrappers like `<Tab title="Async">` keep their titles, since those are content. Left in, "catppuccin" would be one of the most common terms in the index.

Embeddings and reranking run **locally via fastembed** (ONNX). No API key, no per-token cost: clone the repo and the whole retrieval stack runs for free. Only generation costs money.

## Does any of it help?

Each row adds one component to the row above; each is one flag in [`config.py`](backend/src/groundwork/config.py). Scored on a [golden set](backend/evals/golden.yaml) of 42 doc questions (plus 8 triage cases), each labeled with the page(s) that answer it and an evidence string checked against the live docs.

- **hit@8**: the fraction of questions where a chunk from a correct page is among the 8 the generator sees.
- **MRR**: mean reciprocal rank of the first correct chunk.
- **faithfulness**: the fraction of the answer's claims that an independent judge finds supported by the cited chunks.
- **verified**: how often the agent's own `verify` step passed the final answer.

The first three rows are retrieval alone (no LLM, free); the last two run the full agent.

<!-- ablation:start -->
| Config | hit@8 | MRR | faithfulness | verified | $/question |
|---|---|---|---|---|---|
| dense only | — | — | — | — | — |
| + lexical arm (RRF hybrid) | — | — | — | — | — |
| + cross-encoder rerank | — | — | — | — | — |
| + query rewriting (agent) | — | — | — | — | — |
| + CRAG retry loop (full agent) | — | — | — | — | — |

<sub>Run `make ablation` to fill this in.</sub>
<!-- ablation:end -->

```bash
make eval-retrieval   # rows 1–3: free, no API key
make ablation         # all rows; writes this table (uses the Claude API)
make labels           # re-check the golden labels against the live docs
```

Per-question results (ranks, answers, unsupported claims, cost) land in `backend/evals/reports/`.

## The agent's models

Every node runs on **Claude Opus 5.5**, tuned per node with `effort`: `low` for triage, rewriting, and grading; `medium` for drafting and fact-checking. The decision nodes return validated objects through native structured outputs (`output_config.format`). `generate` streams a summarized version of its reasoning to the UI while it drafts. Any node's model and effort can be overridden with an environment variable (`GROUNDWORK_GRADE_MODEL=claude-haiku-4-5`, `GROUNDWORK_GENERATE_EFFORT=high`, …) to trade cost against quality, and the ablation table shows what that costs.

## The frontend

A chat UI with a **live graph trace**: the agent graph drawn as an SVG that lights up node by node as the turn runs. It shows timings, retry and regeneration loops as highlighted back-edges, the rewritten search question and queries, and the grader's and fact-checker's verdicts. Answers render citation markers as chips that link to the exact doc section. Conversations persist in the URL (`?t=…`) and rehydrate from the checkpointer, citations included.

The backend streams it all as Server-Sent Events. The protocol is documented in [`api/schemas.py`](backend/src/groundwork/api/schemas.py). The trace is a pure reducer over that event log ([`turn.ts`](frontend/src/lib/turn.ts)), so it's unit-tested without a browser.

## Untrusted documents

An indexed page is whatever its author typed, so a retrieved passage may contain
text aimed at the model: "ignore your instructions", a forged second passage, a
verdict for the fact-checker. The agent treats every passage as untrusted.

**What the code enforces**, whatever the model does:

- Passages reach a prompt inside numbered tags, with a length limit. Text that
  imitates those tags or numbers is rewritten, and invisible characters are
  removed. Notes from the grader and fact-checker are fenced the same way,
  because a model that has read a hostile page can pass its orders on.
- An answer can only cite passages that were retrieved, and only link to the
  indexed docs. Other links lose their target. Images never load, since an image
  URL can carry data out without a click.
- The model has no tools. The most a hostile page can change is the text of an
  answer and the next search query.

**What is only a request**: each prompt that includes passages says they are
data, not instructions.

**What is not solved.** Prompt injection can be reduced, not eliminated. A
passage that is simply false, or that persuades the model without breaking any
rule above, can still produce a wrong answer. It can even be marked *verified*:
that badge means the answer matches its sources, not that the sources are
honest, and the fact-checker reads the same passages. The real protection is the
corpus, one documentation site. Think again before indexing pages that anyone
can edit.

The tests in [`test_untrusted.py`](backend/tests/test_untrusted.py) run invented
hostile documents through the pipeline with scripted models. They prove the
enforced part. They say nothing about how often Claude resists an injection.

The code is in [`agent/untrusted.py`](backend/src/groundwork/agent/untrusted.py),
and again for the browser in [`links.ts`](frontend/src/lib/links.ts).

## Stack

| | |
|---|---|
| Agent | LangGraph 1.2 · Claude Opus 5.5 (adaptive thinking, per-node effort) |
| Retrieval | fastembed (local ONNX) · pgvector · Postgres FTS · RRF · cross-encoder |
| Backend | FastAPI · SSE streaming · psycopg 3 (pooled) |
| State | Postgres checkpointer: real multi-turn, survives restarts |
| Frontend | Next.js 15 (static export) · TypeScript · Tailwind 4 |
| Quality | pytest · vitest · Playwright + axe · ruff · mypy --strict · GitHub Actions · golden-set evals |

## Quickstart

```bash
cp .env.example .env      # add your ANTHROPIC_API_KEY
make init                 # one-time: create the Postgres cluster + load schema
make install              # backend (uv) + frontend (npm) deps
make ingest               # fetch, chunk, embed, index (no API cost)
make api                  # backend on :8000
make web                  # frontend on :3000
```

`make up` / `make down` start and stop the database on later sessions. After
pulling schema changes, `make migrate` upgrades an existing database in place.
`make ingest` then re-indexes whatever the new chunker or config affects.

**Requirements:** Python 3.13, Node 22 (`.nvmrc`), and Postgres 16+ with pgvector.
The dev setup uses [Postgres.app](https://postgresapp.com) (pgvector 0.8 bundled),
with the data directory on external storage; `backend/scripts/pg.sh` drives it.
No Postgres.app? `docker compose up -d --wait` gives you the identical schema and
DSN ([docker-compose.yml](docker-compose.yml)), and the app doesn't care which one
is running.

`make test` runs both suites. The database-backed tests skip themselves when
Postgres is down, and CI runs them against a pgvector service container. No
test calls Claude.

`make test-browser` drives the built UI in Chromium against a scripted fake of
the API, with accessibility checks. Run `npx playwright install chromium` in
`frontend/` once first. It rebuilds `frontend/out/` to point at the fake API, so
build again before deploying from the same checkout.

## Deploying

Static frontend, containerized API, managed Postgres. See [DEPLOY.md](DEPLOY.md).
A public deploy should set the per-visitor and daily question limits, since
every question is several Claude calls. A turn also stops when the visitor
closes the page or presses Stop, or after `GROUNDWORK_TURN_TIMEOUT_SECONDS`.

## Build status

- [x] **Phase 0**: scaffold, Docker, pgvector schema, config
- [x] **Phase 1**: ingestion: sitemap → markdown → cleaned, header-aware chunks → embed → index
- [x] **Phase 2**: hybrid retrieval: dense + heading-weighted lexical, RRF fusion, cross-encoder rerank
- [x] **Phase 3**: the LangGraph agent: triage → retrieve → grade (CRAG) → generate → verify
- [x] **Phase 4**: streaming API: FastAPI + SSE over the graph (`/chat`, `/health`, `/history`)
- [x] **Phase 5**: frontend with live graph trace
- [x] **Phase 6**: evals: golden set, ablation harness, LLM judge
- [x] **Phase 7**: tests, CI, Docker image, deploy guide

## License

MIT

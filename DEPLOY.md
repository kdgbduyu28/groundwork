# Deploying Groundwork

Three pieces, each on the kind of host it suits:

| Piece | What it is | Suggested host |
|---|---|---|
| Database | Postgres 16+ with the `vector` extension | Neon, Supabase, or any managed Postgres with pgvector |
| API | The FastAPI container in `backend/Dockerfile` | Fly.io, Railway, Render, Cloud Run — anything that runs a container |
| Frontend | A static export (`frontend/out/`) | Cloudflare Pages, or any static host |

The API is the only piece with secrets or state. The frontend is plain files
that call it from the browser.

## 1. Database

Create a Postgres database with pgvector available, then load the schema and
the corpus **from your machine** (ingest is CPU-bound embedding; there's no
need to run it on the server):

```bash
export DATABASE_URL='postgresql://…'          # the managed DB's connection string
psql "$DATABASE_URL" -f backend/schema.sql     # idempotent; re-run after upgrades
cd backend && uv run groundwork ingest         # ~190 pages, no API cost
uv run groundwork doctor                       # confirms pgvector + chunk count
```

`groundwork ingest` is incremental: re-run it any time to pick up doc changes.
It skips unchanged pages, re-indexes changed ones, and prunes pages the docs
site removed.

## 2. API

```bash
docker build -t groundwork-api backend/
```

The image bakes in the ~0.6 GB of ONNX model weights, so a new container
answers its first question without downloading anything. Give it about
**2 GB of RAM**, because the embedder and cross-encoder live in memory.

Environment:

| Variable | Value |
|---|---|
| `ANTHROPIC_API_KEY` | required |
| `DATABASE_URL` | the database from step 1 |
| `GROUNDWORK_CORS_ORIGINS` | the frontend's origin, e.g. `https://groundwork.pages.dev` |
| `GROUNDWORK_RATE_LIMIT_PER_MINUTE` | per-visitor question limit, e.g. `5` |
| `GROUNDWORK_DAILY_QUESTION_CAP` | global daily ceiling, e.g. `300` |
| `GROUNDWORK_TURN_TIMEOUT_SECONDS` | longest one question may run; defaults to 180 |
| `PORT` | set by most hosts; defaults to 8000 |

**Set the two limits for any public deploy.** Each question makes four to six
Claude calls, and the limits are what bound the bill. They're in-memory, which
is correct for a single instance. If you scale out, each instance enforces
its own.

The per-visitor limit trusts the `X-Forwarded-For` header, because the image
runs uvicorn with `--forwarded-allow-ips='*'`. If your host appends to that
header instead of replacing it, a visitor can send a fake address and dodge the
per-visitor limit. The daily cap still holds.

Health check path: `GET /health`. It returns `"models": "loading"` for the
first few seconds after boot while the ONNX weights load.

## 3. Frontend

```bash
cd frontend
NEXT_PUBLIC_API_URL=https://your-api.example.com npm run build
```

Upload `frontend/out/` to the static host. On Cloudflare Pages, that's
`npx wrangler pages deploy out --project-name groundwork`, or connect the repo
with build command `npm run build`, output directory `out`, root `frontend`,
and `NEXT_PUBLIC_API_URL` set as a build variable. `NEXT_PUBLIC_API_URL` is
baked in at build time, so changing the API's address means rebuilding.

## After deploying

- Add the Pages URL to `GROUNDWORK_CORS_ORIGINS` on the API and restart it.
- Ask one question and check the trace panel runs through `finalize`.
- CI (`.github/workflows/ci.yml`) builds the Docker image on every push to
  `main`, so a broken image is caught before it's deployed.

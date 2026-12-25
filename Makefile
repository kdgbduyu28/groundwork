.DEFAULT_GOAL := help
SHELL := /bin/bash

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

init: ## One-time: create the Postgres cluster (on external SSD) + load schema
	./backend/scripts/pg.sh init

up: ## Start Postgres (pgvector)
	./backend/scripts/pg.sh up

down: ## Stop Postgres
	./backend/scripts/pg.sh down

psql: ## Open a psql shell against the groundwork DB
	./backend/scripts/pg.sh psql

migrate: ## Apply schema.sql to an existing database (idempotent upgrade)
	./backend/scripts/pg.sh migrate

reset: ## Destroy the database and recreate it from schema.sql
	./backend/scripts/pg.sh reset

install: ## Install backend + frontend deps
	cd backend && uv sync
	cd frontend && npm install

ingest: ## Fetch the docs corpus, chunk, embed, and index into pgvector
	cd backend && uv run groundwork ingest

search: ## Ad-hoc retrieval against the index: make search Q="how do checkpointers work?"
	cd backend && uv run groundwork search "$(Q)"

ask: ## Drive the agent from the CLI: make ask Q="..."
	cd backend && uv run groundwork ask "$(Q)"

api: ## Run the FastAPI server on :8000
	cd backend && uv run uvicorn groundwork.api.main:app --reload --port 8000

web: ## Run the Next.js frontend on :3000
	cd frontend && npm run dev

web-build: ## Static export of the frontend into frontend/out/
	cd frontend && npm run build

test: ## Run the test suites (DB tests skip if Postgres is down)
	cd backend && uv run pytest -q
	cd frontend && npm test

test-browser: ## Browser tests against a fake API (needs: npx playwright install chromium)
	cd frontend && npm run test:browser

lint: ## Lint and typecheck
	cd backend && uv run ruff check . && uv run ruff format --check . && uv run mypy src
	cd frontend && npm run typecheck

fmt: ## Autoformat
	cd backend && uv run ruff format . && uv run ruff check --fix .

eval: ## Score the full agent on the golden set (uses the API)
	cd backend && uv run groundwork eval

eval-retrieval: ## Score retrieval only — free, no API key
	cd backend && uv run groundwork eval --ablation --retrieval-only

ablation: ## Run the ablation sweep and write the README table
	cd backend && uv run groundwork eval --ablation --write-readme

labels: ## Re-check the golden set's labels against the live docs
	cd backend && uv run groundwork eval --check-labels

.PHONY: help init up down psql migrate reset install ingest search ask api web web-build test test-browser lint fmt eval eval-retrieval ablation labels

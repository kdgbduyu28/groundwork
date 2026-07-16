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

reset: ## Destroy the database and recreate it from schema.sql
	./backend/scripts/pg.sh reset

install: ## Install backend deps
	cd backend && uv sync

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

test: ## Run the test suite
	cd backend && uv run pytest -q

lint: ## Lint and typecheck
	cd backend && uv run ruff check . && uv run ruff format --check . && uv run mypy src

fmt: ## Autoformat
	cd backend && uv run ruff format . && uv run ruff check --fix .

eval: ## Run the full golden-set evaluation
	cd backend && uv run groundwork eval

ablation: ## Run the ablation sweep that produces the README table
	cd backend && uv run groundwork eval --ablation

.PHONY: help init up down psql reset install ingest search ask api web test lint fmt eval ablation

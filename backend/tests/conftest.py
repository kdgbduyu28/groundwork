"""Shared fixtures.

Tests that need Postgres take the `db_url` fixture, which probes the database
once per session and skips (fast) when it isn't reachable — so `make test`
works offline, and CI runs the full set against a service container.
"""

from __future__ import annotations

import os

# Before any groundwork import: settings are cached on first read. A dummy key
# lets build_agent construct its ChatAnthropic clients; nothing here calls
# Claude. Warmup off, so starting the API in a test never loads ONNX weights.
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test")
os.environ.setdefault("GROUNDWORK_WARMUP_MODELS", "false")

import psycopg
import pytest

from groundwork.config import get_settings


@pytest.fixture(scope="session")
def db_url() -> str:
    url = get_settings().database_url
    try:
        with psycopg.connect(url, connect_timeout=2) as conn:
            conn.execute("SELECT 1 FROM chunks LIMIT 1")
    except Exception as exc:
        pytest.skip(f"database not reachable ({type(exc).__name__}) — run `make up`")
    return url

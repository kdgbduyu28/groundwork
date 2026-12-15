"""Persist pages and their chunks into Postgres.

A page is the unit of change: if its content hash is unchanged since the last
ingest we skip it entirely (no re-embedding). When it has changed we replace all
of its chunks in one transaction, so the index never shows a half-updated page.
"""

from __future__ import annotations

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from groundwork.ingest.chunk import Chunk, heading_trail


def connect(dsn: str) -> psycopg.Connection:
    """Open a connection with the pgvector type adapters registered."""
    conn = psycopg.connect(dsn)
    register_vector(conn)
    return conn


def upsert_document(
    cur: psycopg.Cursor, url: str, title: str, content_hash: str
) -> tuple[int, bool]:
    """Insert or update the document row.

    Returns (document_id, changed) where `changed` is False when the stored
    content hash already matches — the signal to skip re-chunking.
    """
    cur.execute("SELECT id, content_hash FROM documents WHERE url = %s", (url,))
    row = cur.fetchone()
    if row is not None and row[1] == content_hash:
        return int(row[0]), False

    cur.execute(
        """
        INSERT INTO documents (url, title, content_hash, fetched_at)
        VALUES (%s, %s, %s, now())
        ON CONFLICT (url) DO UPDATE
            SET title = EXCLUDED.title,
                content_hash = EXCLUDED.content_hash,
                fetched_at = now()
        RETURNING id
        """,
        (url, title, content_hash),
    )
    inserted = cur.fetchone()
    assert inserted is not None  # RETURNING always yields a row
    return int(inserted[0]), True


def replace_chunks(
    cur: psycopg.Cursor,
    document_id: int,
    chunks: list[Chunk],
    embeddings: list[np.ndarray],
    chunk_hashes: list[str],
) -> None:
    """Delete the document's existing chunks and insert the new set."""
    cur.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
    # executemany pipelines the inserts: one round-trip per page, not per chunk.
    cur.executemany(
        """
        INSERT INTO chunks (
            document_id, chunk_index, content, heading_path, heading_text,
            anchor, token_count, content_hash, dense_embedding
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        [
            (
                document_id,
                chunk.chunk_index,
                chunk.content,
                chunk.heading_path,
                heading_trail(chunk.heading_path),
                chunk.anchor,
                chunk.token_count,
                chunk_hash,
                embedding,
            )
            for chunk, embedding, chunk_hash in zip(chunks, embeddings, chunk_hashes, strict=True)
        ],
    )


def prune_documents(cur: psycopg.Cursor, keep_urls: list[str]) -> int:
    """Delete documents (and, by cascade, their chunks) not in `keep_urls`.

    A page removed from the docs site would otherwise stay retrievable forever,
    and the agent would cite a URL that 404s. Returns the number removed.
    """
    cur.execute("DELETE FROM documents WHERE NOT (url = ANY(%s))", (keep_urls,))
    return cur.rowcount

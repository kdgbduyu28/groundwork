"""The ingest pipeline: catalog -> fetch -> chunk -> embed -> index.

Fetching is concurrent and async; chunking and embedding are CPU-bound and run
synchronously per page; the database write for each page is its own transaction.
Pages whose content hash is unchanged are skipped before any embedding work.

The stored hash covers the page *and* how it was indexed (chunker version,
chunk sizes, embedding model), so changing any of those re-indexes on the next
`make ingest` instead of silently keeping chunks built the old way.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn

from groundwork.config import Settings
from groundwork.ingest.catalog import fetch_catalog
from groundwork.ingest.chunk import CHUNKER_VERSION, chunk_markdown, embed_text
from groundwork.ingest.embed import Embedder
from groundwork.ingest.fetch import content_hash, fetch_all
from groundwork.ingest.store import connect, prune_documents, replace_chunks, upsert_document


@dataclass
class IngestReport:
    pages_fetched: int
    pages_indexed: int
    pages_skipped: int
    chunks_written: int
    pages_pruned: int = 0


def index_fingerprint(settings: Settings) -> str:
    """Everything besides page content that determines what gets stored."""
    return (
        f"chunker={CHUNKER_VERSION};target={settings.chunk_target_tokens};"
        f"overlap={settings.chunk_overlap_tokens};dense={settings.dense_model}"
    )


def run_ingest(
    settings: Settings,
    console: Console,
    limit: int | None = None,
    force: bool = False,
) -> IngestReport:
    """Run the full ingest and return a summary."""
    console.print(f"[bold]Cataloguing[/] from {settings.sitemap_url}")
    urls = fetch_catalog(settings)
    if limit is not None:
        urls = urls[:limit]
    console.print(f"  {len(urls)} pages under {settings.corpus_url_prefix}")

    console.print(f"[bold]Fetching[/] markdown (concurrency={settings.ingest_concurrency})")
    docs = asyncio.run(fetch_all(urls, settings.ingest_concurrency))
    failed = len(urls) - len(docs)
    if failed:
        console.print(f"  [yellow]{failed} page(s) failed to fetch and were skipped[/]")

    embedder = Embedder(settings.dense_model, settings.model_cache_dir)
    fingerprint = index_fingerprint(settings)
    report = IngestReport(
        pages_fetched=len(docs), pages_indexed=0, pages_skipped=0, chunks_written=0
    )

    with (
        connect(settings.database_url) as conn,
        Progress(
            TextColumn("[bold]Indexing[/]"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("{task.fields[title]}"),
            console=console,
        ) as progress,
    ):
        task = progress.add_task("index", total=len(docs), title="")
        for doc in docs:
            progress.update(task, title=doc.title[:48])
            with conn.cursor() as cur:
                stored_hash = content_hash(f"{fingerprint}\n{doc.content_hash}")
                document_id, changed = upsert_document(cur, doc.url, doc.title, stored_hash)
                if not changed and not force:
                    conn.commit()
                    report.pages_skipped += 1
                    progress.advance(task)
                    continue

                chunks = chunk_markdown(
                    doc.markdown, settings.chunk_target_tokens, settings.chunk_overlap_tokens
                )
                embeddings = embedder.embed([embed_text(c) for c in chunks])
                chunk_hashes = [content_hash(c.content) for c in chunks]
                replace_chunks(cur, document_id, chunks, embeddings, chunk_hashes)
                conn.commit()

                report.pages_indexed += 1
                report.chunks_written += len(chunks)
            progress.advance(task)

        # Prune against the catalog (not the fetched set, so a transient fetch
        # failure never deletes a page) and only on a full run: `--limit` sees a
        # prefix of the corpus, not all of it.
        if limit is None and urls:
            with conn.cursor() as cur:
                report.pages_pruned = prune_documents(cur, urls)
            conn.commit()

    console.print(
        f"[green]Done[/] — indexed {report.pages_indexed}, "
        f"skipped {report.pages_skipped} unchanged, "
        f"pruned {report.pages_pruned} removed from the site, "
        f"{report.chunks_written} chunks written."
    )
    return report

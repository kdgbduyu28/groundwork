"""Groundwork command-line interface.

Thin Typer wrapper. Each subcommand is implemented in its own module as the
corresponding phase lands; this file only wires them up and validates config.
"""

from __future__ import annotations

import typer
from rich.console import Console

from groundwork.config import get_settings

app = typer.Typer(
    name="groundwork",
    help="A self-correcting, citation-verified RAG agent over the LangGraph docs.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

_PENDING = "[yellow]not implemented yet[/] — lands in {phase}."


@app.command()
def doctor() -> None:
    """Check that config and the database are reachable."""
    import psycopg

    settings = get_settings()
    ok = True

    if settings.anthropic_api_key:
        console.print("[green]✓[/] ANTHROPIC_API_KEY is set")
    else:
        console.print("[red]✗[/] ANTHROPIC_API_KEY is missing (set it in .env)")
        ok = False

    try:
        with (
            psycopg.connect(settings.database_url, connect_timeout=5) as conn,
            conn.cursor() as cur,
        ):
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            row = cur.fetchone()
            if row:
                console.print(f"[green]✓[/] database reachable, pgvector {row[0]}")
            else:
                console.print("[red]✗[/] connected, but pgvector extension is missing")
                ok = False
            cur.execute("SELECT count(*) FROM chunks")
            count_row = cur.fetchone()
            console.print(f"    chunks indexed: {count_row[0] if count_row else 0}")
    except Exception as exc:  # doctor reports failures, never raises
        console.print(f"[red]✗[/] database unreachable: {exc}")
        console.print("    run [bold]make init[/] (first time) or [bold]make up[/]")
        ok = False

    raise typer.Exit(code=0 if ok else 1)


@app.command()
def ingest(
    limit: int | None = typer.Option(None, help="Ingest only the first N pages (for testing)."),
    force: bool = typer.Option(False, help="Re-embed even pages whose content is unchanged."),
) -> None:
    """Fetch the docs corpus, chunk, embed, and index into pgvector."""
    from groundwork.ingest.pipeline import run_ingest

    run_ingest(get_settings(), console, limit=limit, force=force)


@app.command()
def search(
    query: str,
    limit: int | None = typer.Option(None, help="Override rerank_top_k for this run."),
) -> None:
    """Run hybrid retrieval against the index and print the ranked chunks."""
    from groundwork.ingest.store import connect
    from groundwork.retrieval import HybridRetriever

    settings = get_settings()
    retriever = HybridRetriever(settings)
    with (
        console.status("[bold]retrieving[/] (loading models on first run)…"),
        connect(settings.database_url) as conn,
    ):
        result = retriever.retrieve(conn, [query])

    chunks = result.chunks if limit is None else result.chunks[:limit]
    arms = f"dense={result.dense_count} lexical={result.lexical_count}"
    rerank = "cross-encoder" if result.reranked else "RRF only"
    console.print(f"[dim]{arms} → fused {result.fused_count} → {rerank} → top {len(chunks)}[/]\n")

    if not chunks:
        console.print("[yellow]No chunks matched.[/] Is the corpus ingested? (make ingest)")
        raise typer.Exit(1)

    for i, chunk in enumerate(chunks, start=1):
        trail = " > ".join(chunk.heading_path) or chunk.title
        snippet = " ".join(chunk.content.split())[:200]
        console.print(f"[bold cyan]{i}.[/] [bold]{chunk.title}[/] — {trail}")
        console.print(f"   [dim]score {chunk.score:.4f}[/]  [blue]{chunk.citation_url}[/]")
        console.print(f"   [dim]{snippet}…[/]\n")


def _run_turn(graph: object, question: str, thread: str) -> None:
    """Run one agent turn on the given thread and print the answer + sources."""
    from groundwork.agent import initial_state

    config = {"configurable": {"thread_id": thread}}
    inputs = initial_state(question)

    trace: list[str] = []
    with console.status("[bold]thinking[/] (loading models on first run)…"):
        for update in graph.stream(inputs, config, stream_mode="updates"):  # type: ignore[attr-defined]
            trace.extend(update.keys())
    state = graph.get_state(config).values  # type: ignore[attr-defined]

    console.print(f"[dim]{state.get('route')} · {' → '.join(trace)}[/]\n")
    console.print(state.get("answer") or "[yellow](no answer)[/]")

    chunks = state.get("chunks") or []
    if state.get("route") == "retrieve" and chunks:
        console.print("\n[bold]Sources[/]")
        for i, s in enumerate(chunks, start=1):
            console.print(f"  [cyan][{i}][/] [blue]{s['citation_url']}[/]")
    console.print()


@app.command()
def ask(
    query: str | None = typer.Argument(None, help="A question. Omit for an interactive session."),
    thread: str = typer.Option("cli", help="Conversation id — reuse it to continue a chat."),
) -> None:
    """Drive the agent from the CLI. Multi-turn, persisted per `--thread`."""
    import os

    from langgraph.checkpoint.postgres import PostgresSaver

    from groundwork.agent import build_agent

    settings = get_settings()
    if not (settings.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")):
        console.print("[red]✗[/] ANTHROPIC_API_KEY is not set — the agent needs it to call Claude.")
        raise typer.Exit(1)

    with PostgresSaver.from_conn_string(settings.database_url) as checkpointer:
        checkpointer.setup()  # idempotent; creates the checkpoint tables if absent
        graph = build_agent(settings, checkpointer)

        if query is not None:
            _run_turn(graph, query, thread)
            return

        console.print("Ask about the LangGraph docs. [dim]Ctrl-D or 'exit' to quit.[/]")
        while True:
            try:
                q = console.input("[bold cyan]you>[/] ").strip()
            except EOFError:
                break
            if q.lower() in {"exit", "quit"}:
                break
            if q:
                _run_turn(graph, q, thread)


@app.command()
def eval(ablation: bool = typer.Option(False, help="Run the full ablation sweep.")) -> None:
    """Run the golden-set evaluation."""
    console.print(_PENDING.format(phase="Phase 6"))
    raise typer.Exit(1)


if __name__ == "__main__":
    app()

"""Groundwork command-line interface.

Thin Typer wrapper. Each subcommand is implemented in its own module; this
file only wires them up and validates config.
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

    console.print(f"[dim]{state.get('route')} · {' → '.join(trace)}[/]")
    if state.get("route") == "retrieve" and state.get("question") != question:
        console.print(f"[dim]searched as: {state.get('question')}[/]")
    console.print()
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
def eval(
    ablation: bool = typer.Option(False, help="Run every row of the ablation ladder."),
    retrieval_only: bool = typer.Option(
        False, "--retrieval-only", help="Skip the LLM rows: free, no API key needed."
    ),
    limit: int | None = typer.Option(None, help="Evaluate only the first N golden items."),
    workers: int = typer.Option(4, help="Concurrent questions for agent rows."),
    write_readme: bool = typer.Option(False, help="Update the README's ablation table."),
    check_labels: bool = typer.Option(
        False, "--check-labels", help="Re-verify golden labels against the live docs, then exit."
    ),
) -> None:
    """Score the golden set: retrieval hit@k/MRR, and for agent rows faithfulness + cost.

    Default is one row, the full agent. `--ablation` runs the whole ladder
    (dense → +lexical → +rerank → +query rewriting → +CRAG) and prints the
    README table; `--retrieval-only` limits either to the no-LLM rows.
    """
    import os

    from groundwork.evals import report, runner
    from groundwork.evals.dataset import check_labels as verify_labels
    from groundwork.evals.dataset import load_golden

    settings = get_settings()
    items = load_golden()
    if limit is not None:
        items = items[:limit]

    if check_labels:
        problems = verify_labels(items, settings)
        for p in problems:
            console.print(f"[red]✗[/] {p}")
        console.print(f"{len(items)} items checked, {len(problems)} problem(s).")
        raise typer.Exit(1 if problems else 0)

    if ablation:
        configs = runner.ABLATION
    else:
        configs = [runner.RETRIEVAL_DEFAULT if retrieval_only else runner.DEFAULT]
    if retrieval_only:
        configs = [c for c in configs if not c.agent]
    if any(c.agent for c in configs) and not (
        settings.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")
    ):
        console.print("[red]✗[/] agent rows need ANTHROPIC_API_KEY (or pass --retrieval-only).")
        raise typer.Exit(1)

    evaluator = runner.Evaluator(settings)
    results = []
    for config in configs:
        n = sum(1 for i in items if config.agent or i.route == "retrieve")
        with console.status(f"[bold]{config.name}[/] — 0/{n}") as status:
            done = 0

            def tick(_: runner.ItemResult, name: str = config.name, total: int = n) -> None:
                nonlocal done
                done += 1
                status.update(f"[bold]{name}[/] — {done}/{total}")

            result = evaluator.run(config, items, workers=workers, on_item=tick)
        results.append(result)
        errors = [i for i in result.items if i.error]
        console.print(
            f"[green]✓[/] {config.name}" + (f" ([red]{len(errors)} errors[/])" if errors else "")
        )
        for i in errors[:3]:
            console.print(f"    [dim]{i.id}: {i.error}[/]")

    table = report.markdown_table(results)
    note = report.footnote(results, len(items))
    console.print()
    console.print(table)
    console.print(f"[dim]{note}[/]")
    path = report.write_json(results, settings)
    console.print(f"\n[dim]per-question results: {path}[/]")
    if write_readme:
        if report.update_readme(table, note):
            console.print("[green]✓[/] README table updated")
        else:
            console.print("[yellow]README has no ablation markers; table not written[/]")


if __name__ == "__main__":
    app()

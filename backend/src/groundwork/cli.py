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
def ingest() -> None:
    """Fetch the docs corpus, chunk, embed, and index into pgvector."""
    console.print(_PENDING.format(phase="Phase 1"))
    raise typer.Exit(1)


@app.command()
def search(query: str) -> None:
    """Run hybrid retrieval against the index and print the ranked chunks."""
    console.print(_PENDING.format(phase="Phase 2"))
    raise typer.Exit(1)


@app.command()
def ask(query: str) -> None:
    """Drive the agent from the CLI (multi-turn)."""
    console.print(_PENDING.format(phase="Phase 3"))
    raise typer.Exit(1)


@app.command()
def eval(ablation: bool = typer.Option(False, help="Run the full ablation sweep.")) -> None:
    """Run the golden-set evaluation."""
    console.print(_PENDING.format(phase="Phase 6"))
    raise typer.Exit(1)


if __name__ == "__main__":
    app()

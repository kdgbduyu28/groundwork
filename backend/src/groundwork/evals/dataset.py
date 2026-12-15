"""Load the golden set, and re-check its labels against the live docs."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

from groundwork.config import Settings
from groundwork.ingest.fetch import fetch_all

GOLDEN_PATH = Path(__file__).resolve().parents[3] / "evals" / "golden.yaml"


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    route: Literal["retrieve", "direct", "refuse"] = "retrieve"
    relevant: frozenset[str] = field(default_factory=frozenset)
    evidence: str = ""


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenItem]:
    raw = yaml.safe_load(path.read_text())["items"]
    items = [
        GoldenItem(
            id=r["id"],
            question=r["question"],
            route=r.get("route", "retrieve"),
            relevant=frozenset(r.get("relevant", [])),
            evidence=r.get("evidence", ""),
        )
        for r in raw
    ]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("golden set has duplicate ids")
    for item in items:
        if item.route == "retrieve" and not (item.relevant and item.evidence):
            raise ValueError(f"{item.id}: retrieve items need `relevant` and `evidence`")
    return items


def check_labels(items: list[GoldenItem], settings: Settings) -> list[str]:
    """Fetch every labeled page; report pages that are gone or evidence that moved."""
    pages = sorted({p for item in items for p in item.relevant})
    urls = [settings.corpus_url_prefix + p for p in pages]
    docs = asyncio.run(fetch_all(urls, settings.ingest_concurrency))
    text = {d.url.removeprefix(settings.corpus_url_prefix): d.markdown for d in docs}
    problems = [f"page missing: {p}" for p in pages if p not in text]
    for item in items:
        if item.route != "retrieve":
            continue
        if not any(item.evidence in text.get(p, "") for p in item.relevant):
            problems.append(f"{item.id}: evidence {item.evidence!r} not found on its pages")
    return problems

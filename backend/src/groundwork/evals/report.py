"""Render results: a markdown table, a JSON report, and the README's table."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from groundwork.config import Settings
from groundwork.evals.runner import ConfigResult

REPORTS_DIR = Path(__file__).resolve().parents[3] / "evals" / "reports"
README = Path(__file__).resolve().parents[4] / "README.md"
_MARKERS = re.compile(r"(<!-- ablation:start -->\n).*?(\n<!-- ablation:end -->)", re.DOTALL)


def _fmt(value: Any, spec: str = ".3f") -> str:
    return "—" if value is None else format(value, spec)


def markdown_table(results: list[ConfigResult]) -> str:
    k = results[0].k if results else 8
    lines = [
        f"| Config | hit@{k} | MRR | faithfulness | verified | $/question |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        s = r.summary()
        lines.append(
            f"| {s['config']} | {_fmt(s['hit_at_k'])} | {_fmt(s['mrr'])} "
            f"| {_fmt(s.get('faithfulness'))} | {_fmt(s.get('verified_rate'))} "
            f"| {_fmt(s.get('cost_per_question'), '.4f')} |"
        )
    return "\n".join(lines)


def footnote(results: list[ConfigResult], n_items: int) -> str:
    agent = [r.summary() for r in results if r.config.agent]
    parts = [f"{n_items} golden questions, {datetime.now(UTC):%Y-%m-%d}."]
    if agent:
        full = agent[-1]
        parts.append(
            f"Triage routed {_fmt(full.get('triage_accuracy'), '.0%')} of messages correctly; "
            f"the CRAG loop retried on {_fmt(full.get('retry_rate'), '.0%')} of questions."
        )
    return " ".join(parts)


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_json(results: list[ConfigResult], settings: Settings) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = REPORTS_DIR / f"eval-{stamp}.json"
    payload = {
        "timestamp": stamp,
        "git": _git_sha(),
        "models": {
            node: getattr(settings, f"{node}_model")
            for node in ("triage", "expand", "grade", "generate", "verify", "judge")
        },
        "configs": [
            {"summary": r.summary(), "items": [asdict(i) for i in r.items]} for r in results
        ],
    }
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def update_readme(table: str, note: str, readme: Path = README) -> bool:
    """Replace the table between the README's ablation markers. False if absent."""
    text = readme.read_text()
    if not _MARKERS.search(text):
        return False
    body = f"{table}\n\n<sub>{note}</sub>"
    readme.write_text(_MARKERS.sub(lambda m: f"{m.group(1)}{body}{m.group(2)}", text))
    return True

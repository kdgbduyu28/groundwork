"""The eval harness's own logic: metrics, the golden set's shape, reporting.

The numbers in the README are only as good as this code, so the arithmetic is
pinned here. (Whether the *labels* still match the docs is a network check:
`groundwork eval --check-labels`.)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from groundwork.evals.dataset import load_golden
from groundwork.evals.metrics import cost_usd, first_hit_rank, hit_at_k, mrr, page_of
from groundwork.evals.report import markdown_table, update_readme
from groundwork.evals.runner import ABLATION, ConfigResult, EvalConfig, ItemResult

PREFIX = "https://docs.langchain.com/oss/python/"


def test_page_of_strips_prefix_and_anchor() -> None:
    assert page_of(PREFIX + "langgraph/persistence#quickstart", PREFIX) == "langgraph/persistence"


def test_first_hit_rank() -> None:
    pages = ["a", "b", "c", "b"]
    assert first_hit_rank(pages, {"b"}) == 2
    assert first_hit_rank(pages, {"z"}) is None


def test_hit_at_k_and_mrr() -> None:
    ranks = [1, 3, None, 10]
    assert hit_at_k(ranks, 8) == 0.5  # 1 and 3 are within 8
    assert mrr(ranks) == pytest.approx((1 + 1 / 3 + 0 + 1 / 10) / 4)
    assert hit_at_k([], 8) == 0.0 and mrr([]) == 0.0


def test_cost_uses_per_model_prices() -> None:
    usage = {
        "claude-opus-5-5": {"input_tokens": 1_000_000, "output_tokens": 100_000},
        "claude-haiku-4-5": {"input_tokens": 1_000_000, "output_tokens": 0},
    }
    assert cost_usd(usage) == pytest.approx(4.0 + 2.0 + 1.0)


def test_golden_set_is_well_formed() -> None:
    items = load_golden()
    retrieve = [i for i in items if i.route == "retrieve"]
    assert len(retrieve) >= 40
    assert {i.route for i in items} == {"retrieve", "direct", "refuse"}
    for item in retrieve:
        assert all(not p.startswith(("/", "http")) for p in item.relevant), item.id


def test_ablation_ladder_adds_one_thing_per_row() -> None:
    names = [c.name for c in ABLATION]
    assert names[0] == "dense only"
    assert [c.agent for c in ABLATION] == [False, False, False, True, True]
    assert ABLATION[-1].overrides == {}  # the last row is the shipped config


def _result(agent: bool) -> ConfigResult:
    hit = ItemResult("q1", "retrieve", route="retrieve", rank=1, verified=True, faithfulness=1.0)
    miss = ItemResult("q2", "retrieve", route="retrieve", verified=False, faithfulness=0.5)
    hit.cost, miss.cost, miss.retrieval_attempts = 0.02, 0.04, 2
    items = [hit, miss, ItemResult("hi", "direct", route="direct")]
    return ConfigResult(EvalConfig("cfg", {}, agent=agent), 8, items)


def test_summary_scores_only_retrieve_items() -> None:
    s = _result(agent=True).summary()
    assert s["n"] == 2
    assert s["hit_at_k"] == 0.5
    assert s["mrr"] == 0.5
    assert s["faithfulness"] == 0.75
    assert s["verified_rate"] == 0.5
    assert s["triage_accuracy"] == 1.0
    assert s["retry_rate"] == 0.5
    assert s["cost_per_question"] == pytest.approx(0.02)


def test_retrieval_only_rows_have_no_llm_columns() -> None:
    table = markdown_table([_result(agent=False)])
    assert table.splitlines()[0].startswith("| Config | hit@8 | MRR |")
    assert "| cfg | 0.500 | 0.500 | — | — | — |" in table


def test_update_readme_replaces_between_markers(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- ablation:start -->\nold\n<!-- ablation:end -->\noutro\n")
    assert update_readme("| new |", "note", readme)
    text = readme.read_text()
    assert "old" not in text and "| new |" in text and text.endswith("outro\n")

    bare = tmp_path / "BARE.md"
    bare.write_text("no markers")
    assert not update_readme("| new |", "note", bare)

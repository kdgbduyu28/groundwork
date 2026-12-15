"""Tests for the agent's routing — the CRAG retry and regeneration cycles.

These are the branches that keep the graph's loops bounded, so they're worth
testing without spinning up an LLM. Routing functions read only state (and
`deps.settings` for the two cycle bounds), so a namespace stand-in for `deps`
is enough."""

from __future__ import annotations

from types import SimpleNamespace

from langgraph.graph import END

from groundwork.agent.nodes import route_after_grade, route_after_triage, route_after_verify
from groundwork.config import Settings


def _deps(**overrides: object) -> SimpleNamespace:
    return SimpleNamespace(settings=Settings(anthropic_api_key="test", **overrides))


def test_triage_routes_retrieve_straight_to_search() -> None:
    # triage writes the first query set itself; expand is only the CRAG retry.
    assert route_after_triage({"route": "retrieve"}) == "retrieve"  # type: ignore[arg-type]


def test_triage_short_circuits_direct_and_refuse() -> None:
    assert route_after_triage({"route": "direct"}) == END  # type: ignore[arg-type]
    assert route_after_triage({"route": "refuse"}) == END  # type: ignore[arg-type]


def test_grade_sufficient_goes_to_generate() -> None:
    state = {"grade_sufficient": True, "retrieval_attempts": 1}
    assert route_after_grade(state, deps=_deps()) == "generate"  # type: ignore[arg-type]


def test_grade_insufficient_retries_while_budget_remains() -> None:
    # max_retrieval_attempts defaults to 2: after attempt 1, retry is allowed.
    state = {"grade_sufficient": False, "retrieval_attempts": 1}
    assert route_after_grade(state, deps=_deps()) == "expand"  # type: ignore[arg-type]


def test_grade_insufficient_gives_up_when_exhausted() -> None:
    state = {"grade_sufficient": False, "retrieval_attempts": 2}  # == max
    assert route_after_grade(state, deps=_deps()) == "generate"  # type: ignore[arg-type]


def test_grade_never_retries_when_crag_disabled() -> None:
    state = {"grade_sufficient": False, "retrieval_attempts": 1}
    assert route_after_grade(state, deps=_deps(use_crag_loop=False)) == "generate"  # type: ignore[arg-type]


def test_verify_supported_finalizes() -> None:
    state = {"verify_supported": True, "generations": 1}
    assert route_after_verify(state, deps=_deps()) == "finalize"  # type: ignore[arg-type]


def test_verify_unsupported_regenerates_once() -> None:
    # max_regenerations defaults to 1: after the first draft (generations=1) a
    # single regeneration is allowed, but not after the second.
    assert (
        route_after_verify(  # type: ignore[arg-type]
            {"verify_supported": False, "generations": 1}, deps=_deps()
        )
        == "generate"
    )
    assert (
        route_after_verify(  # type: ignore[arg-type]
            {"verify_supported": False, "generations": 2}, deps=_deps()
        )
        == "finalize"
    )

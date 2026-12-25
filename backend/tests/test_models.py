"""What each node actually sends to the Claude API — checked offline.

These pin the request shape, which is where a model upgrade breaks: Opus 5.5
rejects a forced tool call (so structured output must use `output_config.format`),
always thinks (so decision nodes need `max_tokens` headroom), and is tuned with
`effort`. Built from langchain's own payload builder; nothing is sent.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from groundwork.agent.models import build_models
from groundwork.config import Settings

MESSAGES = [
    SystemMessage("system"),
    HumanMessage("q1"),
    AIMessage("a1", response_metadata={"citations": [{"title": "t"}], "verified": True}),
    HumanMessage("q2"),
]


def _payload(runnable: Any) -> dict[str, Any]:
    # Structured-output runnables are `bound_llm | parser`; generate is a bare model.
    llm = runnable.first if hasattr(runnable, "first") else runnable
    if hasattr(llm, "bound"):
        return llm.bound._get_request_payload(MESSAGES, **llm.kwargs)  # type: ignore[no-any-return]
    return llm._get_request_payload(MESSAGES)  # type: ignore[no-any-return]


def test_decision_nodes_use_native_structured_output_not_forced_tools() -> None:
    models = build_models(Settings(anthropic_api_key="test"))
    for node in ("triage", "expand", "grade", "verify"):
        p = _payload(models[node])
        assert p["model"] == "claude-opus-5-5"
        assert "tool_choice" not in p and "tools" not in p, node
        assert p["output_config"]["format"]["type"] == "json_schema", node
        assert p["max_tokens"] >= 4096, node  # thinking needs headroom


def test_effort_is_set_per_node() -> None:
    models = build_models(Settings(anthropic_api_key="test", grade_effort="high"))
    assert _payload(models["triage"])["output_config"]["effort"] == "low"
    assert _payload(models["grade"])["output_config"]["effort"] == "high"
    assert _payload(models["generate"])["output_config"]["effort"] == "medium"


def test_generate_streams_summarized_thinking() -> None:
    p = _payload(build_models(Settings(anthropic_api_key="test"))["generate"])
    assert p["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert "format" not in p.get("output_config", {})


def test_refusal_fallback_is_on_by_default_and_switchable() -> None:
    p = _payload(build_models(Settings(anthropic_api_key="test"))["generate"])
    assert p["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in p["betas"]

    off = _payload(
        build_models(Settings(anthropic_api_key="test", use_refusal_fallback=False))["generate"]
    )
    assert "fallbacks" not in off and "betas" not in off


def test_haiku_gets_no_effort_or_fallback() -> None:
    p = _payload(
        build_models(Settings(anthropic_api_key="test", triage_model="claude-haiku-4-5"))["triage"]
    )
    assert p["model"] == "claude-haiku-4-5"
    assert "effort" not in p.get("output_config", {})
    assert "fallbacks" not in p


def test_stored_answer_metadata_never_reaches_the_model() -> None:
    p = _payload(build_models(Settings(anthropic_api_key="test"))["generate"])
    assert p["messages"][1] == {"role": "assistant", "content": "a1"}


def test_timeout_is_only_set_when_asked_for() -> None:
    settings = Settings(anthropic_api_key="test")
    assert build_models(settings)["generate"].default_request_timeout is None
    assert build_models(settings, timeout=30)["generate"].default_request_timeout == 30

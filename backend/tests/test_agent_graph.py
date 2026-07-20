"""The graph must compile with all nodes and edges wired — no API key or DB
needed. This catches a mis-named edge target or a bad node reference, which is
otherwise only discovered at runtime."""

from __future__ import annotations

from groundwork.agent import build_agent
from groundwork.config import Settings


def test_graph_compiles_with_all_nodes() -> None:
    settings = Settings(anthropic_api_key="test")
    graph = build_agent(settings)  # no checkpointer needed to compile

    nodes = set(graph.get_graph().nodes)
    for name in ("triage", "expand", "retrieve", "grade", "generate", "verify", "finalize"):
        assert name in nodes

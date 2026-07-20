"""Per-node Claude models and the structured schemas they emit.

Every node that makes a *decision* (triage, expand, grade, verify) uses
`with_structured_output`, so the model returns a validated object rather than
prose we'd have to parse. Only `generate` produces free text — and it's the one
node that runs with adaptive thinking, since drafting a grounded, cited answer
is the reasoning-heavy step.

Model IDs are pinned per node in `config.py` (triage/grade default to the cheap
tier for eval sweeps). Sampling parameters (`temperature` etc.) are deliberately
never set: Opus 4.8 rejects them.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field

from groundwork.config import Settings

# Decision tokens are tiny; drafting needs room, and with adaptive thinking on,
# `generate` must leave headroom for thinking tokens under the max.
_DECISION_MAX_TOKENS = 1024
_GENERATE_MAX_TOKENS = 8000


class TriageDecision(BaseModel):
    """How to handle the user's message."""

    route: Literal["retrieve", "direct", "refuse"] = Field(
        description="retrieve = needs docs; direct = answerable without docs; refuse = out of scope"
    )
    response: str = Field(
        default="",
        description="A short reply for direct/refuse. Empty when route is retrieve.",
    )


class ExpandedQueries(BaseModel):
    """Alternative search queries (the original is added by the caller)."""

    queries: list[str] = Field(description="Rewritten queries, not including the original.")


class GradeDecision(BaseModel):
    """Whether the retrieved context can answer the question."""

    sufficient: bool
    feedback: str = Field(
        default="",
        description="When insufficient, what is missing — used to steer a retry.",
    )


class VerifyResult(BaseModel):
    """Whether the draft answer is grounded in its cited chunks."""

    supported: bool
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Claims not backed by the chunk they cite, or uncited facts.",
    )


def _chat(
    settings: Settings, model_id: str, max_tokens: int, thinking: bool = False
) -> ChatAnthropic:
    kwargs: dict[str, Any] = {"model": model_id, "max_tokens": max_tokens}
    if settings.anthropic_api_key:
        kwargs["api_key"] = settings.anthropic_api_key
    if thinking:
        kwargs["thinking"] = {"type": "adaptive"}
    return ChatAnthropic(**kwargs)


def build_models(settings: Settings) -> dict[str, Any]:
    """Construct the runnable for each node, keyed by node name.

    The decision nodes return validated pydantic objects; `generate` returns a
    raw message whose text the node extracts.
    """
    return {
        "triage": _chat(
            settings, settings.triage_model, _DECISION_MAX_TOKENS
        ).with_structured_output(TriageDecision),
        "expand": _chat(
            settings, settings.expand_model, _DECISION_MAX_TOKENS
        ).with_structured_output(ExpandedQueries),
        "grade": _chat(settings, settings.grade_model, _DECISION_MAX_TOKENS).with_structured_output(
            GradeDecision
        ),
        "generate": _chat(settings, settings.generate_model, _GENERATE_MAX_TOKENS, thinking=True),
        "verify": _chat(
            settings, settings.verify_model, _DECISION_MAX_TOKENS
        ).with_structured_output(VerifyResult),
    }

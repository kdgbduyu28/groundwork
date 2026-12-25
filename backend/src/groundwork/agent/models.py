"""Per-node Claude models and the structured schemas they emit.

Every node that makes a *decision* (triage, expand, grade, verify) gets a
validated pydantic object back rather than prose we'd have to parse. That uses
native structured outputs (`output_config.format`, langchain's
``method="json_schema"``), not the older forced-tool-call trick: Opus 5.5 always
thinks, and forced ``tool_choice`` is rejected for it.

Model IDs and effort are set per node in `config.py`. Effort is the cost/depth
dial — thinking can't be switched off on Opus 5.5, so the cheap classification
nodes run at ``low``. Sampling parameters (`temperature` etc.) are deliberately
never set: current models reject them.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field

from groundwork.config import Effort, Settings

# Thinking tokens count against max_tokens, so even one-line decisions need
# headroom or a long think truncates the JSON.
_DECISION_MAX_TOKENS = 4096
_VERIFY_MAX_TOKENS = 8192
_GENERATE_MAX_TOKENS = 16000

# Server-side refusal fallback: `"default"` routes by refusal category, so there
# is no fallback model list to maintain. Haiku 4.5 doesn't support it.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class TriageDecision(BaseModel):
    """How to handle the user's message, and — if it needs docs — what to search."""

    route: Literal["retrieve", "direct", "refuse"] = Field(
        description="retrieve = needs docs; direct = answerable without docs; refuse = out of scope"
    )
    response: str = Field(
        default="",
        description="A short reply for direct/refuse. Empty when route is retrieve.",
    )
    standalone_question: str = Field(
        default="",
        description=(
            "For retrieve: the latest message rewritten to be self-contained, with "
            "pronouns and references to earlier turns resolved. Empty otherwise."
        ),
    )
    queries: list[str] = Field(
        default_factory=list,
        description="For retrieve: alternative search queries. Empty otherwise.",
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


def chat_model(
    settings: Settings,
    model_id: str,
    effort: Effort,
    max_tokens: int,
    *,
    show_thinking: bool = False,
    timeout: float | None = None,
) -> ChatAnthropic:
    """A ChatAnthropic configured for one node."""
    kwargs: dict[str, Any] = {"model": model_id, "max_tokens": max_tokens}
    if settings.anthropic_api_key:
        kwargs["api_key"] = settings.anthropic_api_key
    if timeout is not None:
        kwargs["timeout"] = timeout
    if not model_id.startswith("claude-haiku"):
        kwargs["effort"] = effort
        if show_thinking:
            # Opus 5.5 thinks either way; "summarized" returns a readable digest
            # of it (the default, "omitted", streams empty thinking blocks) so the
            # UI has something to show during the pause before the answer.
            kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
        if settings.use_refusal_fallback:
            kwargs["betas"] = [_FALLBACK_BETA]
            kwargs["model_kwargs"] = {"fallbacks": "default"}
    return ChatAnthropic(**kwargs)


def build_models(settings: Settings, *, timeout: float | None = None) -> dict[str, Any]:
    """Construct the runnable for each node, keyed by node name.

    The decision nodes return validated pydantic objects; `generate` returns a
    raw message whose text the node extracts. `timeout` (seconds without a byte
    from the API) is for the web server; evals keep the SDK's default.
    """
    s = settings

    def decide(model: str, effort: Effort, schema: type[BaseModel], max_tokens: int) -> Any:
        return chat_model(s, model, effort, max_tokens, timeout=timeout).with_structured_output(
            schema, method="json_schema"
        )

    return {
        "triage": decide(s.triage_model, s.triage_effort, TriageDecision, _DECISION_MAX_TOKENS),
        "expand": decide(s.expand_model, s.expand_effort, ExpandedQueries, _DECISION_MAX_TOKENS),
        "grade": decide(s.grade_model, s.grade_effort, GradeDecision, _DECISION_MAX_TOKENS),
        "generate": chat_model(
            s,
            s.generate_model,
            s.generate_effort,
            _GENERATE_MAX_TOKENS,
            show_thinking=True,
            timeout=timeout,
        ),
        "verify": decide(s.verify_model, s.verify_effort, VerifyResult, _VERIFY_MAX_TOKENS),
    }

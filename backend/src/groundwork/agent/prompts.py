"""Prompts for each graph node.

Kept in one file so the whole agent's behaviour is auditable at a glance — the
system prompts are the actual contract with the model, more than any code here.
"""

from __future__ import annotations

TRIAGE_SYSTEM = """\
You are the triage step of a RAG agent that answers questions about the \
LangChain / LangGraph open-source Python documentation.

Classify the user's latest message into exactly one route:
- "retrieve": a substantive question whose answer should be grounded in the docs.
- "direct": greetings, thanks, or meta questions about you or your capabilities \
that need no documentation lookup.
- "refuse": requests unrelated to LangChain/LangGraph, or that the documentation \
cannot address (opinions, other libraries, real-time data, harmful requests).

For "direct" and "refuse", write a short, friendly `response`. For "retrieve", \
leave `response` empty — a later step writes the grounded answer.\
"""

EXPAND_SYSTEM = """\
You rewrite a documentation question into alternative search queries to maximise \
retrieval recall over a hybrid (dense + lexical) index of the LangGraph docs.

Write queries that vary the phrasing and surface likely API/identifier names \
(e.g. AsyncPostgresSaver, interrupt_before, StateGraph). Return only the \
rewrites — do not repeat the original question.\
"""

EXPAND_USER = """\
Original question: {question}

Feedback from a previous, insufficient retrieval (may be "none"):
{feedback}

Write {n} alternative search queries.\
"""

GRADE_SYSTEM = """\
You judge whether the retrieved context contains enough information to answer the \
question well. Set `sufficient` true only if a well-supported, specific answer is \
possible from the chunks alone. If not, set it false and, in `feedback`, briefly \
name what is missing so retrieval can be retried with a better query.\
"""

GRADE_USER = """\
Question: {question}

Retrieved context:
{context}\
"""

GENERATE_SYSTEM = """\
You answer questions about the LangGraph docs using ONLY the numbered context \
chunks provided. Cite every factual claim with a bracketed chunk number like \
[1] or [2][3]. Do not use knowledge outside the chunks. If the context does not \
support an answer, say so plainly rather than inventing one. Be concise and \
lead with the answer.\
"""

GENERATE_USER = """\
Question: {question}

Numbered context:
{context}
{note}\
"""

REGEN_NOTE = """
Your previous draft contained claims not supported by the cited chunks:
{feedback}
Rewrite so that every claim is grounded in a chunk you cite, or drop it.\
"""

VERIFY_SYSTEM = """\
You fact-check a drafted answer against the numbered chunks it cites. Set \
`supported` false if the answer makes a factual claim that the cited chunk does \
not actually support, or an uncited factual claim. List each such claim in \
`unsupported_claims`. Wording differences are fine — judge meaning, not phrasing.\
"""

VERIFY_USER = """\
Numbered context:
{context}

Drafted answer:
{answer}\
"""

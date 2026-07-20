"""Header-aware markdown chunking.

Docs pages are structured by headings, so we chunk along that structure rather
than by a blind character window: each chunk carries the heading trail it came
from (`heading_path`), which we prepend to the embedded text so a chunk knows
its own context and which we use to deep-link citations back to the source.

Two things that a naive splitter gets wrong and this one handles:

* **Fenced code.** A ``# comment`` or ``#!/usr/bin/env`` line inside a ```` ```python ````
  block is not a heading. Heading detection is suspended inside fences.
* **Section size.** A section longer than the target is split into overlapping
  pieces; short sibling sections are packed together up to the target so we
  don't emit a chunk per two-line subsection.

Token counts are approximate (~4 chars/token). The embedding model enforces the
true 512-token ceiling by truncation; this estimate only needs to keep chunks
in the right ballpark.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_SLUG_STRIP_RE = re.compile(r"[^a-z0-9_]+")

HeadingPath = tuple[str, ...]


@dataclass(frozen=True)
class Chunk:
    """One embeddable unit of a page."""

    chunk_index: int
    content: str
    heading_path: list[str]
    anchor: str | None
    token_count: int


def estimate_tokens(text: str) -> int:
    """Rough token count. See module docstring on why approximate is fine."""
    return max(1, len(text) // 4)


def slugify(text: str) -> str:
    """Lowercase hyphen slug, matching the anchor style docs.langchain.com uses."""
    return _SLUG_STRIP_RE.sub("-", text.lower()).strip("-")


def strip_boilerplate(markdown: str) -> str:
    """Drop everything before the page's first H1.

    The .md pages lead with a `> ## Documentation Index ...` blockquote pointing
    at llms.txt; the real content starts at the `# Title` heading.
    """
    lines = markdown.split("\n")
    for i, line in enumerate(lines):
        m = _HEADING_RE.match(line)
        if m and len(m.group(1)) == 1:
            return "\n".join(lines[i:])
    return markdown


@dataclass
class _Section:
    heading_path: HeadingPath
    text: str


def _split_sections(markdown: str) -> list[_Section]:
    """Split a page into sections keyed by their heading trail, fence-aware."""
    stack: list[tuple[int, str]] = []  # (level, heading text)
    sections: list[_Section] = []
    buf: list[str] = []
    path: HeadingPath = ()
    in_fence = False
    fence: str | None = None

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            sections.append(_Section(path, text))

    for line in markdown.split("\n"):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence, fence = True, marker
            elif marker == fence:
                in_fence, fence = False, None
            buf.append(line)
            continue

        heading = None if in_fence else _HEADING_RE.match(line)
        if heading:
            flush()
            level, text = len(heading.group(1)), heading.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, text))
            path = tuple(t for _, t in stack)
            buf = [line]
        else:
            buf.append(line)

    flush()
    return sections


def _split_oversized(text: str, target: int, overlap: int) -> list[str]:
    """Split one long section into <=target pieces, carrying `overlap` tokens over.

    Splits on paragraph boundaries where possible; a single paragraph larger
    than the target (e.g. a big code block) is hard-split by lines.
    """
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    cur: list[str] = []
    cur_tokens = 0

    def carry() -> list[str]:
        # Seed the next piece with the tail of this one, up to `overlap` tokens.
        if not cur:
            return []
        tail = cur[-1]
        return [tail] if estimate_tokens(tail) <= overlap else []

    for para in paragraphs:
        ptokens = estimate_tokens(para)
        if ptokens > target:
            if cur:
                pieces.append("\n\n".join(cur))
                cur, cur_tokens = [], 0
            lines = para.split("\n")
            sub: list[str] = []
            sub_tokens = 0
            for line in lines:
                ltokens = estimate_tokens(line)
                if sub and sub_tokens + ltokens > target:
                    pieces.append("\n".join(sub))
                    sub, sub_tokens = [], 0
                sub.append(line)
                sub_tokens += ltokens
            if sub:
                pieces.append("\n".join(sub))
            continue

        if cur and cur_tokens + ptokens > target:
            pieces.append("\n\n".join(cur))
            cur = carry()
            cur_tokens = sum(estimate_tokens(p) for p in cur)
        cur.append(para)
        cur_tokens += ptokens

    if cur:
        pieces.append("\n\n".join(cur))
    return pieces


def chunk_markdown(markdown: str, target_tokens: int, overlap_tokens: int) -> list[Chunk]:
    """Chunk a page into heading-scoped, roughly `target_tokens`-sized chunks."""
    sections = _split_sections(strip_boilerplate(markdown))

    # Expand oversized sections in place, keeping each piece's heading path.
    pieces: list[_Section] = []
    for sec in sections:
        if estimate_tokens(sec.text) <= target_tokens:
            pieces.append(sec)
        else:
            for sub in _split_oversized(sec.text, target_tokens, overlap_tokens):
                pieces.append(_Section(sec.heading_path, sub))

    # Greedily pack consecutive pieces up to the target, flushing when the top
    # (H1) section changes so a chunk never straddles two top-level topics.
    chunks: list[Chunk] = []
    buf: list[_Section] = []

    def flush() -> None:
        if not buf:
            return
        content = "\n\n".join(p.text for p in buf).strip()
        head = buf[0].heading_path
        anchor = slugify(head[-1]) if head else None
        chunks.append(
            Chunk(
                chunk_index=len(chunks),
                content=content,
                heading_path=list(head),
                anchor=anchor or None,
                token_count=estimate_tokens(content),
            )
        )
        buf.clear()

    buf_tokens = 0
    for piece in pieces:
        ptokens = estimate_tokens(piece.text)
        top_changed = bool(buf) and piece.heading_path[:1] != buf[0].heading_path[:1]
        if buf and (top_changed or buf_tokens + ptokens > target_tokens):
            flush()
            buf_tokens = 0
        buf.append(piece)
        buf_tokens += ptokens
    flush()

    return chunks


def embed_text(chunk: Chunk) -> str:
    """Text handed to the embedder: heading trail prepended to the chunk body.

    Gives a leaf chunk the parent context ("Persistence > Checkpointers") that
    its own text may not repeat, which is what makes retrieval robust to a
    chunk that only makes sense under its heading.
    """
    if not chunk.heading_path:
        return chunk.content
    trail = " > ".join(chunk.heading_path)
    return f"{trail}\n\n{chunk.content}"

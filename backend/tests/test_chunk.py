"""Tests for header-aware chunking — the part of ingest most likely to silently
degrade retrieval if it gets the structure wrong."""

from __future__ import annotations

from groundwork.ingest.chunk import (
    _split_sections,
    chunk_markdown,
    embed_text,
    slugify,
    strip_boilerplate,
)

# A page shaped like the real .md pages: index boilerplate, an H1, nested
# headings, and — the trap — a `# ...` line inside a fenced code block.
SAMPLE = """\
> ## Documentation Index
> Fetch the complete documentation index at: https://docs.langchain.com/llms.txt

# Persistence

Intro paragraph about persistence.

## Checkpointers

Checkpointers persist thread state.

### AsyncPostgresSaver

Use it for production.

```python
# Consider adding a cron job to delete old checkpoints
saver = AsyncPostgresSaver()
```

## Stores

Stores hold cross-thread memory.
"""


def _chunk(md: str, target: int = 512, overlap: int = 64) -> list:
    return chunk_markdown(md, target, overlap)


def test_boilerplate_stripped_to_first_h1() -> None:
    out = strip_boilerplate(SAMPLE)
    assert out.startswith("# Persistence")
    assert "Documentation Index" not in out


def test_code_fence_hash_is_not_a_heading() -> None:
    # The `# Consider adding a cron job` line lives in a python fence and must
    # not open a new section. If it did, we'd get a chunk headed by that comment.
    chunks = _chunk(SAMPLE, target=40, overlap=8)
    for c in chunks:
        assert "Consider adding a cron job" not in c.heading_path


def test_heading_path_nesting() -> None:
    # Structural guarantee lives at the section splitter, before packing.
    sections = _split_sections(strip_boilerplate(SAMPLE))
    paths = [s.heading_path for s in sections]
    assert ("Persistence",) in paths
    assert ("Persistence", "Checkpointers") in paths
    assert ("Persistence", "Checkpointers", "AsyncPostgresSaver") in paths
    assert ("Persistence", "Stores") in paths


def test_anchor_is_slug_of_leaf_heading() -> None:
    # Holds regardless of how sections pack into chunks.
    chunks = _chunk(SAMPLE, target=40, overlap=8)
    for c in chunks:
        if c.heading_path:
            assert c.anchor == slugify(c.heading_path[-1])


def test_small_page_packs_into_one_chunk() -> None:
    # With a generous target the whole small page is a single chunk.
    chunks = _chunk(SAMPLE, target=512, overlap=64)
    assert len(chunks) == 1
    assert chunks[0].heading_path == ["Persistence"]


def test_chunk_indices_are_sequential() -> None:
    chunks = _chunk(SAMPLE, target=40, overlap=8)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_oversized_section_splits_and_stays_near_target() -> None:
    body = "\n\n".join(f"Paragraph number {i} with some filler words here." for i in range(60))
    md = f"# Big\n\n{body}\n"
    target = 60
    chunks = _chunk(md, target=target, overlap=10)
    assert len(chunks) > 1
    # No chunk should be wildly over target (allow slack for paragraph packing).
    assert all(c.token_count <= target * 2 for c in chunks)
    assert all(c.heading_path == ["Big"] for c in chunks)


def test_embed_text_prepends_heading_trail() -> None:
    chunks = _chunk(SAMPLE, target=40, overlap=8)
    leaf = next(c for c in chunks if c.heading_path[-1:] == ["AsyncPostgresSaver"])
    text = embed_text(leaf)
    assert text.startswith("Persistence > Checkpointers > AsyncPostgresSaver")


def test_slugify() -> None:
    assert slugify("AsyncPostgresSaver") == "asyncpostgressaver"
    assert slugify("PostgresSaver: `thread_id` too long") == "postgressaver-thread_id-too-long"
    assert slugify("  Next steps  ") == "next-steps"

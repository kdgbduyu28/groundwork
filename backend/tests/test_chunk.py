"""Tests for header-aware chunking — the part of ingest most likely to silently
degrade retrieval if it gets the structure wrong."""

from __future__ import annotations

from groundwork.ingest.chunk import (
    _split_sections,
    chunk_markdown,
    clean_markdown,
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


# The shape of the real Mintlify .md pages (see docs.langchain.com/oss/python/*.md).
MDX = """\
# Persistence

<a id="checkpoints" />

<a id="threads" />

Intro.

<Tip>
  Checkpointers need a thread_id.
</Tip>

<Accordion title="Example: using Postgres checkpointer">
  <Tabs>
    <Tab title="Async">
      ```python theme={"theme":{"light":"catppuccin-latte","dark":"catppuccin-mocha"}}
      saver = AsyncPostgresSaver()  # [!code highlight]
      conn = connect()  # reused below [!code focus]
      <NotAComponent>
      ```
    </Tab>
  </Tabs>
</Accordion>
"""


def test_clean_markdown_strips_site_markup() -> None:
    out = clean_markdown(MDX)
    assert "catppuccin" not in out
    assert "<a id=" not in out
    assert "<Tip>" not in out and "</Accordion>" not in out and "<Tabs>" not in out
    assert "[!code" not in out
    assert "conn = connect()  # reused below" in out  # the real comment stays
    assert "Checkpointers need a thread_id." in out  # wrapped content survives


def test_clean_markdown_keeps_titles_of_titled_wrappers() -> None:
    out = clean_markdown(MDX)
    assert "**Example: using Postgres checkpointer**" in out
    assert "**Async**" in out


def test_clean_markdown_leaves_code_alone() -> None:
    out = clean_markdown(MDX)
    assert "saver = AsyncPostgresSaver()" in out
    assert "<NotAComponent>" in out  # looks like JSX, but it's inside a fence
    assert "```python" in out


def test_longer_fence_contains_shorter_one() -> None:
    # CommonMark: a ```` fence is only closed by ```` (or longer), so the ```
    # lines inside are code, and the `# not a heading` line is not a heading.
    md = "# Page\n\n````md\n```python\n# not a heading\n```\n````\n\n## Real\n\nText.\n"
    paths = [s.heading_path for s in _split_sections(md)]
    assert ("Page", "not a heading") not in paths
    assert ("Page", "Real") in paths


def test_fence_with_info_string_does_not_close() -> None:
    md = "# P\n\n```\n```python\n# still code\n```\n\n## After\n"
    # The bare ``` opens; "```python" has an info string so it can't close it;
    # the next bare ``` does. So "# still code" stays code.
    paths = [s.heading_path for s in _split_sections(md)]
    assert ("P", "still code") not in paths
    assert ("P", "After") in paths


def test_inline_components_stripped_from_headings_but_not_code() -> None:
    md = '# Page\n\n## <Icon icon="download" size={20} /> Install\n\nUse `<Suspense />` here.\n'
    out = clean_markdown(md)
    assert "## Install" in out
    assert "`<Suspense />`" in out
    paths = [s.heading_path for s in _split_sections(out)]
    assert ("Page", "Install") in paths

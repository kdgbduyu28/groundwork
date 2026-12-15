"""Tests for the pure (offline) halves of catalog and fetch."""

from __future__ import annotations

from groundwork.ingest.catalog import parse_sitemap
from groundwork.ingest.fetch import content_hash, extract_title, make_page

SITEMAP = """\
<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://docs.langchain.com/oss/python/langgraph/persistence</loc></url>
  <url><loc>https://docs.langchain.com/oss/python/concepts/memory</loc></url>
  <url><loc>https://docs.langchain.com/langsmith/observability</loc></url>
  <url><loc>https://docs.langchain.com/api-reference/deployments-v2/get</loc></url>
  <url><loc>https://docs.langchain.com/oss/python/langgraph/persistence</loc></url>
</urlset>
"""

PREFIX = "https://docs.langchain.com/oss/python/"


def test_parse_sitemap_filters_to_prefix() -> None:
    urls = parse_sitemap(SITEMAP, PREFIX)
    assert urls == [
        "https://docs.langchain.com/oss/python/concepts/memory",
        "https://docs.langchain.com/oss/python/langgraph/persistence",
    ]


def test_parse_sitemap_dedupes_and_sorts() -> None:
    urls = parse_sitemap(SITEMAP, PREFIX)
    assert len(urls) == len(set(urls))
    assert urls == sorted(urls)


def test_extract_title_prefers_h1() -> None:
    md = "# Persistence\n\nSome body.\n"
    assert extract_title(md, "https://x/oss/python/langgraph/persistence") == "Persistence"


def test_extract_title_falls_back_to_url_slug() -> None:
    md = "No heading here, just prose.\n"
    title = extract_title(md, "https://docs.langchain.com/oss/python/langgraph/add-memory")
    assert title == "Add Memory"


def test_content_hash_is_stable_and_content_sensitive() -> None:
    assert content_hash("abc") == content_hash("abc")
    assert content_hash("abc") != content_hash("abd")


def test_make_page_strips_and_hashes() -> None:
    page = make_page("https://x/oss/python/langgraph/persistence", "\n\n# Persistence\n\nBody.\n\n")
    assert page.title == "Persistence"
    assert page.markdown == "# Persistence\n\nBody."
    assert page.content_hash == content_hash("# Persistence\n\nBody.")


def test_only_transient_failures_are_retried() -> None:
    import httpx

    from groundwork.ingest.fetch import is_transient

    def status(code: int) -> httpx.HTTPStatusError:
        req = httpx.Request("GET", "https://x")
        return httpx.HTTPStatusError("", request=req, response=httpx.Response(code, request=req))

    assert is_transient(status(503)) and is_transient(status(429))
    assert not is_transient(status(404))  # a missing page won't appear on retry
    assert is_transient(httpx.ConnectTimeout("slow"))
    assert not is_transient(ValueError("bug"))

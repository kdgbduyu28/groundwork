"""Enumerate the corpus: which doc pages to ingest.

The LangGraph/LangChain OSS docs don't ship a scoped `llms.txt` (the one at the
site root indexes only LangSmith + API-reference pages). The sitemap is the
canonical list of every page, so we pull it and keep the URLs under
`oss/python/` — the open-source LangGraph and LangChain docs.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import httpx

from groundwork.config import Settings

# Sitemaps put every <loc> in this namespace.
_SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}


def parse_sitemap(xml: str, prefix: str) -> list[str]:
    """Extract page URLs from sitemap XML, keeping only those under `prefix`.

    Pure and offline so it can be unit-tested without a network round-trip.
    Returns a de-duplicated, sorted list for stable ingest ordering.
    """
    root = ET.fromstring(xml)
    urls: set[str] = set()
    for loc in root.iterfind(".//sm:url/sm:loc", _SITEMAP_NS):
        text = (loc.text or "").strip()
        if text.startswith(prefix):
            urls.add(text)
    return sorted(urls)


def fetch_catalog(settings: Settings) -> list[str]:
    """Fetch the sitemap and return the corpus page URLs."""
    resp = httpx.get(settings.sitemap_url, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()
    return parse_sitemap(resp.text, settings.corpus_url_prefix)

"""Fetch each page's markdown.

Every page on docs.langchain.com is served as clean markdown at `<url>.md`, so
we skip HTML parsing entirely. Fetches run concurrently, bounded by a semaphore
so we stay a polite guest on someone else's docs site.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

# First ATX H1 in the document. The .md pages lead with `# Page Title`.
_H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class PageDoc:
    """One fetched documentation page."""

    url: str
    title: str
    markdown: str
    content_hash: str


def content_hash(markdown: str) -> str:
    """Stable hash of page content, used to skip re-embedding unchanged pages."""
    return hashlib.sha256(markdown.encode("utf-8")).hexdigest()


def extract_title(markdown: str, url: str) -> str:
    """Page title from the first H1, falling back to a titleized URL slug."""
    m = _H1_RE.search(markdown)
    if m:
        return m.group(1).strip()
    slug = url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".md")
    return slug.replace("-", " ").replace("_", " ").title() or url


def make_page(url: str, markdown: str) -> PageDoc:
    """Build a PageDoc from raw markdown (pure; the network half lives below)."""
    md = markdown.strip()
    return PageDoc(
        url=url,
        title=extract_title(md, url),
        markdown=md,
        content_hash=content_hash(md),
    )


def is_transient(exc: BaseException) -> bool:
    """Retry network failures, 429 and 5xx — not a 404 that will never change."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError)


@retry(
    retry=retry_if_exception(is_transient),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, max=8),
    reraise=True,
)
async def _get(client: httpx.AsyncClient, md_url: str) -> httpx.Response:
    resp = await client.get(md_url)
    resp.raise_for_status()
    return resp


async def fetch_page(client: httpx.AsyncClient, url: str) -> PageDoc:
    """Fetch a single page's markdown from its `.md` endpoint."""
    resp = await _get(client, url + ".md")
    return make_page(url, resp.text)


async def fetch_all(urls: list[str], concurrency: int) -> list[PageDoc]:
    """Fetch every URL concurrently, bounded by `concurrency`.

    Pages that fail all retries are dropped (logged by the caller via the
    returned count gap) rather than aborting the whole ingest.
    """
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(
        timeout=30.0, follow_redirects=True, headers={"user-agent": "groundwork-ingest"}
    ) as client:

        async def one(url: str) -> PageDoc | None:
            async with sem:
                try:
                    return await fetch_page(client, url)
                except httpx.HTTPError:
                    return None

        results = await asyncio.gather(*(one(u) for u in urls))

    return [doc for doc in results if doc is not None]

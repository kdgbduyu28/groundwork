"""Handling for text the agent didn't write and can't vouch for.

An indexed page is whatever its author typed, so a retrieved chunk may contain
text aimed at the model rather than at a reader. Two halves:

* **On the way in** (`render_passages`, `fence`): untrusted text goes into a
  prompt inside a tag, with a length limit, and with anything in it that could
  pass for one of our tags or passage numbers rewritten.
* **On the way out** (`sanitize_answer`): whatever the model was talked into,
  the answer can only cite passages that were retrieved and only link to the
  indexed docs.

Neither stops a model from believing a hostile passage. They narrow what
believing one can achieve. The frontend applies the same link rule again on the
parsed markdown (`frontend/src/lib/links.ts`), which is the stricter check;
this one is regex-based and covers the CLI, the API and stored history.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from urllib.parse import unquote, urljoin, urlsplit

from groundwork.agent.state import Source

MAX_TRAIL_CHARS = 300
MAX_NOTE_CHARS = 1500
MAX_QUERY_CHARS = 300
MAX_QUESTION_CHARS = 2000
# Above anything `generate` can write within its token limit, so a draft is never
# fact-checked in part.
MAX_ANSWER_CHARS = 100_000

_TRUNCATED = " …[truncated]"

# The tags our prompts use. Few and oddly named on purpose: the docs show plenty
# of XML-ish prompt examples (<context>, <question>), which must survive intact.
_TAGS = "passage|reviewer_notes|draft_answer"

# An opening bracket (plain, look-alike or HTML-escaped) that starts one of them.
_FAKE_TAG_RE = re.compile(
    r"(?:[<\uff1c\ufe64\u2039\u3008\u276e]|&(?:lt|#0*60|#x0*3c);)"
    rf"(?=\s*/?\s*(?:{_TAGS})\b)",
    re.IGNORECASE,
)
# "[2] Some heading" at the start of a line reads as the start of passage 2.
# Requiring a letter after it leaves code such as `[1] + [2]` alone.
_FAKE_NUMBER_RE = re.compile(r"^([ \t>*#-]*)\[(\d{1,3})\](?=[ \t]+[^\W\d_])", re.MULTILINE)


# --- Into the prompt ---------------------------------------------------------


def strip_invisible(text: str) -> str:
    """Drop characters a reader can't see but a model can: zero-width, bidi
    overrides, Unicode tag characters, control codes."""
    text = re.sub(r"\r\n?|[\u2028\u2029]", "\n", text)
    return "".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf"))


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + _TRUNCATED


def neutralize(text: str, limit: int) -> str:
    """Untrusted text that can't close, or open, one of our tags."""
    return _FAKE_TAG_RE.sub("(", clip(strip_invisible(text), limit))


def _unnumber(text: str) -> str:
    """Stop a passage from posing as the start of another numbered one. Only for
    passages: in a draft, a leading ``[2]`` is a real citation."""
    return _FAKE_NUMBER_RE.sub(r"\1(\2)", text)


def fence(tag: str, text: str, limit: int) -> str:
    """Wrap one piece of untrusted text in a tag from `_TAGS`."""
    return f"<{tag}>\n{neutralize(text, limit)}\n</{tag}>"


def render_passages(sources: list[Source], max_chars: int) -> str:
    """The retrieved chunks as numbered, delimited passages, cited as ``[n]``.

    The heading trail is as untrusted as the body — it comes from the same page
    — so it sits inside the tag, on one line.
    """
    blocks: list[str] = []
    for i, s in enumerate(sources, start=1):
        trail = " ".join((" > ".join(s["heading_path"]) or s["title"]).split())
        section = _unnumber(neutralize(trail, MAX_TRAIL_CHARS))
        body = _unnumber(neutralize(s["content"], max_chars))
        blocks.append(f'<passage id="{i}">\nSection: {section}\n\n{body}\n</passage>')
    return "\n\n".join(blocks) if blocks else "(no passages retrieved)"


# --- Out of the model --------------------------------------------------------

_CODE_RE = re.compile(
    # a fenced block (an unclosed one runs to the end), or an inline span
    r"^ {0,3}(?P<fence>`{3,}(?=[^`\n]*$)|~{3,})[^\n]*(?:\n.*?)??"
    r"(?:\n {0,3}(?P=fence)[`~]*[ \t]*$|\Z)"
    r"|(?<!`)(?P<tick>`+)(?!`).{1,2000}?(?<!`)(?P=tick)(?!`)",
    re.MULTILINE | re.DOTALL,
)
_LABEL = r"\[((?:[^\[\]\\]|\\.|\[[^\[\]]*\])*)\]"
_TARGET = (
    r"\(\s{0,9}(<[^<>\n]*>|[^\s()<>]*(?:\([^\s()]*\)[^\s()<>]*)*)"
    r"(?:\s{1,9}(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?\s{0,9}\)"
)
_IMAGE_RE = re.compile("!" + _LABEL + _TARGET, re.DOTALL)
_LINK_RE = re.compile(_LABEL + _TARGET, re.DOTALL)
# `[1]: https://…` silently turns every `[1]` in the answer into that link.
_DEFINITION_RE = re.compile(
    r"^ {0,3}\[[^\]\n]+\]:[ \t]*<?(?:[a-z][a-z0-9+.-]*:|/|www\.)[^\n]*\n?",
    re.MULTILINE | re.IGNORECASE,
)
_BARE_URL_RE = re.compile(r"<(https?://[^\s<>]*)>|(?:https?://|\bwww\.)[^\s<>\[\]]+", re.IGNORECASE)
_CITATION_RE = re.compile(r"[ \t]?(?<!\w)\[(\d{1,3})\]")

# Private-use characters, so a placeholder can't collide with answer text.
_OPEN, _CLOSE = "\ue000", "\ue001"
_HELD_RE = re.compile(f"{_OPEN}(\\d+){_CLOSE}")


def _page(url: str) -> str | None:
    """`url` reduced to the https page it names, or None if it isn't a plain one."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme.lower() != "https" or not parts.hostname:
        return None
    if port or "@" in parts.netloc or "\\" in url or ".." in unquote(parts.path):
        return None
    return f"https://{parts.hostname}{parts.path}".rstrip("/").removesuffix(".md")


def is_indexed_link(url: str, sources: list[Source], corpus_prefix: str) -> bool:
    """Whether a link in an answer points at the indexed docs: a page retrieved
    for this answer, or another page under the corpus prefix."""
    if url.startswith("/") and not url.startswith("//"):
        url = urljoin(corpus_prefix, url)  # docs pages link to each other this way
    page = _page(url)
    if page is None:
        return False
    if page in {_page(s["url"]) for s in sources}:
        return True
    return (page + "/").startswith(corpus_prefix.rstrip("/") + "/")


def sanitize_answer(text: str, sources: list[Source], corpus_prefix: str) -> str:
    """Hold a drafted answer to the passages it was given.

    Citations to passages that don't exist are removed, images become their alt
    text, and links off the indexed docs lose their target. A bare URL stays
    readable, as code, since hiding where it points would help nobody. Code is
    left exactly as written.
    """
    held: list[str] = []

    def hold(s: str) -> str:
        held.append(s)
        return f"{_OPEN}{len(held) - 1}{_CLOSE}"

    def link(m: re.Match[str]) -> str:
        label, target = m.group(1), m.group(2).strip("<>")
        if re.fullmatch(r"\s*\d{1,3}\s*", label):
            return f"[{label.strip()}]"  # a citation in disguise: treat it as one
        if is_indexed_link(target, sources, corpus_prefix):
            return hold(m.group(0))
        return label

    def bare_url(m: re.Match[str]) -> str:
        url = m.group(1) or m.group(0).rstrip(".,;:!?)*_'\"")
        rest = "" if m.group(1) else m.group(0)[len(url) :]
        if is_indexed_link(url, sources, corpus_prefix):
            return m.group(0)
        return hold(f"`{url.replace('`', '')}`") + rest

    def citation(m: re.Match[str]) -> str:
        return m.group(0) if 1 <= int(m.group(1)) <= len(sources) else ""

    text = strip_invisible(text).replace(_OPEN, "").replace(_CLOSE, "")
    text = _CODE_RE.sub(lambda m: hold(m.group(0)), text)
    # Unwrapping one link can expose another that was split around it.
    text = _until_stable(text, lambda t: _LINK_RE.sub(link, _IMAGE_RE.sub(lambda m: m.group(1), t)))
    text = _DEFINITION_RE.sub("", text)
    text = _BARE_URL_RE.sub(bare_url, text)
    text = _CITATION_RE.sub(citation, text)
    # Each held piece only refers to ones held before it, so this terminates.
    while _HELD_RE.search(text):
        text = _HELD_RE.sub(lambda m: held[int(m.group(1))], text)
    return text


def _until_stable(text: str, step: Callable[[str], str], passes: int = 5) -> str:
    for _ in range(passes):
        after = step(text)
        if after == text:
            break
        text = after
    return text

// What an answer is allowed to link to.
//
// Answers are drafted from web pages anyone may have written, so their markdown
// is untrusted: a page can talk the model into a phishing link, a citation that
// goes somewhere else, or an image whose URL carries the question away the
// moment it renders. This works on the parsed markdown, so it sees exactly the
// links and images the renderer would. The backend applies a coarser version
// (agent/untrusted.py) to answers it stores; this also covers live tokens.

import type { Nodes, Parent, PhrasingContent, Root, Text } from "mdast";
import { visit } from "unist-util-visit";
import type { Citation } from "./types";

const DOCS_ORIGIN = "https://docs.langchain.com";
const CORPUS_PREFIX = `${DOCS_ORIGIN}/oss/python/`;

/** The URL parsed the way the browser would, with docs-relative links resolved. */
function parse(url: string): URL | null {
  try {
    const u = new URL(url, DOCS_ORIGIN);
    return u.protocol === "https:" && !u.username && !u.password && !u.port ? u : null;
  } catch {
    return null;
  }
}

function pageOf(u: URL): string {
  return (u.origin + u.pathname).replace(/\/$/, "").replace(/\.md$/, "");
}

/**
 * The address to use for a link in an answer, or null if it leaves the indexed
 * docs: only pages retrieved for this answer, or others in the corpus, qualify.
 */
export function indexedHref(url: string, sources: Citation[]): string | null {
  const target = parse(url);
  if (!target) return null;
  const page = pageOf(target);
  const known =
    `${page}/`.startsWith(CORPUS_PREFIX) ||
    sources.some((s) => {
      const source = parse(s.citation_url);
      return source !== null && pageOf(source) === page;
    });
  return known ? target.href : null;
}

/** A source's own address, if it is an ordinary https one. */
export function sourceHref(source: Citation | undefined): string | undefined {
  return source && URL.canParse(source.citation_url)
    ? parse(source.citation_url)?.href
    : undefined;
}

const text = (value: string): Text => ({ type: "text", value });

/** `[1](…)`: a citation number used as link text. */
function numericLabel(node: Parent): string | null {
  const only = node.children.length === 1 ? node.children[0] : undefined;
  return only?.type === "text" ? (/^\s*\[?(\d{1,3})\]?\s*$/.exec(only.value)?.[1] ?? null) : null;
}

/**
 * remark plugin. Run it before `remarkCitations`: anything numbered comes out of
 * here as plain `[n]` text, so a citation chip can only point at a real source.
 */
export function remarkLinkPolicy(sources: Citation[]) {
  return () => (tree: Root) => {
    visit(tree, (node: Nodes, index, parent: Parent | undefined) => {
      if (!parent || index === undefined) return;
      const replace = (...nodes: PhrasingContent[]) => {
        parent.children.splice(index, 1, ...nodes);
        return index; // carry on from the replacement
      };

      switch (node.type) {
        case "image":
        case "imageReference":
          return replace(...(node.alt ? [text(node.alt)] : []));
        // `[1]: https://…` would turn every [1] in the answer into that link.
        case "definition":
          return replace();
        case "linkReference": {
          const n = numericLabel(node);
          const label = n ? [text(`[${n}]`)] : node.children;
          const cited = node.referenceType === "full" && /^\d{1,3}$/.test(node.identifier);
          return replace(...label, ...(cited ? [text(`[${node.identifier}]`)] : []));
        }
        case "link": {
          const n = numericLabel(node);
          if (n) return replace(text(`[${n}]`));
          const href = indexedHref(node.url, sources);
          if (!href) return replace(...node.children);
          node.url = href;
        }
      }
    });
  };
}

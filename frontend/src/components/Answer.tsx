"use client";

import ReactMarkdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import { CITE_PREFIX, remarkCitations } from "@/lib/citations";
import type { Citation } from "@/lib/types";

const DOCS_ORIGIN = "https://docs.langchain.com";

// Chunks link within the docs site ("/oss/python/..."); resolve those against
// it, keep our cite: markers, and let everything else through the default
// sanitiser (which drops javascript: and friends).
function urlTransform(url: string): string {
  if (url.startsWith(CITE_PREFIX)) return url;
  if (url.startsWith("/")) return DOCS_ORIGIN + url;
  return defaultUrlTransform(url);
}

function trail(c: Citation): string {
  return c.heading_path.length ? c.heading_path.join(" › ") : c.title;
}

export function Answer({ text, sources }: { text: string; sources: Citation[] }) {
  return (
    <div className="answer">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkCitations(sources.length)]}
        urlTransform={urlTransform}
        components={{
          a({ href, children }) {
            if (href?.startsWith(CITE_PREFIX)) {
              const n = Number(href.slice(CITE_PREFIX.length));
              const source = sources[n - 1];
              return (
                <a
                  href={source?.citation_url}
                  target="_blank"
                  rel="noreferrer"
                  className="cite"
                  title={source ? trail(source) : undefined}
                  aria-label={`Source ${n}${source ? `: ${trail(source)}` : ""}`}
                >
                  {children}
                </a>
              );
            }
            return (
              <a href={href} target="_blank" rel="noreferrer">
                {children}
              </a>
            );
          },
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}

export function SourceList({ sources }: { sources: Citation[] }) {
  if (!sources.length) return null;
  return (
    <ol className="grid gap-1.5 text-sm">
      {sources.map((s, i) => (
        <li key={`${s.citation_url}-${i}`} className="flex gap-2 min-w-0">
          <span className="cite shrink-0" aria-hidden>
            {i + 1}
          </span>
          <div className="min-w-0 flex-1">
            <a
              href={s.citation_url}
              target="_blank"
              rel="noreferrer"
              className="block truncate hover:underline"
              title={s.citation_url}
            >
              {trail(s)}
            </a>
            {s.content && (
              <details className="group">
                <summary className="cursor-pointer text-xs text-[var(--muted)] hover:text-[var(--fg)]">
                  excerpt{typeof s.score === "number" ? ` · score ${s.score.toFixed(2)}` : ""}
                </summary>
                <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap rounded-md bg-[var(--surface)] p-2 text-xs">
                  {s.content}
                </pre>
              </details>
            )}
          </div>
        </li>
      ))}
    </ol>
  );
}

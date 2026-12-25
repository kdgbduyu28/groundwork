"use client";

import ReactMarkdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import { CITE_PREFIX, remarkCitations } from "@/lib/citations";
import { remarkLinkPolicy, sourceHref } from "@/lib/links";
import type { Citation } from "@/lib/types";

// By now `remarkLinkPolicy` has dropped every link that leaves the indexed docs,
// so a cite: URL can only be one of our own markers. The default sanitiser would
// strip it as an unknown scheme.
function urlTransform(url: string): string {
  return url.startsWith(CITE_PREFIX) ? url : defaultUrlTransform(url);
}

function trail(c: Citation): string {
  return c.heading_path.length ? c.heading_path.join(" › ") : c.title;
}

export function Answer({ text, sources }: { text: string; sources: Citation[] }) {
  return (
    <div className="answer">
      <ReactMarkdown
        remarkPlugins={[
          remarkGfm,
          remarkLinkPolicy(sources),
          remarkCitations(sources.length),
        ]}
        urlTransform={urlTransform}
        components={{
          // An answer sits under its question's <h2>, so its headings start at 3.
          h1: ({ children }) => <h3>{children}</h3>,
          h2: ({ children }) => <h3>{children}</h3>,
          h3: ({ children }) => <h4>{children}</h4>,
          h4: ({ children }) => <h5>{children}</h5>,
          // These scroll sideways, so the keyboard has to be able to reach them.
          pre: ({ children }) => <pre tabIndex={0}>{children}</pre>,
          table: ({ children }) => <table tabIndex={0}>{children}</table>,
          a({ href, children }) {
            if (href?.startsWith(CITE_PREFIX)) {
              const n = Number(href.slice(CITE_PREFIX.length));
              const source = sources[n - 1];
              return (
                <a
                  href={sourceHref(source)}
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
              href={sourceHref(s)}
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
                <pre
                  tabIndex={0}
                  role="group"
                  aria-label={`Excerpt from source ${i + 1}`}
                  className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap rounded-md bg-[var(--surface)] p-2 text-xs"
                >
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

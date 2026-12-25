"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, getHealth, getHistory, streamChat } from "@/lib/api";
import { announcements } from "@/lib/announce";
import {
  applyEvent,
  failTurn,
  newTurn,
  turnsFromHistory,
  visibleAnswer,
  type Turn,
} from "@/lib/turn";
import type { Health } from "@/lib/types";
import { Answer, SourceList } from "./Answer";
import { TracePanel } from "./TracePanel";

const EXAMPLES = [
  "How do I persist conversation state across restarts?",
  "What's the difference between interrupt_before and interrupt()?",
  "How do I stream tokens from a LangGraph agent?",
  "When should I use a store instead of a checkpointer?",
];

function threadFromUrl(): string | null {
  return new URLSearchParams(window.location.search).get("t");
}

function setThreadInUrl(threadId: string | null) {
  const url = new URL(window.location.href);
  if (threadId) url.searchParams.set("t", threadId);
  else url.searchParams.delete("t");
  window.history.replaceState(null, "", url);
}

function HealthBadge({ health }: { health: Health | null | undefined }) {
  const [label, tone] =
    health === undefined
      ? ["connecting…", "var(--faint)"]
      : health === null
        ? ["API offline", "var(--danger)"]
        : !health.database
          ? ["database down", "var(--danger)"]
          : health.models === "loading"
            ? ["warming up models", "var(--warn)"]
            : [`${(health.chunks ?? 0).toLocaleString()} chunks indexed`, "var(--good)"];
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-[var(--muted)]" title={label}>
      <span className="size-2 shrink-0 rounded-full" style={{ background: tone }} aria-hidden />
      <span className="hidden sm:inline">{label}</span>
      <span className="sr-only sm:hidden">{label}</span>
    </span>
  );
}

function VerifiedBadge({ turn }: { turn: Turn }) {
  if (turn.status !== "done" || turn.verified === undefined) return null;
  return turn.verified ? (
    <span className="badge text-[var(--good)]" title="Every claim was checked against the chunk it cites.">
      ✓ verified against sources
    </span>
  ) : (
    <span
      className="badge text-[var(--warn)]"
      title="The fact-checker flagged claims it couldn't match to a cited chunk, even after a rewrite."
    >
      ⚠ some claims unverified
    </span>
  );
}

/** Reads the newest answer out, paragraph by paragraph, to screen readers only. */
function Announcer({ turn }: { turn: Turn | undefined }) {
  // Once it has all been announced, keep just the verdict: otherwise anyone
  // browsing the page by ear would come across the whole answer a second time.
  const [settled, setSettled] = useState<string | null>(null);
  const done = turn?.status === "done" ? turn.key : null;
  useEffect(() => {
    if (!done) return;
    const timer = setTimeout(() => setSettled(done), 3000);
    return () => clearTimeout(timer);
  }, [done]);

  const all = turn ? announcements(turn) : [];
  const entries = turn && settled === turn.key ? all.slice(-1) : all;
  return (
    <div
      role="log"
      aria-live="polite"
      aria-relevant="additions"
      aria-label="Answer progress"
      className="sr-only"
    >
      {entries.map((a) => (
        <p key={a.key}>{a.text}</p>
      ))}
    </div>
  );
}

function TurnView({
  turn,
  selected,
  onSelect,
}: {
  turn: Turn;
  selected: boolean;
  onSelect: () => void;
}) {
  const text = visibleAnswer(turn);
  const [showTrace, setShowTrace] = useState(false);
  const waiting = turn.status === "streaming" && !text;
  const lastRun = turn.runs[turn.runs.length - 1];

  return (
    <article className="space-y-3">
      <div className="flex justify-end">
        <h2 className="max-w-[85%] rounded-2xl rounded-br-md bg-[var(--bubble)] px-4 py-2 whitespace-pre-wrap">
          {turn.question}
        </h2>
      </div>

      <div
        className={`rounded-xl border p-4 space-y-3 transition-colors ${
          selected ? "border-[var(--accent)]" : "border-[var(--border)]"
        }`}
      >
        {waiting && (
          <div className="space-y-2" aria-busy>
            <p className="text-sm text-[var(--muted)] motion-safe:animate-pulse">
              {lastRun ? `${lastRun.node}…` : "starting…"}
            </p>
            {turn.thinking && (
              <p className="text-sm italic text-[var(--muted)] line-clamp-3">{turn.thinking}</p>
            )}
          </div>
        )}

        {text && <Answer text={text} sources={turn.sources} />}

        {turn.status === "error" && (
          <p role="alert" className="text-sm text-[var(--danger)]">
            {turn.error}
          </p>
        )}

        {turn.route === "retrieve" && turn.status === "done" && <SourceList sources={turn.sources} />}

        <footer className="flex flex-wrap items-center gap-3 pt-1">
          <VerifiedBadge turn={turn} />
          {!turn.restored && (
            <>
              <button type="button" onClick={onSelect} className="link-button hidden lg:inline">
                {selected ? "showing trace →" : "show trace"}
              </button>
              <button
                type="button"
                onClick={() => setShowTrace((v) => !v)}
                className="link-button lg:hidden"
                aria-expanded={showTrace}
              >
                {showTrace ? "hide trace" : "show trace"}
              </button>
            </>
          )}
        </footer>

        {showTrace && (
          <div className="lg:hidden border-t border-[var(--border)] pt-4">
            <TracePanel turn={turn} />
          </div>
        )}
      </div>
    </article>
  );
}

export function Chat() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [health, setHealth] = useState<Health | null | undefined>(undefined);
  const abort = useRef<AbortController | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const conversation = useRef<HTMLElement>(null);
  const questionBox = useRef<HTMLTextAreaElement>(null);
  const busy = turns.some((t) => t.status === "streaming");

  // Resume a conversation from ?t= on load.
  useEffect(() => {
    const t = threadFromUrl();
    if (!t) return;
    setThreadId(t);
    void getHistory(t).then((messages) => setTurns(turnsFromHistory(messages)));
  }, []);

  // Poll health until the backend is fully ready, then stop.
  useEffect(() => {
    const ctrl = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      const h = await getHealth(ctrl.signal);
      if (ctrl.signal.aborted) return;
      setHealth(h);
      if (!h?.ok || h.models === "loading") timer = setTimeout(poll, 5000);
    };
    void poll();
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    bottom.current?.scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "end" });
  }, [turns.length]);

  const update = useCallback((key: string, fn: (t: Turn) => Turn) => {
    setTurns((ts) => ts.map((t) => (t.key === key ? fn(t) : t)));
  }, []);

  const ask = useCallback(
    async (question: string) => {
      const q = question.trim();
      if (!q || busy) return;
      const key = crypto.randomUUID();
      setTurns((ts) => [...ts, newTurn(key, q)]);
      setSelected(key);
      setInput("");
      const ctrl = new AbortController();
      abort.current = ctrl;
      try {
        for await (const ev of streamChat(q, threadId, ctrl.signal)) {
          if (ev.event === "meta" && ev.data.thread_id !== threadId) {
            setThreadId(ev.data.thread_id);
            setThreadInUrl(ev.data.thread_id);
          }
          update(key, (t) => applyEvent(t, ev));
        }
        // A stream that ends without `done` or `error` was cut off.
        update(key, (t) =>
          t.status === "streaming" ? failTurn(t, "The connection dropped.") : t,
        );
      } catch (err) {
        const stopped = ctrl.signal.aborted;
        const message = stopped
          ? "Stopped."
          : err instanceof ApiError
            ? err.message
            : "Couldn't reach the API. Is the backend running?";
        update(key, (t) => failTurn(t, message));
      } finally {
        abort.current = null;
      }
    },
    [busy, threadId, update],
  );

  const reset = () => {
    abort.current?.abort();
    setTurns([]);
    setThreadId(null);
    setSelected(null);
    setThreadInUrl(null);
    questionBox.current?.focus();
  };

  // The button that was just pressed is about to go away or be disabled; without
  // this, keyboard focus would fall back to the top of the page.
  const stop = () => {
    abort.current?.abort();
    questionBox.current?.focus();
  };
  const askExample = (question: string) => {
    void ask(question);
    conversation.current?.focus({ preventScroll: true });
  };

  const selectedTurn = turns.find((t) => t.key === selected) ?? turns[turns.length - 1];

  return (
    <div className="mx-auto flex min-h-dvh max-w-6xl gap-8 px-4 lg:px-8">
      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between gap-4 py-5">
          <div>
            <h1 className="text-lg font-semibold tracking-tight">Groundwork</h1>
            <p className="text-xs text-[var(--muted)]">
              Citation-verified answers from the LangGraph docs
            </p>
          </div>
          <div className="flex items-center gap-4">
            <HealthBadge health={health} />
            {turns.length > 0 && (
              <button type="button" onClick={reset} className="link-button whitespace-nowrap">
                New chat
              </button>
            )}
          </div>
        </header>

        <section
          ref={conversation}
          tabIndex={-1}
          aria-label="Conversation"
          className="flex-1 space-y-8 pb-6 outline-none"
        >
          {turns.length === 0 && (
            <div className="space-y-4 pt-10">
              <p className="text-[var(--muted)]">
                Ask anything about LangGraph. Every answer is drafted only from retrieved doc
                sections, cites them, and is fact-checked claim by claim before you see it
                marked verified.
              </p>
              <ul className="grid gap-2 sm:grid-cols-2">
                {EXAMPLES.map((q) => (
                  <li key={q}>
                    <button
                      type="button"
                      onClick={() => askExample(q)}
                      className="h-full w-full rounded-xl border border-[var(--border)] p-3 text-left text-sm hover:border-[var(--accent)] hover:bg-[var(--surface)]"
                    >
                      {q}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {turns.map((t) => (
            <TurnView
              key={t.key}
              turn={t}
              selected={t.key === selectedTurn?.key && turns.length > 1}
              onSelect={() => setSelected(t.key)}
            />
          ))}
          <div ref={bottom} />
        </section>

        <Announcer turn={turns[turns.length - 1]} />

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void ask(input);
          }}
          className="sticky bottom-0 bg-[var(--bg)] pb-5 pt-2"
        >
          <label htmlFor="question" className="sr-only">
            Ask about the LangGraph docs
          </label>
          <div className="flex items-end gap-2 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-2 focus-within:border-[var(--accent)]">
            <textarea
              id="question"
              ref={questionBox}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  void ask(input);
                }
              }}
              rows={1}
              maxLength={2000}
              placeholder={turns.length ? "Ask a follow-up…" : "Ask about LangGraph…"}
              className="max-h-40 min-h-10 flex-1 resize-none bg-transparent px-2 py-2 outline-none placeholder:text-[var(--muted)] field-sizing-content"
            />
            {busy ? (
              <button type="button" onClick={stop} className="btn">
                Stop
              </button>
            ) : (
              <button type="submit" disabled={!input.trim()} className="btn btn-primary">
                Ask
              </button>
            )}
          </div>
        </form>
      </main>

      <aside className="hidden w-[360px] shrink-0 lg:block">
        <div
          tabIndex={0}
          role="group"
          aria-labelledby="trace-title"
          className="sticky top-0 max-h-dvh overflow-y-auto py-5"
        >
          <h2
            id="trace-title"
            className="mb-4 text-xs font-semibold uppercase tracking-wide text-[var(--muted)]"
          >
            Live graph trace
          </h2>
          {selectedTurn ? (
            <TracePanel turn={selectedTurn} />
          ) : (
            <p className="text-sm text-[var(--muted)]">
              Each question runs through a LangGraph agent. Its path — including any retrieval
              retries and rewrites — lights up here as it happens.
            </p>
          )}
        </div>
      </aside>
    </div>
  );
}

"use client";

import type { Turn } from "@/lib/turn";
import { formatMs, GraphTrace } from "./GraphTrace";

function Verdict({ ok, yes, no, detail }: { ok: boolean; yes: string; no: string; detail?: string | null }) {
  return (
    <li className="flex gap-2">
      <span aria-hidden className={ok ? "text-[var(--good)]" : "text-[var(--warn)]"}>
        {ok ? "✓" : "↻"}
      </span>
      <span>
        <span className="font-medium">{ok ? yes : no}</span>
        {detail && <span className="text-[var(--muted)]"> — {detail}</span>}
      </span>
    </li>
  );
}

export function TracePanel({ turn }: { turn: Turn }) {
  if (turn.restored) {
    return (
      <p className="text-sm text-[var(--muted)]">
        This answer was restored from the conversation history — the live trace is only
        recorded while a turn runs.
      </p>
    );
  }
  const total = turn.runs.reduce((sum, r) => sum + (r.ms ?? 0), 0);
  const running = turn.runs.find((r) => r.status === "running");

  return (
    <div className="space-y-5 text-sm">
      <GraphTrace turn={turn} />

      <div aria-live="polite" className="text-xs text-[var(--muted)] font-mono text-center">
        {running
          ? `running ${running.node}…`
          : turn.status === "done"
            ? `${turn.runs.length} steps · ${formatMs(total)}`
            : turn.status === "error"
              ? "failed"
              : "starting…"}
      </div>

      {turn.route === "retrieve" && (
        <section className="space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--muted)]">Search plan</h3>
          {turn.searchQuestion && (
            <p>
              <span className="text-[var(--muted)]">Searched as </span>
              <span className="font-medium">“{turn.searchQuestion}”</span>
            </p>
          )}
          <ul className="flex flex-wrap gap-1.5">
            {turn.queries.map((q) => (
              <li
                key={q}
                className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5 font-mono text-xs"
              >
                {q}
              </li>
            ))}
          </ul>
        </section>
      )}

      {turn.route && turn.route !== "retrieve" && (
        <p className="text-[var(--muted)]">
          Triage answered directly ({turn.route}) — no documents needed.
        </p>
      )}

      {(turn.grades.length > 0 || turn.verifications.length > 0) && (
        <section className="space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--muted)]">Checks</h3>
          <ul className="space-y-1.5">
            {turn.grades.map((g, i) => (
              <Verdict
                key={`g${i}`}
                ok={g.sufficient}
                yes={`Retrieval ${i + 1}: context sufficient`}
                no={`Retrieval ${i + 1}: context insufficient`}
                detail={g.feedback}
              />
            ))}
            {turn.verifications.map((v, i) => (
              <Verdict
                key={`v${i}`}
                ok={v.supported}
                yes={`Draft ${i + 1}: every claim supported`}
                no={`Draft ${i + 1}: unsupported claims`}
                detail={v.feedback}
              />
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

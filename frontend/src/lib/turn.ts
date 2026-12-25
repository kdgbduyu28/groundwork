// One question → answer exchange, built up event by event.
//
// `applyEvent` is a pure reducer over the SSE stream, so the whole live-trace
// UI is a function of the event log — and testable without a browser or API.

import type { ChatEvent, Citation, HistoryMessage, NodeName, Route } from "./types";

export interface NodeRun {
  node: NodeName;
  id: string;
  status: "running" | "done" | "error";
  ms?: number;
}

export interface Turn {
  key: string;
  question: string;
  status: "streaming" | "done" | "error";
  /** Graph nodes in the order they ran; a node appears once per visit. */
  runs: NodeRun[];
  route?: Route;
  /** Triage's standalone rewrite, when it differs from what was typed. */
  searchQuestion?: string;
  queries: string[];
  sources: Citation[];
  attempts: number;
  grades: { sufficient: boolean; feedback: string | null }[];
  thinking: string;
  /** Streamed answer text for the current draft; reset on regeneration. */
  draft: string;
  answer?: string;
  verifications: { supported: boolean; feedback: string | null }[];
  verified?: boolean;
  error?: string;
  /** Rehydrated from /history: there's no trace to show. */
  restored?: boolean;
}

export function newTurn(key: string, question: string): Turn {
  return {
    key,
    question,
    status: "streaming",
    runs: [],
    queries: [],
    sources: [],
    attempts: 0,
    grades: [],
    thinking: "",
    draft: "",
    verifications: [],
  };
}

export function applyEvent(turn: Turn, ev: ChatEvent): Turn {
  switch (ev.event) {
    case "node_start": {
      const run: NodeRun = { node: ev.data.node, id: ev.data.id, status: "running" };
      // A second `generate` is a regeneration: its tokens replace the draft.
      const restart = ev.data.node === "generate" ? { draft: "", thinking: "" } : {};
      return { ...turn, ...restart, runs: [...turn.runs, run] };
    }
    case "node_end":
      return {
        ...turn,
        runs: turn.runs.map((r) =>
          r.id === ev.data.id
            ? { ...r, status: ev.data.error ? "error" : "done", ms: ev.data.ms }
            : r,
        ),
      };
    case "route": {
      const q = ev.data.question?.trim();
      return {
        ...turn,
        route: ev.data.route,
        queries: ev.data.queries,
        searchQuestion: q && q.toLowerCase() !== turn.question.trim().toLowerCase() ? q : undefined,
      };
    }
    case "sources":
      return { ...turn, sources: ev.data.sources, attempts: ev.data.attempt };
    case "grade":
      return { ...turn, grades: [...turn.grades, ev.data] };
    case "thinking":
      return { ...turn, thinking: turn.thinking + ev.data.text };
    case "token":
      return { ...turn, draft: turn.draft + ev.data.text };
    case "answer":
      return { ...turn, answer: ev.data.answer, draft: ev.data.answer };
    case "verify":
      return { ...turn, verifications: [...turn.verifications, ev.data] };
    case "done":
      return {
        ...turn,
        status: "done",
        route: ev.data.route ?? turn.route,
        verified: ev.data.route === "retrieve" ? ev.data.verified : undefined,
      };
    case "error":
      return failTurn(turn, ev.data.message);
    case "meta":
      return turn;
  }
}

/** End a turn that broke off, along with whichever node it was in. */
export function failTurn(turn: Turn, error: string): Turn {
  return {
    ...turn,
    status: "error",
    error,
    runs: turn.runs.map((r) => (r.status === "running" ? { ...r, status: "error" } : r)),
  };
}

/** The text to show for a turn right now: the final answer, or the live draft. */
export function visibleAnswer(turn: Turn): string {
  return turn.status === "streaming" ? turn.draft : (turn.answer ?? turn.draft);
}

/** Rebuild finished turns from a stored conversation. */
export function turnsFromHistory(messages: HistoryMessage[]): Turn[] {
  const turns: Turn[] = [];
  messages.forEach((m, i) => {
    if (m.role === "user") {
      turns.push({ ...newTurn(`h${i}`, m.content), status: "done", restored: true });
      return;
    }
    const last = turns[turns.length - 1];
    if (!last) return;
    const cited = (m.citations ?? []).length > 0;
    turns[turns.length - 1] = {
      ...last,
      answer: m.content,
      draft: m.content,
      sources: m.citations ?? [],
      route: cited ? "retrieve" : "direct",
      verified: cited ? (m.verified ?? undefined) : undefined,
    };
  });
  return turns;
}

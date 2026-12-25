import { describe, expect, it } from "vitest";
import { applyEvent, newTurn, turnsFromHistory, visibleAnswer, type Turn } from "./turn";
import type { ChatEvent } from "./types";

const run = (events: ChatEvent[], question = "how do checkpointers work") =>
  events.reduce<Turn>(applyEvent, newTurn("k", question));

describe("applyEvent", () => {
  it("tracks node runs with timing", () => {
    const t = run([
      { event: "node_start", data: { node: "triage", id: "1" } },
      { event: "node_end", data: { node: "triage", id: "1", ms: 812, error: null } },
      { event: "node_start", data: { node: "retrieve", id: "2" } },
    ]);
    expect(t.runs).toEqual([
      { node: "triage", id: "1", status: "done", ms: 812 },
      { node: "retrieve", id: "2", status: "running" },
    ]);
  });

  it("only shows the search question when triage rewrote it", () => {
    const same = run([{ event: "route", data: { route: "retrieve", question: "How do checkpointers work", queries: [] } }]);
    expect(same.searchQuestion).toBeUndefined();
    const rewritten = run(
      [{ event: "route", data: { route: "retrieve", question: "Does AsyncPostgresSaver support async?", queries: ["q"] } }],
      "does it do async?",
    );
    expect(rewritten.searchQuestion).toBe("Does AsyncPostgresSaver support async?");
    expect(rewritten.queries).toEqual(["q"]);
  });

  it("streams tokens, then resets the draft on regeneration", () => {
    const t = run([
      { event: "node_start", data: { node: "generate", id: "g1" } },
      { event: "token", data: { text: "First " } },
      { event: "token", data: { text: "draft" } },
      { event: "answer", data: { answer: "First draft" } },
      { event: "verify", data: { supported: false, feedback: "claim X" } },
      { event: "node_start", data: { node: "generate", id: "g2" } },
      { event: "token", data: { text: "Second" } },
    ]);
    expect(visibleAnswer(t)).toBe("Second");
    expect(t.verifications).toEqual([{ supported: false, feedback: "claim X" }]);
  });

  it("finishes with the verification outcome", () => {
    const t = run([
      { event: "answer", data: { answer: "A [1]" } },
      { event: "done", data: { thread_id: "x", route: "retrieve", verified: false } },
    ]);
    expect(t.status).toBe("done");
    expect(t.verified).toBe(false);
    expect(visibleAnswer(t)).toBe("A [1]");
  });

  it("records errors", () => {
    const t = run([
      { event: "node_start", data: { node: "generate", id: "1" } },
      { event: "error", data: { message: "boom" } },
    ]);
    expect(t.status).toBe("error");
    expect(t.error).toBe("boom");
    expect(t.runs[0]?.status).toBe("error"); // not left "running" for good
  });
});

describe("turnsFromHistory", () => {
  it("pairs questions with answers and their citations", () => {
    const turns = turnsFromHistory([
      { role: "user", content: "hi" },
      { role: "assistant", content: "Hello!", citations: [], verified: false },
      { role: "user", content: "what is a checkpointer?" },
      {
        role: "assistant",
        content: "It saves state [1].",
        citations: [{ title: "Persistence", heading_path: ["Persistence"], citation_url: "u" }],
        verified: true,
      },
    ]);
    expect(turns).toHaveLength(2);
    expect(turns[0]?.route).toBe("direct");
    expect(turns[0]?.verified).toBeUndefined();
    expect(turns[1]?.sources).toHaveLength(1);
    expect(turns[1]?.verified).toBe(true);
    expect(turns.every((t) => t.restored && t.status === "done")).toBe(true);
  });
});

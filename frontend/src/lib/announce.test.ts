import { describe, expect, it } from "vitest";
import { announcements, spokenBlocks } from "./announce";
import { applyEvent, newTurn, type Turn } from "./turn";
import type { ChatEvent } from "./types";

const run = (events: ChatEvent[]) => events.reduce<Turn>(applyEvent, newTurn("k", "q"));
const texts = (events: ChatEvent[]) => announcements(run(events)).map((a) => a.text);
const token = (text: string): ChatEvent => ({ event: "token", data: { text } });
const generate = (id: string): ChatEvent => ({ event: "node_start", data: { node: "generate", id } });

describe("spokenBlocks", () => {
  it("holds back the paragraph still being written", () => {
    expect(spokenBlocks("First.\n\nSecond, unfin", false)).toEqual(["First."]);
    expect(spokenBlocks("First.\n\nSecond.", true)).toEqual(["First.", "Second."]);
  });

  it("drops markup, and names code instead of reading it", () => {
    expect(
      spokenBlocks("## Use **`thread_id`** [1][2]\n\n```python\nx = 1\n\ny = 2\n```\nSee [stores](/s).", true),
    ).toEqual(["Use thread_id", "Code example.", "See stores."]);
  });
});

describe("announcements", () => {
  it("grows a paragraph at a time, keeping earlier keys", () => {
    const early = announcements(run([generate("1"), token("One.\n\nTw")]));
    const later = announcements(run([generate("1"), token("One.\n\nTwo.\n\nThr")]));
    expect(early.map((a) => a.text)).toEqual(["Working on an answer.", "One."]);
    expect(later.slice(0, 2)).toEqual(early);
    expect(later).toHaveLength(3);
  });

  it("says when the answer is being rewritten, and how it ended", () => {
    expect(
      texts([
        generate("1"),
        { event: "answer", data: { answer: "Bad." } },
        generate("2"),
        { event: "answer", data: { answer: "Better." } },
        { event: "done", data: { thread_id: "t", route: "retrieve", verified: false } },
      ]),
    ).toEqual([
      "Working on an answer.",
      "Some claims weren't supported. Rewriting the answer.",
      "Better.",
      "Answer complete. Some claims could not be verified.",
    ]);
  });

  it("stays silent about restored turns", () => {
    expect(announcements({ ...newTurn("k", "q"), restored: true })).toEqual([]);
  });
});

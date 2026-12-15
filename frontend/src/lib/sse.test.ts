import { describe, expect, it } from "vitest";
import { SseParser } from "./sse";

describe("SseParser", () => {
  it("parses complete frames", () => {
    const p = new SseParser();
    expect(p.push('event: token\ndata: {"text":"hi"}\n\n')).toEqual([
      { event: "token", data: '{"text":"hi"}' },
    ]);
  });

  it("reassembles a frame split across chunks", () => {
    const p = new SseParser();
    expect(p.push("event: tok")).toEqual([]);
    expect(p.push('en\ndata: {"a"')).toEqual([]);
    expect(p.push(':1}\n\nevent: done\ndata: {}\n\n')).toEqual([
      { event: "token", data: '{"a":1}' },
      { event: "done", data: "{}" },
    ]);
  });

  it("handles CRLF, comments, and multi-line data", () => {
    const p = new SseParser();
    expect(p.push(": keep-alive\r\n\r\ndata: a\r\ndata: b\r\n\r\n")).toEqual([
      { event: "message", data: "a\nb" },
    ]);
  });
});

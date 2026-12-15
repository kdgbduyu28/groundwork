import type { Root } from "mdast";
import remarkParse from "remark-parse";
import { unified } from "unified";
import { describe, expect, it } from "vitest";
import { remarkCitations } from "./citations";

function links(markdown: string, max = 8): string[] {
  const processor = unified().use(remarkParse).use(remarkCitations(max));
  const tree = processor.runSync(processor.parse(markdown)) as Root;
  const out: string[] = [];
  const walk = (node: { type: string; url?: string; children?: unknown[] }) => {
    if (node.type === "link" && node.url) out.push(node.url);
    (node.children as (typeof node)[] | undefined)?.forEach(walk);
  };
  walk(tree);
  return out;
}

describe("remarkCitations", () => {
  it("links citation markers in prose", () => {
    expect(links("Checkpointers persist state [1][2]. Stores are separate [3].")).toEqual([
      "cite:1",
      "cite:2",
      "cite:3",
    ]);
  });

  it("leaves code alone", () => {
    expect(links("Use `arr[1]` here.\n\n```python\nx = y[2]\n```")).toEqual([]);
  });

  it("ignores numbers that aren't one of the answer's sources", () => {
    expect(links("See [9] and [1].", 3)).toEqual(["cite:1"]);
  });
});

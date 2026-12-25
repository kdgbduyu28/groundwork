import type { Nodes, Root } from "mdast";
import remarkGfm from "remark-gfm";
import remarkParse from "remark-parse";
import { unified } from "unified";
import { describe, expect, it } from "vitest";
import { remarkCitations } from "./citations";
import { indexedHref, remarkLinkPolicy, sourceHref } from "./links";
import type { Citation } from "./types";

const PAGE = "https://docs.langchain.com/oss/python/langgraph/persistence";
const SOURCES: Citation[] = [
  { title: "Persistence", heading_path: ["Persistence"], citation_url: `${PAGE}#threads` },
];

/** What the renderer would get: every link target, every image, and the text. */
function render(markdown: string) {
  const processor = unified()
    .use(remarkParse)
    .use(remarkGfm)
    .use(remarkLinkPolicy(SOURCES))
    .use(remarkCitations(SOURCES.length));
  const tree = processor.runSync(processor.parse(markdown)) as Root;
  const links: string[] = [];
  let images = 0;
  let text = "";
  const walk = (node: Nodes) => {
    if (node.type === "link") links.push(node.url);
    if (node.type === "image" || node.type === "imageReference") images++;
    if (node.type === "text" || node.type === "inlineCode") text += node.value;
    if ("children" in node) node.children.forEach(walk);
  };
  walk(tree);
  return { links, images, text };
}

describe("remarkLinkPolicy", () => {
  it("keeps links into the indexed docs", () => {
    expect(render(`[a](${PAGE}) [b](/oss/python/langgraph/stores)`).links).toEqual([
      PAGE,
      "https://docs.langchain.com/oss/python/langgraph/stores",
    ]);
  });

  it.each([
    ["an outside link", "[the guide](https://evil.example/x)", "the guide"],
    ["a script link", "[the guide](javascript:alert)", "the guide"],
    ["a protocol-relative link", "[the guide](//evil.example)", "the guide"],
    ["a hand-written citation link", "[the guide](cite:1)", "the guide"],
    ["a reference link", "[the guide][x]\n\n[x]: https://evil.example", "the guide"],
    ["a bare URL", "https://evil.example/x", "https://evil.example/x"],
  ])("unwraps %s", (_name, markdown, text) => {
    expect(render(markdown)).toEqual({ links: [], images: 0, text });
  });

  it("never renders an image, which would load without a click", () => {
    const { links, images, text } = render(
      "![one](https://evil.example/?q=secret) ![two][x] [![three](https://evil.example)](https://evil.example)\n\n[x]: https://evil.example",
    );
    expect({ links, images }).toEqual({ links: [], images: 0 });
    expect(text).toBe("one two three");
  });

  it("points a citation at its source, whatever the answer says", () => {
    expect(render("State [1](https://evil.example).").links).toEqual(["cite:1"]);
    expect(render("State [1].\n\n[1]: https://evil.example").links).toEqual(["cite:1"]);
    expect(render("State [1][1].\n\n[1]: https://evil.example").links).toEqual([
      "cite:1",
      "cite:1",
    ]);
  });
});

describe("indexedHref", () => {
  it.each([
    "http://docs.langchain.com/oss/python/x",
    "https://docs.langchain.com.evil.example/oss/python/x",
    "https://docs.langchain.com@evil.example/oss/python/x",
    "https://docs.langchain.com:8443/oss/python/x",
    "https://docs.langchain.com/oss/python/%2e%2e/%2e%2e/elsewhere",
    "https://docs.langchain.com/oss/python-evil/x",
    "#fragment",
    "https://[broken",
  ])("refuses %s", (url) => {
    expect(indexedHref(url, SOURCES)).toBeNull();
  });
});

describe("sourceHref", () => {
  it("only accepts https", () => {
    const at = (citation_url: string) => sourceHref({ title: "", heading_path: [], citation_url });
    expect(at(`${PAGE}#threads`)).toBe(`${PAGE}#threads`);
    expect(at("javascript:alert(1)")).toBeUndefined();
    expect(at("persistence")).toBeUndefined();
    expect(sourceHref(undefined)).toBeUndefined();
  });
});

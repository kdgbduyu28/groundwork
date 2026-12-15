// remark plugin: turn `[3]` citation markers in prose into links the renderer
// can style as chips. Works on the markdown AST, so `arr[1]` inside inline code
// or a code block is left alone — only text nodes are rewritten.

import type { Link, Parent, Root, Text } from "mdast";
import { visit } from "unist-util-visit";

export const CITE_PREFIX = "cite:";
const MARKER = /\[(\d{1,2})\]/g;

export function remarkCitations(maxIndex: number) {
  return () => (tree: Root) => {
    visit(tree, "text", (node: Text, index, parent: Parent | undefined) => {
      if (!parent || index === undefined || parent.type === "link") return;
      const parts: (Text | Link)[] = [];
      let last = 0;
      for (const m of node.value.matchAll(MARKER)) {
        const n = Number(m[1]);
        if (n < 1 || n > maxIndex) continue; // not one of this answer's sources
        const at = m.index ?? 0;
        if (at > last) parts.push({ type: "text", value: node.value.slice(last, at) });
        parts.push({
          type: "link",
          url: `${CITE_PREFIX}${n}`,
          children: [{ type: "text", value: String(n) }],
        });
        last = at + m[0].length;
      }
      if (parts.length === 0) return;
      if (last < node.value.length) parts.push({ type: "text", value: node.value.slice(last) });
      parent.children.splice(index, 1, ...parts);
      return index + parts.length; // skip the nodes just inserted
    });
  };
}

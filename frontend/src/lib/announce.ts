// What a screen reader is told while an answer streams.
//
// Marking the answer itself as a live region would re-read it on every token.
// Instead a hidden log gains one entry per finished paragraph, each announced
// once, politely, then a closing line with the verdict.

import type { Turn } from "./turn";

export interface Announcement {
  key: string;
  text: string;
}

/** Markdown reduced to something worth hearing. */
function speak(block: string): string {
  if (/^ {0,3}(`{3,}|~{3,})/.test(block)) return "Code example.";
  return block
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1") // links and images: their text
    .replace(/\s*\[\d{1,3}\]/g, "") // citation markers
    .replace(/^[ \t]*(#{1,6}|>|[-*+])[ \t]+/gm, "")
    .replace(/\*\*|`/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

/** The draft's paragraphs and code blocks; the last one only once it's complete. */
export function spokenBlocks(markdown: string, complete: boolean): string[] {
  const blocks: string[] = [];
  let current: string[] = [];
  let fence: string | null = null;
  const flush = () => {
    if (current.length) blocks.push(current.join("\n"));
    current = [];
  };
  for (const line of markdown.split("\n")) {
    const mark = /^ {0,3}(`{3,}|~{3,})/.exec(line)?.[1];
    if (fence) {
      current.push(line);
      if (mark?.startsWith(fence)) {
        fence = null;
        flush();
      }
    } else if (mark) {
      flush();
      fence = mark;
      current.push(line);
    } else if (line.trim()) {
      current.push(line);
    } else {
      flush();
    }
  }
  if (complete) flush();
  return blocks.map(speak).filter(Boolean);
}

function verdict(turn: Turn): string {
  if (turn.verified === undefined) return "Answer complete.";
  return turn.verified
    ? "Answer complete, verified against its sources."
    : "Answer complete. Some claims could not be verified.";
}

/** Everything to have announced so far. Entries keep their key as the list grows. */
export function announcements(turn: Turn): Announcement[] {
  if (turn.restored) return [];
  const out: Announcement[] = [];
  const say = (key: string, text: string) => out.push({ key: `${turn.key}:${key}`, text });

  say("start", "Working on an answer.");
  const drafts = turn.runs.filter((r) => r.node === "generate").length;
  if (drafts > 1) say(`rewrite${drafts}`, "Some claims weren't supported. Rewriting the answer.");
  const complete = turn.status === "done" || (!!turn.answer && turn.answer === turn.draft);
  spokenBlocks(turn.draft, complete).forEach((b, i) => say(`draft${drafts}.${i}`, b));
  // A failed or stopped turn announces itself: its message is an alert.
  if (turn.status === "done") say("verdict", verdict(turn));
  return out;
}

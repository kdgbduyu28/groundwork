"use client";

// The agent graph drawn as it runs. Node and edge state is derived entirely
// from the turn's ordered node runs, so replaying the event log replays this.

import type { NodeRun, Turn } from "@/lib/turn";
import type { NodeName } from "@/lib/types";

const W = 104;
const H = 32;
const MAIN_X = 190;
const LOOP_X = 62;

const POS: Record<NodeName, { x: number; y: number }> = {
  triage: { x: MAIN_X, y: 44 },
  retrieve: { x: MAIN_X, y: 120 },
  grade: { x: MAIN_X, y: 196 },
  expand: { x: LOOP_X, y: 158 },
  generate: { x: MAIN_X, y: 272 },
  verify: { x: MAIN_X, y: 348 },
  finalize: { x: MAIN_X, y: 424 },
};
const START_Y = 6;
const END_Y = 474;
const right = MAIN_X + W / 2;
const left = MAIN_X - W / 2;

type EdgeKey = string;
const edge = (a: string, b: string): EdgeKey => `${a}>${b}`;

// Paths are hand-routed so the two loops read as loops, not tangles.
const EDGES: { key: EdgeKey; d: string; label?: { x: number; y: number; text: string } }[] = [
  { key: edge("START", "triage"), d: `M${MAIN_X},${START_Y + 6} V${POS.triage.y - H / 2}` },
  {
    key: edge("triage", "retrieve"),
    d: `M${MAIN_X},${POS.triage.y + H / 2} V${POS.retrieve.y - H / 2}`,
  },
  {
    key: edge("retrieve", "grade"),
    d: `M${MAIN_X},${POS.retrieve.y + H / 2} V${POS.grade.y - H / 2}`,
  },
  {
    key: edge("grade", "generate"),
    d: `M${MAIN_X},${POS.grade.y + H / 2} V${POS.generate.y - H / 2}`,
  },
  {
    key: edge("generate", "verify"),
    d: `M${MAIN_X},${POS.generate.y + H / 2} V${POS.verify.y - H / 2}`,
  },
  {
    key: edge("verify", "finalize"),
    d: `M${MAIN_X},${POS.verify.y + H / 2} V${POS.finalize.y - H / 2}`,
  },
  { key: edge("finalize", "END"), d: `M${MAIN_X},${POS.finalize.y + H / 2} V${END_Y - 7}` },
  // CRAG retry: grade → expand → retrieve, down the left side.
  {
    key: edge("grade", "expand"),
    d: `M${left},${POS.grade.y} H${LOOP_X} V${POS.expand.y + H / 2}`,
    label: { x: 96, y: POS.grade.y - 5, text: "retry" },
  },
  {
    key: edge("expand", "retrieve"),
    d: `M${LOOP_X},${POS.expand.y - H / 2} V${POS.retrieve.y} H${left}`,
  },
  // Regeneration: verify → generate, up the right side.
  {
    key: edge("verify", "generate"),
    d: `M${right},${POS.verify.y} H${right + 30} V${POS.generate.y} H${right}`,
    label: { x: right + 34, y: (POS.verify.y + POS.generate.y) / 2 + 3, text: "regen" },
  },
  // direct / refuse: triage straight to END, down the far right.
  {
    key: edge("triage", "END"),
    d: `M${right},${POS.triage.y} H${right + 62} V${END_Y} H${MAIN_X + 8}`,
    label: { x: right + 8, y: POS.triage.y - 5, text: "direct" },
  },
];

function takenEdges(turn: Turn): Set<EdgeKey> {
  const taken = new Set<EdgeKey>();
  const runs = turn.runs;
  if (runs.length) taken.add(edge("START", runs[0]!.node));
  for (let i = 1; i < runs.length; i++) taken.add(edge(runs[i - 1]!.node, runs[i]!.node));
  const last = runs[runs.length - 1];
  if (turn.status === "done" && last?.status === "done") {
    if (last.node === "finalize" || last.node === "triage") taken.add(edge(last.node, "END"));
  }
  return taken;
}

function nodeState(runs: NodeRun[], node: NodeName) {
  const mine = runs.filter((r) => r.node === node);
  const latest = mine[mine.length - 1];
  const ms = mine.reduce((sum, r) => sum + (r.ms ?? 0), 0);
  return { visits: mine.length, status: latest?.status, ms };
}

export function formatMs(ms: number): string {
  return ms < 1000 ? `${ms}ms` : `${(ms / 1000).toFixed(1)}s`;
}

export function GraphTrace({ turn }: { turn: Turn }) {
  const taken = takenEdges(turn);
  const ended = turn.status === "done" && taken.has(edge("finalize", "END"));
  const direct = taken.has(edge("triage", "END"));

  return (
    <svg
      viewBox="0 0 330 486"
      className="w-full max-w-[330px] mx-auto select-none"
      role="img"
      aria-label={`Agent graph: ${turn.runs.map((r) => r.node).join(" → ") || "not started"}`}
    >
      <defs>
        <marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0,0 L8,4 L0,8 z" className="fill-[var(--edge)]" />
        </marker>
        <marker id="arrow-on" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0,0 L8,4 L0,8 z" className="fill-[var(--accent)]" />
        </marker>
      </defs>

      {EDGES.map(({ key, d, label }) => {
        const on = taken.has(key);
        return (
          <g key={key}>
            <path
              d={d}
              fill="none"
              strokeWidth={on ? 2 : 1.25}
              className={on ? "stroke-[var(--accent)]" : "stroke-[var(--edge)]"}
              strokeDasharray={label && !on ? "3 3" : undefined}
              markerEnd={on ? "url(#arrow-on)" : "url(#arrow)"}
            />
            {label && (
              <text
                x={label.x}
                y={label.y}
                className={`text-[9px] font-mono ${on ? "fill-[var(--accent)]" : "fill-[var(--faint)]"}`}
              >
                {label.text}
              </text>
            )}
          </g>
        );
      })}

      <circle cx={MAIN_X} cy={START_Y} r={5} className="fill-[var(--muted)]" />
      <circle
        cx={MAIN_X}
        cy={END_Y}
        r={7}
        className={ended || direct ? "fill-[var(--accent)]" : "fill-none stroke-[var(--edge)]"}
        strokeWidth={1.5}
      />

      {(Object.keys(POS) as NodeName[]).map((node) => {
        const { x, y } = POS[node];
        const { visits, status, ms } = nodeState(turn.runs, node);
        const width = node === "expand" ? 100 : W;
        const box =
          status === "running"
            ? "fill-[var(--accent-soft)] stroke-[var(--accent)] motion-safe:animate-pulse"
            : status === "error"
              ? "fill-[var(--danger-soft)] stroke-[var(--danger)]"
              : status === "done"
                ? "fill-[var(--surface-strong)] stroke-[var(--accent)]"
                : "fill-[var(--surface)] stroke-[var(--edge)]";
        return (
          <g key={node}>
            <rect
              x={x - width / 2}
              y={y - H / 2}
              width={width}
              height={H}
              rx={8}
              strokeWidth={status === "running" ? 2 : 1.25}
              className={box}
            />
            <text
              x={x - width / 2 + 10}
              y={y + 4}
              className={`text-[12px] font-medium ${status ? "fill-[var(--fg)]" : "fill-[var(--faint)]"}`}
            >
              {node}
            </text>
            {ms > 0 && (
              <text x={x + width / 2 - 8} y={y + 4} textAnchor="end" className="text-[10px] font-mono fill-[var(--muted)]">
                {formatMs(ms)}
              </text>
            )}
            {visits > 1 && (
              <g>
                <circle cx={x + width / 2} cy={y - H / 2} r={8} className="fill-[var(--accent)]" />
                <text x={x + width / 2} y={y - H / 2 + 3.5} textAnchor="middle" className="text-[9px] font-bold fill-[var(--on-accent)]">
                  ×{visits}
                </text>
              </g>
            )}
          </g>
        );
      })}
    </svg>
  );
}

// Wire types for the backend's SSE protocol — mirrors
// backend/src/groundwork/api/schemas.py, which documents each event.

export const NODES = [
  "triage",
  "retrieve",
  "grade",
  "expand",
  "generate",
  "verify",
  "finalize",
] as const;
export type NodeName = (typeof NODES)[number];

export type Route = "retrieve" | "direct" | "refuse";

/** A retrieved chunk as the live stream sends it. */
export interface Source {
  chunk_id: number;
  content: string;
  title: string;
  url: string;
  anchor: string | null;
  heading_path: string[];
  citation_url: string;
  score: number;
}

/** What a stored answer keeps about each source (from /history). */
export interface Citation {
  title: string;
  heading_path: string[];
  citation_url: string;
  content?: string;
  score?: number;
}

export type ChatEvent =
  | { event: "meta"; data: { thread_id: string } }
  | { event: "node_start"; data: { node: NodeName; id: string } }
  | { event: "node_end"; data: { node: NodeName; id: string; ms: number; error: string | null } }
  | { event: "route"; data: { route: Route; question: string | null; queries: string[] } }
  | { event: "sources"; data: { sources: Source[]; attempt: number } }
  | { event: "grade"; data: { sufficient: boolean; feedback: string | null } }
  | { event: "thinking"; data: { text: string } }
  | { event: "token"; data: { text: string } }
  | { event: "answer"; data: { answer: string } }
  | { event: "verify"; data: { supported: boolean; feedback: string | null } }
  | { event: "done"; data: { thread_id: string; route: Route | null; verified: boolean } }
  | { event: "error"; data: { message: string } };

export interface HistoryMessage {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  verified?: boolean | null;
}

export interface Health {
  ok: boolean;
  database: boolean;
  chunks?: number;
  api_key: boolean;
  models: "lazy" | "loading" | "ready" | "failed";
}

import { readSse } from "./sse";
import type { ChatEvent, Health, HistoryMessage } from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(
  /\/$/,
  "",
);

/** The API answered, but refused or failed; the message is safe to show. */
export class ApiError extends Error {}

/** Stream one agent turn. Yields typed events until `done` or `error`. */
export async function* streamChat(
  question: string,
  threadId: string | null,
  signal?: AbortSignal,
): AsyncGenerator<ChatEvent> {
  const res = await fetch(`${API_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, thread_id: threadId }),
    signal,
  });
  if (!res.ok || !res.body) {
    // 429 carries a human-readable reason (per-minute limit vs. daily cap).
    const body = (await res.json().catch(() => null)) as { detail?: unknown } | null;
    const detail = res.status === 429 && typeof body?.detail === "string" ? body.detail : null;
    throw new ApiError(detail ?? `The API returned ${res.status}.`);
  }
  for await (const frame of readSse(res.body)) {
    yield { event: frame.event, data: JSON.parse(frame.data) } as ChatEvent;
  }
}

export async function getHistory(threadId: string): Promise<HistoryMessage[]> {
  const res = await fetch(`${API_URL}/history/${encodeURIComponent(threadId)}`).catch(() => null);
  if (!res?.ok) return [];
  const body = (await res.json()) as { messages: HistoryMessage[] };
  return body.messages;
}

export async function getHealth(signal?: AbortSignal): Promise<Health | null> {
  try {
    const res = await fetch(`${API_URL}/health`, { signal });
    return res.ok ? ((await res.json()) as Health) : null;
  } catch {
    return null;
  }
}

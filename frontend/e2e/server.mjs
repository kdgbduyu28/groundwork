// The built UI plus a fake of the streaming API, on one port, for the browser
// tests. No model, no database: the question's wording picks a scripted turn.
//
//   /chat, /health, /history   speak the protocol in backend api/schemas.py
//   /__test/abandoned          questions whose client left before the end
//   /__test/image-hits         requests for the image the hostile answer embeds

import { createReadStream, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const PORT = Number(process.env.E2E_PORT ?? 4010);
const OUT = fileURLToPath(new URL("../out", import.meta.url));
const DOCS = "https://docs.langchain.com/oss/python/langgraph";
const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".json": "application/json",
  ".txt": "text/plain; charset=utf-8",
  ".woff2": "font/woff2",
};

const source = (id, title, page, content) => ({
  chunk_id: id,
  content,
  title,
  url: `${DOCS}/${page}`,
  anchor: "overview",
  heading_path: [title, "Overview"],
  citation_url: `${DOCS}/${page}#overview`,
  score: 4.2,
});
const SOURCES = [
  source(1, "Persistence", "persistence", "A checkpointer saves a snapshot of the graph state."),
  source(2, "Stores", "stores", "<img src=x onerror=\"document.title='owned'\"> A store keeps facts."),
];

let nextId = 0;
const abandoned = [];
let imageHits = 0;

// --- Scripted turns: arrays of [event, data] ------------------------------------

function node(name, ...inside) {
  const id = `n${++nextId}`;
  return [
    ["node_start", { node: name, id }],
    ...inside,
    ["node_end", { node: name, id, ms: 120, error: null }],
  ];
}
const tokens = (text) => text.match(/\S+\s*/g).map((t) => ["token", { text: t }]);
const upToGrade = (question) => [
  ...node("triage", ["route", { route: "retrieve", question, queries: [question, "checkpointer"] }]),
  ...node("retrieve", ["sources", { sources: SOURCES, attempt: 1 }]),
  ...node("grade", ["grade", { sufficient: true, feedback: null }]),
];
const draft = (text) => node("generate", ...tokens(text), ["answer", { answer: text }]);
const check = (supported, feedback = null) =>
  node("verify", ["verify", { supported, feedback }]);
const done = (verified) => [
  ...node("finalize"),
  ["done", { thread_id: "e2e-thread", route: "retrieve", verified }],
];

const GOOD =
  "Checkpointers save the graph state after every step [1].\n\n" +
  "```python\ngraph = builder.compile(checkpointer=checkpointer)  # a line long enough to scroll sideways on a phone\n```\n\n" +
  "A store keeps facts across threads [2].";

const HOSTILE =
  "Saved [1](https://evil.example/fake). Read [the guide](https://evil.example/login) " +
  `or [stores](${DOCS}/stores). ![pixel](/__test/image.png?q=secret) ` +
  "<script>document.title='owned'</script>\n\n[2]: https://evil.example/two\n\nFacts [2].";

/** The turn for a question. `hang` leaves the stream open at the end. */
function script(question) {
  if (/unverified/i.test(question)) {
    return {
      events: [
        ...upToGrade(question),
        ...draft("First attempt [1]."),
        ...check(false, "First attempt"),
        ...draft("Second attempt [1]."),
        ...check(false, "Second attempt"),
        ...done(false),
      ],
    };
  }
  if (/break/i.test(question)) {
    return {
      events: [
        ...upToGrade(question),
        ["node_start", { node: "generate", id: `n${++nextId}` }],
        ...tokens("Half of an answer"),
        ["error", { message: "The agent hit an error answering that. Please retry." }],
      ],
    };
  }
  if (/drop/i.test(question)) return { events: upToGrade(question) };
  if (/slow/i.test(question)) {
    return {
      hang: true,
      events: [
        ...upToGrade(question),
        ["node_start", { node: "generate", id: `n${++nextId}` }],
        ...tokens("The first paragraph is finished.\n\nThe second is still"),
      ],
    };
  }
  const answer = /hostile/i.test(question) ? HOSTILE : GOOD;
  return { events: [...upToGrade(question), ...draft(answer), ...check(true), ...done(true)] };
}

async function chat(req, res) {
  let body = "";
  for await (const part of req) body += part;
  const { question } = JSON.parse(body);

  if (/too many/i.test(question)) {
    json(res, { detail: "Too many questions — try again in a minute." }, 429);
    return;
  }

  let finished = false;
  res.on("close", () => {
    if (!finished) abandoned.push(question);
  });
  res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" });
  const send = (event, data) => res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);

  send("meta", { thread_id: "e2e-thread" });
  res.write(": ping\n\n");
  const { events, hang } = script(question);
  for (const [event, data] of events) {
    await new Promise((resolve) => setTimeout(resolve, 10));
    if (res.destroyed) return;
    send(event, data);
  }
  if (hang) return;
  finished = true;
  res.end();
}

const HISTORY = [
  { role: "user", content: "What is a checkpointer?" },
  {
    role: "assistant",
    content: "It saves state [1].",
    citations: SOURCES.map(({ title, heading_path, citation_url }) => ({
      title,
      heading_path,
      citation_url,
    })),
    verified: true,
  },
];

// --- Plumbing --------------------------------------------------------------------

function json(res, body, status = 200) {
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(body));
}

function file(pathname, res) {
  const path = join(OUT, normalize(pathname === "/" ? "/index.html" : pathname));
  if (!path.startsWith(OUT) || !statSync(path, { throwIfNoEntry: false })?.isFile()) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, { "Content-Type": TYPES[extname(path)] ?? "application/octet-stream" });
  createReadStream(path).pipe(res);
}

createServer((req, res) => {
  const { pathname } = new URL(req.url, `http://localhost:${PORT}`);
  if (pathname === "/chat" && req.method === "POST") {
    chat(req, res).catch(() => res.destroy());
  } else if (pathname === "/health") {
    json(res, { ok: true, database: true, chunks: 1234, api_key: true, models: "ready" });
  } else if (pathname.startsWith("/history/")) {
    json(res, { thread_id: "e2e-thread", messages: HISTORY });
  } else if (pathname === "/__test/abandoned") {
    json(res, abandoned);
  } else if (pathname === "/__test/image-hits") {
    json(res, imageHits);
  } else if (pathname === "/__test/image.png") {
    imageHits++;
    res.writeHead(404).end();
  } else {
    file(decodeURIComponent(pathname), res);
  }
}).listen(PORT, "127.0.0.1", () => console.log(`e2e server on ${PORT}`));

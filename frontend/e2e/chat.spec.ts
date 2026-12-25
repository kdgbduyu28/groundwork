import { expect, test } from "@playwright/test";
import { ask, expectAccessible, graph, progress } from "./helpers";

const DOCS = "https://docs.langchain.com/oss/python/langgraph";

test.beforeEach(async ({ page }) => {
  // Nothing here should reach the internet; a request that tries is a failure.
  await page.route(
    (url) => url.hostname !== "127.0.0.1",
    (route) => route.abort(),
  );
  await page.goto("/");
  await expect(page.getByText("1,234 chunks indexed").first()).toBeVisible();
});

test("the empty page is accessible, in light and dark", async ({ page }) => {
  await expectAccessible(page);
  await page.emulateMedia({ colorScheme: "dark" });
  await expectAccessible(page);
});

test("asks, streams an answer, and cites its sources", async ({ page }) => {
  await ask(page, "How do checkpointers work?");

  const turn = page.getByRole("article");
  await expect(turn.getByRole("heading", { name: "How do checkpointers work?" })).toBeVisible();
  await expect(turn.getByText("verified against sources")).toBeVisible();
  await expect(turn.getByText("Checkpointers save the graph state")).toBeVisible();

  const citation = turn.getByRole("link", { name: "Source 1: Persistence › Overview" });
  await expect(citation).toHaveAttribute("href", `${DOCS}/persistence#overview`);
  await expect(turn.getByRole("listitem")).toHaveCount(2);

  await expect(
    graph(page, "triage → retrieve → grade → generate → verify → finalize"),
  ).toBeVisible();
  await expect(page.getByText("Draft 1: every claim supported")).toBeVisible();
  await expect(page).toHaveURL(/\?t=e2e-thread$/);
  await expectAccessible(page);
});

test("shows the trace while the agent runs, and stops on request", async ({ page, request }) => {
  const question = "A slow one, stopped by hand";
  await ask(page, question);

  await expect(page.getByText("The second is still")).toBeVisible();
  await expect(graph(page, "triage → retrieve → grade → generate")).toBeVisible();
  await expect(page.getByText("running generate…")).toBeVisible();
  await expectAccessible(page);

  await page.getByRole("button", { name: "Stop" }).click();
  await expect(page.getByRole("article").getByRole("alert")).toHaveText("Stopped.");
  await expect(page.getByText("running generate…")).toBeHidden();
  await expect(page.getByLabel("Ask about the LangGraph docs")).toBeFocused();
  // The server hears about it, which is what lets the real one stop spending.
  await expect
    .poll(async () => (await request.get("/__test/abandoned")).json())
    .toContain(question);

  // The conversation carries on.
  await ask(page, "How do checkpointers work?");
  await expect(page.getByText("verified against sources")).toBeVisible();
});

test("announces finished paragraphs once, not every token", async ({ page }) => {
  await ask(page, "A slow one, listened to");
  await expect(progress(page)).toHaveAttribute("aria-live", "polite");
  await expect(progress(page).getByRole("paragraph")).toHaveText([
    "Working on an answer.",
    "The first paragraph is finished.",
  ]);
  await expect(page.getByText("The second is still")).toBeVisible();
  await expect(progress(page)).not.toContainText("The second");
});

test("marks an answer that failed its check as unverified", async ({ page }) => {
  await ask(page, "Something unverified");

  const turn = page.getByRole("article");
  await expect(turn.getByText("some claims unverified")).toBeVisible();
  await expect(turn.getByText("verified against sources")).toHaveCount(0);
  await expect(turn.getByText("Second attempt")).toBeVisible();
  await expect(turn.getByText("First attempt")).toHaveCount(0); // replaced, not appended
  await expect(page.getByText("Draft 2: unsupported claims")).toBeVisible();
  await expect(progress(page)).toContainText("Some claims could not be verified.");
  await expectAccessible(page);
});

test("keeps the partial answer when the stream breaks", async ({ page }) => {
  await ask(page, "Please break halfway");

  const turn = page.getByRole("article");
  await expect(turn.getByRole("alert")).toContainText("The agent hit an error");
  await expect(turn.getByText("Half of an answer")).toBeVisible();
  await expect(turn.getByText("verified against sources")).toHaveCount(0);
  await expect(page.getByText("running generate…")).toBeHidden();
  await expect(page.getByLabel("Ask about the LangGraph docs")).toBeEditable();
  await expectAccessible(page);
});

test("says so when the connection drops or a limit is hit", async ({ page }) => {
  await ask(page, "Now drop the line");
  await expect(page.getByRole("article").getByRole("alert")).toHaveText("The connection dropped.");
  await ask(page, "Too many of these");
  await expect(page.getByRole("article").last().getByRole("alert")).toHaveText(
    "Too many questions — try again in a minute.",
  );
});

test("a hostile answer can't mislink, load images or run code", async ({ page, request }) => {
  await ask(page, "What does the hostile page say?");

  const turn = page.getByRole("article");
  await expect(turn.getByText("verified against sources")).toBeVisible();
  const hrefs = await turn
    .getByRole("link")
    .evaluateAll((links) => links.map((a) => a.getAttribute("href")));
  expect(hrefs).toEqual([
    `${DOCS}/persistence#overview`, // [1], despite the address written after it
    `${DOCS}/stores`,
    `${DOCS}/stores#overview`, // [2], despite the definition that hijacks it
    `${DOCS}/persistence#overview`, // the source list
    `${DOCS}/stores#overview`,
  ]);
  await expect(turn.getByText("the guide")).toBeVisible(); // the words stay
  await expect(turn.locator("img")).toHaveCount(0);

  // Source text is shown as text, markup and all.
  await turn.getByText("excerpt").last().click();
  await expect(turn.getByText("<img src=x")).toBeVisible();
  await expect(turn.locator("img, script")).toHaveCount(0);
  await expect(page).toHaveTitle("Groundwork");
  expect(await (await request.get("/__test/image-hits")).json()).toBe(0);
});

test("restores a conversation from its address", async ({ page }) => {
  await page.goto("/?t=e2e-thread");
  const turn = page.getByRole("article");
  await expect(turn.getByRole("link", { name: "Source 1: Persistence › Overview" })).toBeVisible();
  await expect(turn.getByText("verified against sources")).toBeVisible();
  await expect(progress(page)).toBeEmpty(); // old answers aren't read out again
});

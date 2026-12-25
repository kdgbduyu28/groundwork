import { expect, test } from "@playwright/test";
import { ask, expectAccessible, graph } from "./helpers";

test("works at phone size, with the trace behind a button", async ({ page }) => {
  await page.goto("/");
  await expectAccessible(page);
  await ask(page, "How do checkpointers work?");

  const turn = page.getByRole("article");
  await expect(turn.getByText("verified against sources")).toBeVisible();
  const trace = graph(page, "triage → retrieve → grade → generate → verify → finalize");
  await expect(trace).toBeHidden();

  // The long code line scrolls inside its block; the page itself must not.
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(overflow).toBeLessThanOrEqual(0);

  const toggle = turn.getByRole("button", { name: "show trace" });
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await toggle.click();
  await expect(trace).toBeVisible();
  await expect(turn.getByRole("button", { name: "hide trace" })).toHaveAttribute(
    "aria-expanded",
    "true",
  );
  await expectAccessible(page);
});

test("starts from an example question", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "How do I stream tokens from a LangGraph agent?" }).tap();
  await expect(page.getByRole("region", { name: "Conversation" })).toBeFocused();
  await expect(page.getByText("verified against sources")).toBeVisible();
});

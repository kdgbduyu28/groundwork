import AxeBuilder from "@axe-core/playwright";
import { expect, type Page } from "@playwright/test";

export async function ask(page: Page, question: string) {
  await page.getByLabel("Ask about the LangGraph docs").fill(question);
  await page.getByRole("button", { name: "Ask", exact: true }).click();
}

export async function expectAccessible(page: Page) {
  const { violations } = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
    .analyze();
  // Just the useful part: the raw result is pages long when something fails.
  const found = violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`);
  expect(found).toEqual([]);
}

/** The hidden log that screen readers follow. */
export const progress = (page: Page) => page.getByRole("log", { name: "Answer progress" });

/** The agent graph's text alternative lists the nodes it has been through. */
export const graph = (page: Page, path: string) =>
  page.getByRole("img", { name: `Agent graph: ${path}`, exact: true });

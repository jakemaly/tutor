import { expect, test } from "@playwright/test";

test("home has no suggested prompts", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("textbox", { name: "Message Tutor" })).toBeVisible();
  await expect(page.getByRole("group", { name: "Suggested starting points" })).toHaveCount(0);
  for (const prompt of [
    "Check my reasoning on a problem",
    "Help me make a study plan",
    "Explain a concept step by step",
    "Quiz me on a topic",
  ]) {
    await expect(page.getByRole("button", { name: prompt, exact: true })).toHaveCount(0);
  }
});

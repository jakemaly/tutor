import { expect, test } from "@playwright/test";

const prompts = [
  "Check my reasoning on a problem",
  "Help me make a study plan",
  "Explain a concept step by step",
  "Quiz me on a topic",
];

test("home shows suggested prompts above the composer and clicking fills without sending", async ({ page }) => {
  await page.goto("/");
  const composer = page.getByRole("textbox", { name: "Message Tutor" });
  for (const prompt of prompts) {
    await expect(page.getByRole("button", { name: prompt, exact: true })).toBeVisible();
  }
  const promptBox = await page.getByRole("button", { name: prompts[0], exact: true }).boundingBox();
  const composerBox = await composer.boundingBox();
  expect(promptBox && composerBox).toBeTruthy();
  expect(promptBox!.y + promptBox!.height).toBeLessThanOrEqual(composerBox!.y);
  await page.getByRole("button", { name: prompts[1], exact: true }).click();
  await expect(composer).toHaveValue(prompts[1]);
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toHaveCount(0);
});

test("suggested prompts do not appear in whiteboard mode", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  for (const prompt of prompts) {
    await expect(page.getByRole("button", { name: prompt, exact: true })).toHaveCount(0);
  }
});

import { expect, test } from "@playwright/test";

test("header whiteboard toggle works in incognito at phone width", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 700 });
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Whiteboard mode", exact: true })).toHaveCount(1);
  await page.getByRole("button", { name: "Incognito" }).click();
  await expect(page.getByText("Incognito: not saved to your chat history.")).toBeVisible();
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await expect(page.getByRole("button", { name: "Whiteboard mode", exact: true })).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("textbox", { name: "Ask about the whiteboard" })).toBeVisible();
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await expect(page.getByRole("button", { name: "Whiteboard mode", exact: true })).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByText("Incognito: not saved to your chat history.")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
});

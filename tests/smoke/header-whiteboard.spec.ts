import { expect, test } from "@playwright/test";

test("whiteboard toggle lives only in the header and toggles from there", async ({ page }) => {
  await page.goto("/");
  const toggle = page.getByRole("button", { name: "Whiteboard mode", exact: true });
  await expect(toggle).toHaveCount(1);
  await expect(toggle).toHaveAttribute("aria-pressed", "false");
  await expect(page.locator(".chat-controls .header-whiteboard-button")).toHaveCount(1);
  await expect(page.locator(".chat-controls-actions .header-whiteboard-button")).toHaveCount(1);
  const toggleBox = await toggle.boundingBox();
  const incognitoBox = await page.getByRole("button", { name: "Incognito" }).boundingBox();
  expect(toggleBox).not.toBeNull();
  expect(incognitoBox).not.toBeNull();
  expect(Math.abs(toggleBox!.y - incognitoBox!.y) < 20).toBe(true);

  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("textbox", { name: "Ask about the whiteboard" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Whiteboard mode", exact: true })).toHaveCount(1);
  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByRole("textbox", { name: "Message Tutor" })).toBeVisible();
});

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

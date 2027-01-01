import { expect, test } from "@playwright/test";

test("composing a question leaves the rich renderer and board unloaded", async ({ page }) => {
  const chunks: string[] = [];
  page.on("request", (request) => {
    if (request.resourceType() === "script") chunks.push(new URL(request.url()).pathname);
  });
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message Tutor" }).fill("How can I visualize one half?");
  await page.evaluate(() => fetch("/api/health").then((response) => response.json()));
  expect(chunks.filter((path) => /\/(markdown-text|whiteboard-panel)-/.test(path))).toEqual([]);
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  await expect.poll(() => chunks.some((path) => path.includes("/markdown-text-"))).toBe(true);
});

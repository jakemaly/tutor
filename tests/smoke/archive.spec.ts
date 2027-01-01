import { expect, test } from "@playwright/test";

test("archives and restores a saved chat with the keyboard after reload", async ({ page }) => {
  const question = "How can I visualize one half?";
  await page.goto("/");
  const toggle = page.getByRole("button", { name: "Toggle conversation list" });
  if ((await toggle.getAttribute("aria-expanded")) === "false") await toggle.click();
  await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  const item = page.locator('[data-slot="aui_thread-list-item"]').filter({ hasText: question });
  await expect(item).toBeVisible();
  await item.getByRole("button", { name: "More options" }).click();
  await page.getByRole("menuitem", { name: "Archive", exact: true }).click();
  await expect(item).toHaveCount(0);
  await page.reload();
  if ((await toggle.getAttribute("aria-expanded")) === "false") await toggle.click();
  const archived = page.getByRole("button", { name: "Archived chats" });
  await archived.focus();
  await page.keyboard.press("Enter");
  const archivedItem = page.locator('#archived-chats [data-slot="aui_thread-list-item"]').filter({ hasText: question });
  await expect(archivedItem).toBeVisible();
  const restore = archivedItem.getByRole("button", { name: "Restore" });
  await restore.focus();
  await page.keyboard.press("Enter");
  await expect(archivedItem).toHaveCount(0);
  await archived.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator('[data-slot="aui_thread-list-item"]').filter({ hasText: question })).toBeVisible();
  await page.reload();
  if ((await toggle.getAttribute("aria-expanded")) === "false") await toggle.click();
  await page.getByText(question, { exact: true }).click();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
});

test("a failed chat list does not claim there are no archived chats", async ({ page }) => {
  await page.route("**/api/threads", (route) => route.fulfill({ status: 500 }));
  const failed = page.waitForResponse("**/api/threads");
  await page.goto("/");
  await failed;
  const toggle = page.getByRole("button", { name: "Toggle conversation list" });
  if ((await toggle.getAttribute("aria-expanded")) === "false") await toggle.click();
  const archived = page.getByRole("button", { name: "Archived chats" });
  await archived.click();
  await expect(archived).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByText("No archived chats")).toHaveCount(0);
});

test("deleting a chat deletes its drawing from the browser", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /whiteboard/i }).first().click();
  await expect(page.locator(".tl-canvas")).toBeVisible();
  const drawings = () => page.evaluate(async () =>
    (await indexedDB.databases()).filter(({ name }) => name?.startsWith("TLDRAW_DOCUMENT")).length);
  await expect.poll(drawings).toBe(1);
  const toggle = page.getByRole("button", { name: "Toggle conversation list" });
  if ((await toggle.getAttribute("aria-expanded")) === "false") await toggle.click();
  const deleted = page.waitForResponse((response) => response.request().method() === "DELETE");
  const id = await page.evaluate(async () =>
    (await indexedDB.databases()).find(({ name }) => name?.startsWith("TLDRAW_DOCUMENT"))!.name);
  await page.getByRole("button", { name: "More options" }).first().click({ force: true });
  await page.getByRole("menuitem", { name: "Delete", exact: true }).focus();
  await page.keyboard.press("Enter");
  expect((await deleted).ok()).toBe(true);
  await expect.poll(() => page.evaluate(async (name) =>
    (await indexedDB.databases()).some((database) => database.name === name), id)).toBe(false);
});

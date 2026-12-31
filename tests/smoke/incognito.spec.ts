import { expect, test } from "@playwright/test";

test("incognito reply does not save and returns to saved chat", async ({ page }) => {
  const question = "How can I visualize one half?";
  await page.goto("/");

  const savedReply = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/chat" && response.request().method() === "POST"
  );
  await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
  await page.getByRole("button", { name: "Send message" }).click();
  expect((await savedReply).ok()).toBe(true);
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();

  await expect.poll(async () => {
    const list = await (await page.request.get("/api/threads")).json();
    const id = list.threads[0]?.remoteId;
    if (!id) return false;
    const history = await (await page.request.get("/api/threads/" + id + "/history")).json();
    return history.messages.length >= 2;
  }).toBe(true);

  const before = await (await page.request.get("/api/threads")).json();
  const beforeIds = before.threads.map((thread: { remoteId: string }) => thread.remoteId).sort();

  await page.getByRole("button", { name: "Incognito" }).click();
  const banner = page.locator(".incognito-banner");
  await expect(banner).toBeVisible();
  await expect(page.getByText("Incognito: not saved to your chat history.")).toBeVisible();

  const headerBox = await page.locator(".chat-controls").boundingBox();
  const bannerBox = await banner.boundingBox();
  expect(headerBox).not.toBeNull();
  expect(bannerBox).not.toBeNull();
  expect(bannerBox!.y).toBeGreaterThanOrEqual(headerBox!.y + headerBox!.height - 1);

  const incognitoReply = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/chat" && response.request().method() === "POST"
  );
  await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
  await page.getByRole("button", { name: "Send message" }).click();
  const response = await incognitoReply;
  expect(response.ok()).toBe(true);
  const body = response.request().postDataJSON();
  expect(body.incognito).toBe(true);
  expect(body.thread_id).toBeUndefined();
  expect(body.threadId).toBeUndefined();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true }).last()).toBeVisible();

  const centered = await page.evaluate(() => {
    const main = document.querySelector(".app-main")?.getBoundingClientRect();
    const content = document.querySelector(".aui-thread-content")?.getBoundingClientRect();
    if (!main || !content) return null;
    return Math.abs((main.left + main.width / 2) - (content.left + content.width / 2));
  });
  expect(centered).not.toBeNull();
  expect(centered!).toBeLessThan(10);

  const bannerAfter = await banner.boundingBox();
  const firstMessage = await page.locator(".aui-user-message-content").first().boundingBox();
  expect(bannerAfter).not.toBeNull();
  expect(firstMessage).not.toBeNull();
  expect(bannerAfter!.y + bannerAfter!.height).toBeLessThanOrEqual(firstMessage!.y + 1);

  const after = await (await page.request.get("/api/threads")).json();
  expect(after.threads.map((thread: { remoteId: string }) => thread.remoteId).sort()).toEqual(beforeIds);

  await page.getByRole("button", { name: "Exit incognito" }).click();
  await expect(banner).toBeHidden();
  const toggle = page.getByRole("button", { name: "Toggle conversation list" });
  if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
  await page.getByRole("button", { name: question, exact: true }).click();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
});

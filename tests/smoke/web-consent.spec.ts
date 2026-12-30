import { expect, test } from "@playwright/test";

test("web access applies to one submitted message", async ({ page }) => {
  await page.route("**/api/capabilities", (route) => route.fulfill({ json: { web_search: true } }));
  await page.route("**/api/chat", (route) => route.fulfill({ status: 503, json: { detail: "Offline" } }));
  await page.goto("/");
  const consent = page.getByRole("checkbox", { name: "Allow web search for this message" });
  await expect(consent).not.toBeChecked();
  await consent.check();
  const input = page.getByRole("textbox", { name: "Message Tutor" });
  await input.fill("How can I visualize one half?");
  const sent = page.waitForRequest((request) => new URL(request.url()).pathname === "/api/chat");
  await page.getByRole("button", { name: "Send message" }).click();
  expect((await sent).postDataJSON().web_search).toBe(true);
  await expect(consent).not.toBeChecked();
});

test("consent follows the original message through retry and reload", async ({ page }) => {
  await page.route("**/api/capabilities", (route) => route.fulfill({ json: { web_search: true } }));
  let attempts = 0;
  await page.route("**/api/chat", (route) => {
    attempts += 1;
    return attempts === 1
      ? route.fulfill({ status: 503, json: { detail: "Offline" } })
      : route.fulfill({
        status: 200,
        contentType: "text/plain",
        headers: { "x-vercel-ai-data-stream": "v1" },
        body: '0:"Try drawing a fraction bar."\n',
      });
  });
  await page.goto("/");
  const consent = page.getByRole("checkbox", { name: "Allow web search for this message" });
  await consent.check();
  const input = page.getByRole("textbox", { name: "Message Tutor" });
  const question = "How can I visualize one half?";
  await input.fill(question);
  const firstRequest = page.waitForRequest((request) => new URL(request.url()).pathname === "/api/chat");
  await page.getByRole("button", { name: "Send message" }).click();
  const first = (await firstRequest).postDataJSON();
  expect(first.web_search).toBe(true);
  expect(first.thread_id).toBeTruthy();
  expect(first.history_user.message.id).toBeTruthy();

  await expect(page.getByRole("button", { name: "Retry", exact: true })).toBeVisible();
  await consent.check();
  const retryRequest = page.waitForRequest((request) => new URL(request.url()).pathname === "/api/chat");
  await page.getByRole("button", { name: "Retry", exact: true }).click();
  const retry = (await retryRequest).postDataJSON();
  expect(retry.web_search).toBe(true);
  expect(retry.thread_id).toBe(first.thread_id);
  expect(retry.history_user.message.id).toBe(first.history_user.message.id);
  await expect(consent).not.toBeChecked();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  await expect.poll(async () => {
    const history = await (await page.request.get(`/api/threads/${first.thread_id}/history`)).json();
    return history.messages.length >= 2;
  }).toBe(true);

  await page.reload();
  const toggle = page.getByRole("button", { name: "Toggle conversation list" });
  if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
  await page.getByText(question, { exact: true }).click();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  const regenerateRequest = page.waitForRequest((request) => new URL(request.url()).pathname === "/api/chat");
  await page.getByRole("button", { name: "Regenerate response" }).click();
  const regenerated = (await regenerateRequest).postDataJSON();
  expect(regenerated.web_search).toBe(true);
  expect(regenerated.thread_id).toBe(first.thread_id);
  expect(regenerated.history_user.message.id).toBe(first.history_user.message.id);
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  await expect(consent).not.toBeChecked();
  await input.fill("What about one quarter?");
  const nextRequest = page.waitForRequest((request) => new URL(request.url()).pathname === "/api/chat");
  await page.getByRole("button", { name: "Send message" }).click();
  const next = (await nextRequest).postDataJSON();
  expect(next.web_search).toBe(false);
  expect(next.thread_id).toBe(first.thread_id);
  expect(next.history_user.message.id).not.toBe(first.history_user.message.id);
});

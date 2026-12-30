import { expect, test } from "@playwright/test";

test("a completed reply survives a lost client history write and replays once", async ({ page }) => {
  await page.route("**/api/threads/*/history", async (route) => {
    if (route.request().method() === "PATCH") await route.fulfill({ status: 204 });
    else await route.continue();
  });
  await page.goto("/");
  const question = "How can I visualize one half?";
  const reply = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/chat");
  await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
  await page.getByRole("button", { name: "Send message" }).click();
  const first = await reply;
  expect(first.ok()).toBe(true);
  const payload = first.request().postDataJSON();
  expect(payload.unstable_assistantMessageId).toBeTruthy();
  const original = await first.body();
  const replay = await page.request.post("/api/chat", { data: payload });
  expect(replay.status()).toBe(200);
  expect(await replay.body()).toEqual(original);
  const history = await page.request.get(`/api/threads/${payload.thread_id}/history`);
  const { messages, headId } = await history.json();
  expect(messages).toHaveLength(2);
  expect(headId).toBe(payload.unstable_assistantMessageId);
  expect(messages[1].message.content).toContainEqual({ type: "text", text: "Try drawing a fraction bar." });
  await page.reload();
  const toggle = page.getByRole("button", { name: "Toggle conversation list" });
  if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
  await page.getByText(question, { exact: true }).click();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Can I try another fraction?" })).toBeVisible();
});

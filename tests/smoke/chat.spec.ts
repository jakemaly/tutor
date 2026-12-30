import { expect, test } from "@playwright/test";

test("Tutor restores a guest chat after reload", async ({ page, browser }) => {
  await page.goto("/");
  const question = "How can I visualize one half?";
  await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
  const reply = page.waitForResponse((response) =>
    new URL(response.url()).pathname === "/api/chat" && response.request().method() === "POST"
  );
  await page.getByRole("button", { name: "Send message" }).click();
  const response = await reply;
  expect(response.ok()).toBe(true);
  expect(response.request().postDataJSON().thread_id).toMatch(/^[0-9a-f-]{36}$/);
  const answer = page.getByText("Try drawing a fraction bar.", { exact: true });
  await expect(answer).toBeVisible();
  await expect(page.getByRole("button", { name: "Can I try another fraction?" })).toBeVisible();
  await expect.poll(async () => {
    const list = await (await page.request.get("/api/threads")).json();
    const id = list.threads[0]?.remoteId;
    if (!id) return false;
    const history = await (await page.request.get("/api/threads/" + id + "/history")).json();
    return history.messages.length >= 2;
  }).toBe(true);

  await page.reload();
  const toggle = page.getByRole("button", { name: "Toggle conversation list" });
  if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
  await page.getByText(question, { exact: true }).click();
  await expect(answer).toBeVisible();

  const otherBrowser = await browser.newContext();
  try {
    const response = await otherBrowser.request.get(new URL("/api/threads", page.url()).toString());
    expect(await response.json()).toEqual({ threads: [] });
  } finally {
    await otherBrowser.close();
  }
});

import { expect, test, type Page } from "@playwright/test";

const question = "How can I visualize one half?";
const answer = "Try drawing a fraction bar.";

function isChat(url: string, method: string) {
  return new URL(url).pathname === "/api/chat" && method === "POST";
}

async function askAndWaitForAnswer(page: Page) {
  await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText(answer, { exact: true })).toBeVisible();
}

test("a double-click sends one request with a signed guest session", async ({ page, context }) => {
  const chatRequests: string[] = [];
  page.on("request", (request) => {
    if (isChat(request.url(), request.method())) chatRequests.push(request.postDataJSON().unstable_assistantMessageId);
  });
  await page.goto("/");

  await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
  await page.getByRole("button", { name: "Send message" }).dblclick();
  await expect(page.getByText(answer, { exact: true })).toBeVisible();

  expect(chatRequests).toHaveLength(1);
  expect(chatRequests[0]).toMatch(/^[A-Za-z0-9_-]{1,128}$/);
  const guest = (await context.cookies()).find((cookie) => cookie.name === "tutor_guest");
  expect(guest?.value).toMatch(/^v1\.[A-Za-z0-9_-]{43}\.\d+\.[A-Za-z0-9_-]{43}$/);
  expect(guest?.httpOnly).toBe(true);
});

test("a browser without a guest credential cannot start a generation", async ({
  page,
  browser,
}) => {
  await page.goto("/");
  const anonymous = await browser.newContext();
  try {
    const response = await anonymous.request.post(new URL("/api/chat", page.url()).toString(), {
      data: { messages: [{ role: "user", content: [{ type: "text", text: question }] }] },
    });
    expect(response.status()).toBe(401);
  } finally {
    await anonymous.close();
  }
});

test("the daily limit disables Send and Regenerate until reset, saved chats stay open", async ({
  page,
}) => {
  await page.goto("/");
  await askAndWaitForAnswer(page);

  const resetAt = new Date(Date.now() + 60 * 60 * 1000);
  resetAt.setUTCSeconds(0, 0);
  await page.route("**/api/chat", (route) =>
    route.fulfill({
      status: 429,
      contentType: "application/json",
      headers: { "Retry-After": "3600" },
      body: JSON.stringify({
        reason: "daily_limit",
        limit: 3,
        reset_at: resetAt.toISOString().replace(/\.\d{3}Z$/, "Z"),
        detail: "Daily reply limit reached.",
      }),
    }),
  );

  // A new Send (not Regenerate) hits the limit, so the saved answer stays on the visible branch.
  await page.getByRole("textbox", { name: "Message Tutor" }).fill("One more question");
  await page.getByRole("button", { name: "Send message" }).click();

  const notice = page.locator('.aui-composer-notice[data-reason="daily_limit"]');
  await expect(notice).toContainText("You've used all 3 replies for today.");
  await expect(notice).toContainText("Chat is available again");
  await page.getByRole("textbox", { name: "Message Tutor" }).fill("Another question");
  await expect(page.getByRole("button", { name: "Send message" })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Regenerate response" }).first()).toBeDisabled();

  // The limit survives a reload, and saved chats still open.
  await page.reload();
  await expect(notice).toBeVisible();
  const toggle = page.getByRole("button", { name: "Toggle conversation list" });
  if ((await toggle.getAttribute("aria-expanded")) === "false") await toggle.click();
  await page.getByText(question, { exact: true }).first().click();
  await expect(page.getByText(answer, { exact: true }).first()).toBeVisible();
});

test("a concurrent-limit response explains and lets the guest retry", async ({ page }) => {
  await page.goto("/");
  let busy = true;
  await page.route("**/api/chat", (route) =>
    busy
      ? route.fulfill({
          status: 429,
          contentType: "application/json",
          body: JSON.stringify({ reason: "concurrent_limit", detail: "A reply is already running." }),
        })
      : route.continue(),
  );

  await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
  await page.getByRole("button", { name: "Send message" }).click();

  const notice = page.locator('.aui-composer-notice[data-reason="concurrent_limit"]');
  await expect(notice).toContainText("A reply is already running.");
  await expect(page.getByText("Wait for it to finish, then try again.")).toBeVisible();

  busy = false;
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByText(answer, { exact: true })).toBeVisible();
  await expect(notice).toHaveCount(0);
});

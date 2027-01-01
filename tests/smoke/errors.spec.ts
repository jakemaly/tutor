import { expect, test } from "@playwright/test";

test("a failed guest session leaves the draft visible with a recovery action", async ({ page }) => {
  let available = false;
  await page.route("**/api/session", (route) => route.fulfill(available
    ? { status: 200, body: "{}" }
    : { status: 503, body: "provider secret" }));
  await page.route("**/api/threads", (route) => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ threads: [] }) }));
  await page.goto("/");
  const draft = page.getByRole("textbox", { name: "Message Tutor" });
  await draft.fill("Help me with fractions");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByRole("alert").filter({ hasText: "session" }).first()).toBeVisible();
  await expect(draft).toHaveValue("Help me with fractions");
  await expect(page.getByText("provider secret")).toHaveCount(0);
  available = true;
  await page.getByRole("alert").getByRole("button", { name: "Retry" }).click();
  await expect(page.getByRole("alert").filter({ hasText: "session" })).toHaveCount(0);
  await expect(draft).toHaveValue("Help me with fractions");
});

test("upload failures show a safe actionable alert", async ({ page }) => {
  await page.route("**/api/session", (route) => route.fulfill({ status: 200, body: "{}" }));
  await page.route("**/api/threads", (route) => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ threads: [] }) }));
  await page.route("**/api/attachments/**", (route) => route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "provider secret" }) }));
  await page.goto("/");
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Attach a PDF or image" }).click();
  await (await chooser).setFiles({ name: "work.pdf", mimeType: "application/pdf", buffer: Buffer.from("test") });
  await expect(page.getByRole("alert").filter({ hasText: "Could not upload attachment" })).toContainText("Remove the file and try again");
  await expect(page.getByText("provider secret")).toHaveCount(0);
});

test("saved chats can be reloaded after an outage even after a successful reply", async ({ page }) => {
  let available = false;
  await page.route("**/api/threads", (route) => {
    if (route.request().method() !== "GET") return route.continue();
    return route.fulfill(available
      ? { json: { threads: [{ remoteId: "saved", title: "Saved fractions lesson", status: "regular" }] } }
      : { status: 503, body: "storage failure" });
  });
  await page.goto("/");
  const alert = page.getByRole("alert").filter({ hasText: "saved chats" });
  await expect(alert).toBeVisible();
  await page.getByRole("textbox", { name: "Message Tutor" }).fill("How can I visualize one half?");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  const retry = alert.getByRole("button", { name: "Retry" });
  await expect(retry).toBeVisible();
  await retry.click();
  await expect(retry).toBeEnabled();
  available = true;
  await retry.click();
  await expect(alert).toHaveCount(0);
  const toggle = page.getByRole("button", { name: "Toggle conversation list" });
  if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
  await expect(page.getByText("Saved fractions lesson")).toBeVisible();
});

test("the saved chats error comes back after another error is dismissed", async ({ page }) => {
  await page.route("**/api/threads", (route) => route.fulfill({ status: 503, body: "storage failure" }));
  await page.goto("/");
  await expect(page.getByRole("alert").filter({ hasText: "saved chats" })).toBeVisible();
  await page.getByRole("textbox", { name: "Message Tutor" }).fill("Help me with fractions");
  await page.getByRole("button", { name: "Send message" }).click();
  await page.getByRole("button", { name: "Dismiss" }).click();
  await expect(page.getByRole("alert").filter({ hasText: "saved chats" }).getByRole("button", { name: "Retry" })).toBeVisible();
});

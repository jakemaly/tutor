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

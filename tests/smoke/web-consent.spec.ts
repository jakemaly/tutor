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

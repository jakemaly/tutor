import { expect, test } from "@playwright/test";

const followup = "Can we try another example?";
const question = "Search the web and show a fraction diagram";

const event = (type: string, value: unknown) => `${type}:${JSON.stringify(value)}\n`;
const tool = (id: string, name: string, args: object, result: object) =>
  event("9", { toolCallId: id, toolName: name, args }) +
  event("a", { toolCallId: id, result });

test("renders a sandboxed preview and sends a suggested follow-up after search", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/chat") {
      const body = request.postDataJSON();
      const text = JSON.stringify(body.messages);
      const stream = text.includes(followup)
        ? event("0", "Let's try one more.")
        : event("0", "Here is a diagram.") +
          tool("search", "web_search", { query: "fraction diagram" }, { results: [{ title: "Fraction resource", url: "https://example.com/fractions" }] }) +
          tool("preview", "present_html_preview", { title: "Fraction diagram", html: "<h1>One half</h1><button>Shade half</button>" }, { presented: true }) +
          tool("suggestion", "suggest_next_prompts", { prompts: [followup] }, { presented: true });
      await route.fulfill({ status: 200, contentType: "text/plain; charset=utf-8", body: stream + event("d", { finishReason: "stop" }) });
    } else if (path === "/api/threads" && request.method() === "GET") {
      await route.fulfill({ json: { threads: [] } });
    } else if (path === "/api/threads" && request.method() === "POST") {
      await route.fulfill({ json: { remoteId: "test-thread" } });
    } else if (path.endsWith("/history") && request.method() === "GET") {
      await route.fulfill({ json: { messages: [] } });
    } else {
      await route.fulfill({ json: {} });
    }
  });
  await page.route("https://*.scf.auiusercontent.com/**", (route) => route.fulfill({
    contentType: "text/html",
    body: `<script>addEventListener('message', e => { const port = e.ports[0]; document.open(); document.write(new TextDecoder().decode(e.data.body)); document.close(); port.postMessage({type:'msg'}); });</script>`,
  }));

  await page.goto("/");
  await expect(page.getByRole("checkbox")).toHaveCount(0);
  await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
  const searchRequest = page.waitForRequest((request) => new URL(request.url()).pathname === "/api/chat" && request.method() === "POST");
  await page.getByRole("button", { name: "Send message" }).click();
  expect(JSON.stringify((await searchRequest).postDataJSON().messages)).toContain(question);
  await page.getByRole("button", { name: "1 step" }).click();
  await expect(page.getByRole("link", { name: /Fraction resource/ })).toHaveAttribute("href", "https://example.com/fractions");
  const iframe = page.locator('iframe[title="Fraction diagram"]');
  await expect(iframe).toHaveAttribute("sandbox", /allow-scripts/);
  await expect(iframe).toHaveAttribute("sandbox", /allow-same-origin/);
  await expect(iframe).not.toHaveAttribute("sandbox", /allow-top-navigation/);
  await expect(page.frameLocator('iframe[title="Fraction diagram"]').getByRole("heading", { name: "One half" })).toBeVisible();
  await expect(page.getByRole("group", { name: "Suggested follow-ups" }).getByRole("button", { name: followup })).toBeVisible();
  const followupRequest = page.waitForRequest((request) => new URL(request.url()).pathname === "/api/chat" && request.method() === "POST");
  await page.getByRole("button", { name: followup }).click();
  expect(JSON.stringify((await followupRequest).postDataJSON().messages)).toContain(followup);
  await expect(page.getByText("Let's try one more.")).toBeVisible();
});

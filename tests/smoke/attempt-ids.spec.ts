import { expect, test, type Page } from "@playwright/test";

const question = "How can I visualize one half?";
const answer = "Try drawing a fraction bar.";

interface ChatBody {
  request_id: string;
  parentId: string;
  unstable_assistantMessageId: string;
  regenerated_from_message_id?: string;
  messages: { role: string; unstable_id?: string }[];
}

async function ask(page: Page) {
  await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
  await page.getByRole("button", { name: "Send message" }).click();
}

test("Regenerate sends a new attempt linked to the replaced reply", async ({ page }) => {
  const sent: ChatBody[] = [];
  await page.route("**/api/chat", (route) => {
    sent.push(route.request().postDataJSON() as ChatBody);
    return route.continue();
  });
  await page.goto("/");
  await ask(page);
  await expect(page.getByText(answer, { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Regenerate response" }).click();
  await expect.poll(() => sent.length).toBe(2);
  await expect(page.getByText(answer, { exact: true })).toBeVisible();

  const [first, second] = sent;
  expect(first.messages[0].unstable_id).toBe(first.parentId);
  expect(first.regenerated_from_message_id).toBeUndefined();
  expect(second.request_id).not.toBe(first.request_id);
  expect(second.parentId).toBe(first.parentId);
  expect(second.regenerated_from_message_id).toBe(first.unstable_assistantMessageId);
});

test("Retry after a lost connection resends the same attempt", async ({ page }) => {
  const sent: ChatBody[] = [];
  await page.route("**/api/chat", (route) => {
    sent.push(route.request().postDataJSON() as ChatBody);
    return sent.length === 1 ? route.abort("connectionreset") : route.continue();
  });
  await page.goto("/");
  await ask(page);
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByText(answer, { exact: true })).toBeVisible();

  expect(sent).toHaveLength(2);
  expect(sent[1].request_id).toBe(sent[0].request_id);
  expect(sent[1].regenerated_from_message_id).toBeUndefined();
});

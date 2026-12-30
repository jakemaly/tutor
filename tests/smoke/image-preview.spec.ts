import { expect, test } from "@playwright/test";

const image = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC", "base64");

test("image upload remains visible after sending and restoring a thread", async ({ page }) => {
  await page.goto("/");
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Attach a PDF or image" }).click();
  const upload = page.waitForResponse((response) => response.request().method() === "PUT" && new URL(response.url()).pathname.startsWith("/api/attachments/"));
  await (await chooser).setFiles({ name: "diagram.png", mimeType: "image/png", buffer: image });
  expect((await upload).ok()).toBe(true);
  const preview = page.getByRole("button", { name: "Enlarge diagram.png" });
  await expect(preview).toBeVisible();
  await expect(preview.locator("img")).toHaveJSProperty("naturalWidth", 1);
  await preview.click();
  await expect(page.getByRole("dialog", { name: "diagram.png" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await page.getByRole("textbox", { name: "Message Tutor" }).fill("Explain this diagram");
  await expect(page.getByRole("button", { name: "Send message" })).toBeEnabled();
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  await expect.poll(async () => {
    const list = await (await page.request.get("/api/threads")).json();
    const id = list.threads[0]?.remoteId;
    if (!id) return false;
    const history = await (await page.request.get(`/api/threads/${id}/history`)).json();
    return history.messages.some((item: { message: { role: string } }) => item.message.role === "user");
  }).toBe(true);
  await expect(preview).toHaveCount(1);
  await expect(preview.locator("img")).toHaveJSProperty("naturalWidth", 1);
  await page.reload();
  const toggle = page.getByRole("button", { name: "Toggle conversation list" });
  if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
  await page.getByText("Explain this diagram", { exact: true }).click();
  await expect(preview).toHaveCount(1);
  await expect(preview.locator("img")).toHaveJSProperty("naturalWidth", 1);
});

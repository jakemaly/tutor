import { expect, test } from "@playwright/test";

test("workspace controls keep chat accessible at phone width", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 700 });
  await page.goto("/");
  const chat = page.getByRole("button", { name: "Chat", exact: true });
  const board = page.getByRole("button", { name: "Whiteboard", exact: true });
  const controls = page.getByRole("group", { name: "Workspace" });
  const controlBox = await controls.boundingBox();
  const newChatBox = await page.getByRole("button", { name: "New chat", exact: true }).boundingBox();
  expect(controlBox && newChatBox).toBeTruthy();
  expect(Math.abs(controlBox!.x + controlBox!.width / 2 - 160)).toBeLessThan(1);
  expect(controlBox!.x + controlBox!.width).toBeLessThanOrEqual(newChatBox!.x);
  await expect(chat).toHaveAttribute("aria-pressed", "true");
  await board.focus();
  await page.keyboard.press("Enter");
  await expect(board).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("region", { name: "Chat" })).toBeVisible();
  await expect(page.locator(".tl-container")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
  await chat.click();
  await expect(chat).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".tl-container")).toHaveCount(0);
});

test("drawings stay with their conversations across switching and reload", async ({ page }) => {
  await page.goto("/");
  const send = async (question: string) => {
    await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
    await page.getByRole("button", { name: "Send message" }).click();
    await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  };
  const draw = async (count = 1) => {
    const canvas = page.locator(".tl-canvas");
    await expect(canvas).toBeVisible();
    const box = await canvas.boundingBox();
    if (!box) throw new Error("Whiteboard canvas has no bounds");
    await page.keyboard.press("d");
    await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.4);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.6, { steps: 8 });
    await page.mouse.up();
    await expect(page.locator(".tl-shape")).toHaveCount(count);
  };
  const selectThread = async (index: number) => {
    const toggle = page.getByRole("button", { name: "Toggle conversation list" });
    if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
    await page.getByRole("button", { name: "How can I visualize one half?", exact: true }).nth(index).click();
  };

  await send("How can I visualize one half?");
  await page.getByRole("button", { name: "Whiteboard", exact: true }).click();
  await draw();
  await page.getByRole("button", { name: "Chat", exact: true }).click();
  await page.getByRole("button", { name: "Whiteboard", exact: true }).click();
  await expect(page.locator(".tl-shape")).toHaveCount(1);

  await page.getByRole("button", { name: "New chat", exact: true }).click();
  await expect(page.locator(".tl-shape")).toHaveCount(0);
  await send("How can I visualize one half?");
  await draw();
  await draw(2);
  await selectThread(1);
  await expect(page.locator(".tl-shape")).toHaveCount(1);
  // tldraw saves up to 350 ms after the last change.
  await page.waitForTimeout(1_000);
  await page.reload();
  await selectThread(1);
  await page.getByRole("button", { name: "Whiteboard", exact: true }).click();
  await expect(page.locator(".tl-shape")).toHaveCount(1);
  await selectThread(0);
  await expect(page.locator(".tl-shape")).toHaveCount(2);
});

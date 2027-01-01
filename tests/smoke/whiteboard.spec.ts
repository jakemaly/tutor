import { expect, test } from "@playwright/test";

test("workspace controls keep chat accessible at phone width", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 700 });
  await page.goto("/");
  const board = page.getByRole("button", { name: "Whiteboard mode", exact: true });
  await expect(board).toHaveAttribute("aria-pressed", "false");
  await board.focus();
  await page.keyboard.press("Enter");
  await expect(board).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("region", { name: "Chat" })).toBeHidden();
  await expect(page.getByRole("textbox", { name: "Ask about the whiteboard" })).toBeVisible();
  await expect(page.locator(".tl-container")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
  const question = page.getByRole("textbox", { name: "Ask about the whiteboard" });
  await question.fill("How can I visualize one half?");
  await question.press("Enter");
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Hide chat" }).click();
  await expect(question).toBeVisible();
  await page.getByRole("button", { name: "Show chat" }).click();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  await board.click();
  await expect(board).toHaveAttribute("aria-pressed", "false");
  await expect(page.locator(".tl-container")).toBeHidden();
  const draft = page.getByRole("textbox", { name: "Message Tutor" });
  await draft.click();
  await page.keyboard.type("draw a triangle");
  await expect(draft).toHaveValue("draw a triangle");
});

test("drawings stay with their conversations across switching and reload", async ({ page }) => {
  await page.goto("/");
  const send = async (question: string) => {
    await page.getByRole("textbox", { name: "Message Tutor" }).fill(question);
    await page.getByRole("button", { name: "Send message" }).click();
    await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  };
  const draw = async (count = 1) => {
    const canvas = page.locator(".tl-canvas:visible");
    await expect(canvas).toBeVisible();
    const box = await canvas.boundingBox();
    if (!box) throw new Error("Whiteboard canvas has no bounds");
    await page.keyboard.press("d");
    await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.4);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.6, { steps: 8 });
    await page.mouse.up();
    await expect(page.locator(".tl-shape:visible")).toHaveCount(count);
  };
  const selectThread = async (index: number) => {
    const toggle = page.getByRole("button", { name: "Toggle conversation list" });
    if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
    await page.getByRole("button", { name: "How can I visualize one half?", exact: true }).nth(index).click();
  };

  await send("How can I visualize one half?");
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await expect(page.getByRole("region", { name: "Chat" })).toBeHidden();
  await draw();
  const canvas = await page.locator(".tl-canvas:visible").elementHandle();
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await expect(page.locator(".tl-shape:visible")).toHaveCount(1);
  expect(await canvas!.evaluate((element) => element === document.querySelector(".tl-canvas"))).toBe(true);

  await page.getByRole("button", { name: "New chat", exact: true }).click();
  await expect(page.locator(".tl-shape:visible")).toHaveCount(0);
  await expect(page.getByRole("region", { name: "Chat" })).toBeHidden();
  await page.getByRole("textbox", { name: "Ask about the whiteboard" }).fill("How can I visualize one half?");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Hide chat" }).click();
  await draw();
  await draw(2);
  await selectThread(1);
  await expect(page.locator(".tl-shape:visible")).toHaveCount(1);
  expect(await canvas!.evaluate((element) => element.isConnected && element.getBoundingClientRect().width > 0)).toBe(true);
  await expect(page.locator(".tl-canvas:visible")).toHaveCount(1);
  await expect(page.locator(".whiteboard-ask")).toHaveCount(1);
  await expect(page.getByRole("button", { name: "Show chat" })).toHaveCount(0);
  // tldraw saves up to 350 ms after the last change.
  await page.waitForTimeout(1_000);
  await page.reload();
  await selectThread(1);
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await expect(page.locator(".tl-shape:visible")).toHaveCount(1);
  await selectThread(0);
  await expect(page.locator(".tl-shape:visible")).toHaveCount(2);
  await page.getByRole("button", { name: "New chat", exact: true }).click();
  await expect(page.locator(".tl-shape:visible")).toHaveCount(0);
  await expect(page.locator(".tl-container")).toHaveCount(2);
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await expect(page.locator(".tl-container")).toHaveCount(1);
});

test("board code loads while the conversation is being saved", async ({ page }) => {
  let release!: () => void;
  const saved = new Promise<void>((resolve) => { release = resolve; });
  await page.route("**/api/threads", async (route) => {
    if (route.request().method() === "POST") await saved;
    await route.continue();
  });
  await page.goto("/");
  const loading = page.waitForRequest(/\/whiteboard-panel-.*\.js$/, { timeout: 4000 });
  try {
    await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
    await loading;
    await expect(page.locator(".tl-canvas:visible")).toHaveCount(0);
  } finally {
    release();
  }
  await expect(page.locator(".tl-canvas:visible")).toBeVisible();
});

test("panning moves the dot layer without regenerating its pattern", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  const dots = page.locator(".whiteboard-dots");
  await expect(dots).toBeVisible();
  const pattern = await dots.innerHTML();
  const position = () => dots.evaluate((element) => getComputedStyle(element).transform);
  const before = await position();
  await page.keyboard.press("h");
  await page.mouse.move(350, 280);
  await page.mouse.down();
  await page.mouse.move(481, 370, { steps: 12 });
  await page.mouse.up();
  await expect.poll(position).not.toBe(before);
  expect(await dots.innerHTML()).toBe(pattern);
});

test("replies float above a reusable bottom composer", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await expect(page.locator(".tl-canvas:visible")).toBeVisible();
  const question = page.getByRole("textbox", { name: "Ask about the whiteboard" });
  await question.fill("How can I visualize one half?");
  const chat = page.getByRole("region", { name: "Chat" });
  await expect(chat).toBeHidden();
  await expect(page.locator(".tl-canvas")).toHaveCSS("width", `${page.viewportSize()!.width}px`);
  await question.press("Enter");
  await expect(chat).toContainText("Try drawing a fraction bar.");
  await expect(chat.getByText("Tutor can make mistakes.")).toBeVisible();
  await expect(page.locator(".tl-canvas")).toHaveCSS("width", `${page.viewportSize()!.width}px`);
  await expect(question).toBeVisible();
  const reply = (await chat.boundingBox())!;
  expect(reply.y + reply.height).toBeLessThanOrEqual((await question.boundingBox())!.y);
  await question.fill("How can I visualize one half?");
  await question.press("Enter");
  await expect(chat.getByText("Try drawing a fraction bar.", { exact: true })).toHaveCount(2);
});

test("asking about selected work sends its preview and keeps the drawing centered", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  const canvas = page.locator(".tl-canvas");
  await expect(page.locator(".whiteboard-ask")).toBeVisible();
  await page.keyboard.press("r");
  const bounds = (await canvas.boundingBox())!;
  await page.mouse.click(bounds.width / 2, bounds.y + bounds.height / 2);
  await page.keyboard.press("Control+a");
  const question = page.getByRole("textbox", { name: "Question about the selected whiteboard area" });
  await question.fill("Explain this diagram");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Try drawing a fraction bar.", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Enlarge whiteboard-selection.png" })).toBeVisible();
  const centerOffset = async () => {
    const shape = (await page.locator(".tl-shape").first().boundingBox())!;
    return Math.abs(shape.x + shape.width / 2 - (await canvas.boundingBox())!.width / 2);
  };
  await expect.poll(centerOffset).toBeLessThan(5);
  await page.getByRole("button", { name: "Hide chat" }).click();
  await expect.poll(centerOffset).toBeLessThan(5);
});

test("keyboard shortcuts work after the whiteboard is closed and reopened", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await expect(page.locator(".tl-canvas")).toBeVisible();
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await page.locator(".tl-canvas").click();
  await page.keyboard.press("d");
  await expect(page.getByTestId("tools.draw")).toHaveAttribute("aria-pressed", "true");
});

test("keys pressed after clicking a reply do not change the drawing", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  const question = page.getByRole("textbox", { name: "Ask about the whiteboard" });
  await question.fill("How can I visualize one half?");
  await question.press("Enter");
  const reply = page.getByText("Try drawing a fraction bar.", { exact: true });
  await expect(reply).toBeVisible();
  await page.locator(".tl-canvas").click({ position: { x: 150, y: 150 } });
  await page.keyboard.press("r");
  await page.locator(".tl-canvas").click({ position: { x: 150, y: 150 } });
  await expect(page.locator(".tl-shape")).toHaveCount(1);
  await reply.click();
  await page.keyboard.press("Delete");
  await expect(page.locator(".tl-shape")).toHaveCount(1);
});

test("the phone chat list covers the whiteboard tools", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 800 });
  await page.goto("/");
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  const tools = (await page.getByRole("button", { name: "Tools", exact: true }).boundingBox())!;
  await page.getByRole("button", { name: "Toggle conversation list" }).click();
  await expect.poll(() => page.evaluate(
    ([x, y]) => Boolean(document.elementFromPoint(x, y)?.closest(".whiteboard-panel")),
    [tools.x + tools.width / 2, tools.y + tools.height / 2],
  )).toBe(false);
});

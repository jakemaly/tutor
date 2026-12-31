import { expect, test } from "@playwright/test";

async function centreY(box: { y: number; height: number } | null) {
  if (!box) throw new Error("missing bounding box");
  return box.y + box.height / 2;
}

async function expectCentresAligned(page: import("@playwright/test").Page, input: import("@playwright/test").Locator, buttons: import("@playwright/test").Locator[]) {
  const inputBox = await input.boundingBox();
  expect(inputBox).not.toBeNull();
  const inputCentre = await centreY(inputBox);
  for (const button of buttons) {
    const box = await button.boundingBox();
    expect(box).not.toBeNull();
    expect(Math.abs((await centreY(box)) - inputCentre)).toBeLessThanOrEqual(1);
  }
}

test("chat composer centres align in single-row and multi-line layouts", async ({ page }) => {
  await page.goto("/");
  const input = page.getByRole("textbox", { name: "Message Tutor" });
  await expect(input).toBeVisible();
  await expectCentresAligned(page, input, [
    page.getByRole("button", { name: "Attach a PDF or image" }),
    page.getByRole("button", { name: "Whiteboard mode", exact: true }),
    page.getByRole("button", { name: "Send message" }),
  ]);
  const singleHeight = (await input.boundingBox())!.height;
  await input.click();
  await page.keyboard.type("first line");
  await page.keyboard.press("Shift+Enter");
  await page.keyboard.type("second line");
  await expect.poll(async () => (await input.boundingBox())?.height ?? 0).toBeGreaterThan(singleHeight);
  await expectCentresAligned(page, input, [
    page.getByRole("button", { name: "Attach a PDF or image" }),
    page.getByRole("button", { name: "Whiteboard mode", exact: true }),
    page.getByRole("button", { name: "Send message" }),
  ]);
});

test("whiteboard composer centres align in single-row and multi-line layouts", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  const input = page.getByRole("textbox", { name: "Ask about the whiteboard" });
  await expect(input).toBeVisible();
  const buttons = page.locator(".whiteboard-ask-row button");
  await expect(buttons.first()).toBeVisible();
  await expectCentresAligned(page, input, await buttons.all());
  const singleHeight = (await input.boundingBox())!.height;
  await input.click();
  await page.keyboard.type("first line");
  await page.keyboard.press("Shift+Enter");
  await page.keyboard.type("second line");
  await expect.poll(async () => (await input.boundingBox())?.height ?? 0).toBeGreaterThan(singleHeight);
  await expectCentresAligned(page, input, await page.locator(".whiteboard-ask-row button").all());
});

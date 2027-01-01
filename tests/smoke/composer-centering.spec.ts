import { expect, test, type Locator } from "@playwright/test";

const middle = async (target: Locator) => {
  const box = (await target.boundingBox())!;
  return box.y + box.height / 2;
};

for (const { mode, field } of [
  { mode: "chat", field: "Message Tutor" },
  { mode: "whiteboard", field: "Ask about the whiteboard" },
]) {
  test(`${mode} composer controls stay centred on a growing input`, async ({ page }) => {
    await page.goto("/");
    if (mode === "whiteboard") await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
    const input = page.getByRole("textbox", { name: field });
    await expect(input).toBeVisible();
    const buttons = page.locator(".aui-composer-stack button, .whiteboard-ask-row button");
    const expectCentred = async () => {
      expect(await buttons.count()).toBeGreaterThanOrEqual(2);
      for (const button of await buttons.all()) expect(Math.abs(await middle(button) - await middle(input))).toBeLessThanOrEqual(1);
    };
    await expectCentred();
    const singleLine = (await input.boundingBox())!.height;
    await input.fill("first line");
    await input.press("Shift+Enter");
    await input.pressSequentially("second line");
    await expect.poll(async () => (await input.boundingBox())!.height).toBeGreaterThan(singleLine);
    await expectCentred();
  });
}

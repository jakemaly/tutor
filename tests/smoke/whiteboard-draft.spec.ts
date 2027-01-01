import { expect, test } from "@playwright/test";

test("unsent whiteboard question and attachment survive hiding the board", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  const input = page.getByRole("textbox", { name: "Ask about the whiteboard" });
  await expect(input).toBeVisible();
  await input.fill("unsent whiteboard question");
  await page.locator(".whiteboard-ask input[type='file']").setInputFiles({
    name: "note.png",
    mimeType: "image/png",
    buffer: Buffer.from([137, 80, 78, 71]),
  });
  await expect(page.getByText("note.png")).toBeVisible();
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await expect(page.getByRole("textbox", { name: "Ask about the whiteboard" })).toBeHidden();
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  await expect(input).toBeVisible();
  await expect(input).toHaveValue("unsent whiteboard question");
  await expect(page.getByText("note.png")).toBeVisible();

  await page.getByRole("button", { name: "Incognito" }).click();
  await expect(page.getByText(/Incognito: not saved/)).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Ask about the whiteboard" })).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Ask about the whiteboard" })).toHaveValue("");
  await page.getByRole("textbox", { name: "Ask about the whiteboard" }).fill("incognito draft");
  await page.locator(".whiteboard-ask input[type='file']").setInputFiles({
    name: "private.png",
    mimeType: "image/png",
    buffer: Buffer.from([137, 80, 78, 71]),
  });
  await expect(page.getByText("private.png")).toBeVisible();
  await page.getByRole("button", { name: "Exit incognito" }).click();
  await expect(page.getByRole("textbox", { name: "Ask about the whiteboard" })).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Ask about the whiteboard" })).toHaveValue("unsent whiteboard question");
  await expect(page.getByText("private.png")).toHaveCount(0);
  await page.getByRole("button", { name: "Incognito" }).click();
  await expect(page.getByRole("textbox", { name: "Ask about the whiteboard" })).toHaveValue("");
  await expect(page.getByText("private.png")).toHaveCount(0);
});

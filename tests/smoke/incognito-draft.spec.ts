import { expect, test } from "@playwright/test";

const image = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC", "base64");

test("incognito whiteboard draft does not survive exit or re-entry", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Incognito" }).click();
  await expect(page.getByText(/Incognito: not saved/)).toBeVisible();
  await page.getByRole("button", { name: "Whiteboard mode", exact: true }).click();
  const input = page.getByRole("textbox", { name: "Ask about the whiteboard" });
  await expect(input).toBeVisible();
  await input.fill("private question");
  await page.locator(".whiteboard-ask input[type='file']").setInputFiles({
    name: "private.png",
    mimeType: "image/png",
    buffer: image,
  });
  await expect(page.getByRole("button", { name: "Enlarge private.png" })).toBeVisible();

  await page.getByRole("button", { name: "Exit incognito" }).click();
  await expect(input).toBeVisible();
  await expect(input).toHaveValue("");
  await expect(page.getByRole("button", { name: "Enlarge private.png" })).toHaveCount(0);

  await page.getByRole("button", { name: "Incognito" }).click();
  await expect(input).toBeVisible();
  await expect(input).toHaveValue("");
  await expect(page.getByRole("button", { name: "Enlarge private.png" })).toHaveCount(0);
});

test("incognito main composer draft does not survive exit", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Incognito" }).click();
  await expect(page.getByText(/Incognito: not saved/)).toBeVisible();
  const input = page.getByRole("textbox", { name: "Message Tutor" });
  await expect(input).toBeVisible();
  await input.fill("private main question");
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Attach a PDF or image" }).click();
  await (await chooser).setFiles({ name: "private-main.png", mimeType: "image/png", buffer: image });
  await expect(page.getByRole("button", { name: "Enlarge private-main.png" })).toBeVisible();
  await page.getByRole("button", { name: "Exit incognito" }).click();
  await expect(input).toBeVisible();
  await expect(input).toHaveValue("");
  await expect(page.getByRole("button", { name: "Enlarge private-main.png" })).toHaveCount(0);
});

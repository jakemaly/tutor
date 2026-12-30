import { expect, test } from "@playwright/test";

test("practice recovers a lost response, completes, and stays private", async ({ page, browser }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "My learning" }).click();
  const panel = page.getByRole("region", { name: "My learning" });
  await expect(panel.getByText("Solve for x: 2x + 3 = 11")).toBeVisible();

  let lost = false;
  const submissions: { id: string; item_id: string }[] = [];
  await page.route("**/api/learning/attempts", async (route) => {
    submissions.push(route.request().postDataJSON());
    if (!lost) {
      lost = true;
      const response = await route.fetch();
      expect(response.ok()).toBe(true);
      await route.abort();
    } else {
      await route.continue();
    }
  });
  await panel.getByLabel("Answer").fill("4");
  await panel.getByRole("button", { name: "Submit" }).click();
  await panel.getByRole("button", { name: "Retry submission" }).click();
  await expect(panel.getByRole("status")).toHaveText("Correct · First unaided attempt");
  expect(submissions[1]).toEqual(submissions[0]);
  await panel.getByText("Practice history", { exact: true }).click();
  await expect(panel.getByText("Solve for x: 2x + 3 = 11", { exact: false }).last()).toBeVisible();
  await panel.getByRole("button", { name: "Next practice" }).click();
  await expect(panel.getByText("Solve for x: 3x - 5 = 16")).toBeVisible();
  await panel.getByRole("button", { name: "Help" }).click();
  await panel.getByLabel("Answer").fill("7");
  await panel.getByRole("button", { name: "Submit" }).click();
  await expect(panel.getByRole("status")).toHaveText("Correct · Help used");
  expect(submissions[2].id).not.toBe(submissions[0].id);
  await panel.getByRole("button", { name: "Next practice" }).click();
  await panel.getByRole("button", { name: "Skip" }).click();
  await expect(panel.getByRole("status")).toHaveText("Skipped");
  await panel.getByRole("button", { name: "Next practice" }).click();
  await expect(panel.getByText("You've completed the practice set.")).toBeVisible();
  await expect(panel.getByRole("button", { name: "Solve for x: 3x - 4 = 14" })).toBeVisible();
  await expect(panel.getByRole("button", { name: "Solve for x: 5x + 3 = 28" })).toBeVisible();

  await page.reload();
  await page.getByRole("button", { name: "My learning" }).click();
  await panel.getByText("Practice history", { exact: true }).click();
  await expect(panel.getByText("Solve for x: 3x - 5 = 16", { exact: false })).toBeVisible();
  await expect(panel.getByText("Solve for x: 5x + 2 = 17", { exact: false })).toBeVisible();
  await panel.getByRole("button", { name: "Solve for x: 3x - 4 = 14" }).click();
  await panel.getByLabel("Answer").fill("6");
  await panel.getByRole("button", { name: "Submit" }).click();
  await expect(panel.getByRole("status")).toHaveText("Correct · First unaided attempt");
  await panel.getByRole("button", { name: "Next practice" }).click();
  await expect(panel.getByRole("button", { name: "Solve for x: 3x - 4 = 14" })).toHaveCount(0);
  const other = await browser.newContext();
  try {
    const otherPage = await other.newPage();
    await otherPage.goto("/");
    await otherPage.getByRole("button", { name: "My learning" }).click();
    await otherPage.getByText("Practice history", { exact: true }).click();
    await expect(otherPage.getByText("No saved attempts yet.")).toBeVisible();
    await expect(otherPage.getByText("Solve for x: 2x + 3 = 11")).toBeVisible();
  } finally {
    await other.close();
  }
});

for (const width of [320, 390, 1280]) {
  test(`learning controls work at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/");
    await page.getByRole("button", { name: "My learning" }).click();
    const panel = page.getByRole("region", { name: "My learning" });
    await expect(panel.getByLabel("Answer")).toBeVisible();
    expect(await panel.evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(true);
    await panel.getByLabel("Answer").fill("4");
    await panel.getByLabel("Answer").press("Enter");
    await expect(panel.getByRole("status")).toContainText("Correct");
    await panel.getByText("Practice history", { exact: true }).click();
    await expect(panel.getByText("Solve for x: 2x + 3 = 11", { exact: false }).last()).toBeVisible();
    await panel.getByRole("button", { name: "Delete practice history" }).click();
    await expect(panel.getByText("Delete all practice history?")).toBeVisible();
    await panel.getByRole("button", { name: "Cancel" }).click();
    await expect(panel.getByText("Delete all practice history?")).toHaveCount(0);
    await panel.getByRole("button", { name: "Delete practice history" }).click();
    await panel.getByRole("button", { name: "Confirm delete" }).click();
    await expect(panel.getByText("No saved attempts yet.")).toBeVisible();
  });
}

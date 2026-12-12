import { mkdir, writeFile } from "node:fs/promises";

import { expect, test } from "@playwright/test";

const OUT = "../artifacts/drive";
const HANDBOOK = "../samples/acme-employee-handbook.md";

test("chat, memory and documents work end to end", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("All systems ok")).toBeVisible();

  await page.getByRole("textbox", { name: "Message" }).fill("Hello from the driver");
  await page.getByRole("textbox", { name: "Message" }).press("Enter");
  await expect(page.getByText("(fake model) You said: Hello from the driver")).toBeVisible();
  await expect(page.getByText(/\d+ in · \d+ out tokens/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Hello from the driver", exact: true })).toBeVisible();

  await page.getByRole("button", { name: "Memory" }).click();
  await page.getByRole("textbox", { name: "New memory" }).fill("I prefer metric units");
  await page.getByRole("button", { name: "Remember" }).click();
  await expect(page.getByText("I prefer metric units")).toBeVisible();
  const searched = page.waitForResponse((r) => r.url().includes("/api/memories?q=") && r.ok());
  await page.getByRole("searchbox").fill("metric units");
  await searched;
  await expect(page.getByText("I prefer metric units")).toBeVisible();

  await page.getByRole("button", { name: "Documents" }).click();
  await page.locator('input[type="file"]').setInputFiles(HANDBOOK);
  const row = page.getByRole("listitem").filter({ hasText: "acme-employee-handbook.md" });
  await expect(row.getByText("Ready")).toBeVisible({ timeout: 30_000 });

  await page.getByRole("button", { name: "Chat", exact: true }).click();
  await page.getByRole("button", { name: "Hello from the driver", exact: true }).click();
  await expect(page.getByText("(fake model) You said: Hello from the driver")).toBeVisible();

  await mkdir(OUT, { recursive: true });
  await writeFile(`${OUT}/snapshot.yml`, await page.locator("body").ariaSnapshot());
  await page.screenshot({ path: `${OUT}/screenshot.png`, fullPage: true });
});

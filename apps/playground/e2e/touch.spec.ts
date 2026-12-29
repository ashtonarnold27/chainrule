import { expect, test, type Page } from "@playwright/test";

// The playground under a finger, on phones. The other tests use a mouse.
test.beforeEach(({ page }) => {
  page.on("pageerror", (error) => {
    throw error;
  });
});

const tapAt = async (page: Page, selector: string, x: number, y: number): Promise<void> => {
  await page.locator(selector).tap({ position: { x, y } });
};

test("shapes: tap a neuron to look into it, and tap to add points", async ({ page }) => {
  await page.goto("./#shapes");
  await page.getByRole("button", { name: "Layer 1, neuron 2" }).tap();
  await expect(page.getByText("Layer 1, neuron 2", { exact: true })).toBeVisible();
  await page.getByRole("radio", { name: "Draw my own" }).tap();
  await tapAt(page, ".field", 30, 200);
  await page.getByRole("button", { name: "Cool points" }).tap();
  await tapAt(page, ".field", 200, 30);
  await expect(page.locator("dt", { hasText: "Right on its own points" }).locator("xpath=../dd")).toHaveText("100%", { timeout: 40_000 });
});

test("digits: a finger draws and does not scroll the page", async ({ page, browserName }) => {
  await page.goto("./#digits");
  await page.getByRole("button", { name: "Clear" }).tap();
  const pad = page.getByRole("img", { name: "Draw a digit here" });
  await pad.scrollIntoViewIfNeeded();
  const inked = (): Promise<number> =>
    pad.evaluate((canvas: HTMLCanvasElement) => {
      const { data } = canvas.getContext("2d")!.getImageData(0, 0, canvas.width, canvas.height);
      return data.filter((v, i) => i % 4 === 3 && v > 128).length;
    });
  await pad.tap();
  // A dot as wide as the pen.
  await expect.poll(inked).toBeGreaterThan(200);
  if (browserName !== "chromium") return; // Only Chromium's tools can drag a finger.
  const dot = await inked();
  const { x, y } = (await pad.boundingBox())!;
  const scroll = await page.evaluate(() => scrollY);
  const tools = await page.context().newCDPSession(page);
  const touch = (type: "touchStart" | "touchMove" | "touchEnd", down: number) =>
    tools.send("Input.dispatchTouchEvent", { type, touchPoints: type === "touchEnd" ? [] : [{ x: x + 60, y: y + down }] });
  await touch("touchStart", 40);
  for (let down = 50; down <= 200; down += 10) await touch("touchMove", down);
  await touch("touchEnd", 200);
  await expect.poll(inked).toBeGreaterThan(dot + 2000);
  expect(await page.evaluate(() => scrollY)).toBe(scroll);
});

test("handwriting: it trains, and writes what is typed", async ({ page }) => {
  await page.goto("./#handwriting");
  await page.getByRole("button", { name: "Train", exact: true }).tap();
  await page.getByLabel("Write this number").fill("70");
  await expect(page.getByRole("img", { name: /^A written/ })).toHaveCount(2);
  await page.getByRole("button", { name: "Watch it appear" }).tap();
  await expect(page.getByText("Its handwriting")).toBeVisible({ timeout: 10_000 });
});

test("text, optimizers and calculus answer to taps", async ({ page }) => {
  await page.goto("./#text");
  await page.getByLabel(/Look inside/).fill("My lord");
  await page.getByRole("button", { name: "Position 2, y" }).tap();
  await expect(page.getByText("After “My” it expects")).toBeVisible();
  await page.goto("./#optimizers");
  const before = await page.locator(".ground").textContent();
  await tapAt(page, ".map", 120, 40);
  await expect(page.locator(".ground")).not.toHaveText(before!);
  await page.goto("./#calculus");
  await page.getByLabel("f =").fill("x * y");
  await expect(page.locator(".vertex")).toHaveCount(3);
});

test("everything to tap is big enough, in every lab", async ({ page }) => {
  await page.goto("./");
  for (const lab of ["Shapes", "Digits", "Handwriting", "Text", "Lookup", "Addition", "Optimizers", "Calculus"]) {
    await page.getByRole("navigation").getByRole("link", { name: lab }).tap();
    await expect(page.getByRole("main", { name: `${lab} lab` }).getByRole("heading", { level: 1 })).toBeVisible();
    await page.waitForTimeout(500);
    // 24 pixels is what the accessibility guidelines (WCAG 2.2, 2.5.8) ask for. Letters of a text
    // stand side by side like links in a sentence, which the guidelines leave out.
    const small = await page.locator("button, input:not([type=radio]), a, summary, .choice label").evaluateAll((all) =>
      all.flatMap((e) => {
        const { width, height } = e.getBoundingClientRect();
        if (width === 0 || e.closest(".letters, footer")) return [];
        const target = e.closest("label") ?? e;
        const box = target.getBoundingClientRect();
        return Math.min(box.width, box.height) < 24 ? [`${e.getAttribute("aria-label") ?? e.textContent} ${width.toFixed()}x${height.toFixed()}`] : [];
      }));
    expect(small, lab).toEqual([]);
  }
});

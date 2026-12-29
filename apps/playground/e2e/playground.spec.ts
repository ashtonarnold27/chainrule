import { expect, test, type Page } from "@playwright/test";

// Nothing may fail quietly in the background of any test.
test.beforeEach(({ page }) => {
  page.on("pageerror", (error) => {
    throw error;
  });
});

const figure = (page: Page, name: string) => page.locator("dt", { hasText: name }).locator("xpath=../dd");
const percentOf = async (page: Page, name: string): Promise<number> =>
  Number.parseFloat((await figure(page, name).textContent())!);

test("shapes: the network learns the spirals by itself", async ({ page }) => {
  await page.goto("./");
  await expect.poll(() => percentOf(page, "Right on unseen points"), { timeout: 45_000 }).toBeGreaterThan(90);
  await page.getByRole("button", { name: "Pause" }).click();
  await expect(page.getByRole("button", { name: "Continue" })).toBeVisible();
});

test("shapes: the network can be reshaped, looked into and restarted", async ({ page }) => {
  await page.goto("./#shapes");
  await page.getByRole("button", { name: "More layers" }).click();
  await expect(page.getByRole("button", { name: "Layer 4, neuron 6" })).toBeVisible();
  await page.getByRole("button", { name: "Fewer neurons in layer 4" }).click();
  await expect(page.getByRole("button", { name: "Layer 4, neuron 6" })).toHaveCount(0);
  await page.getByRole("button", { name: "Layer 1, neuron 2" }).hover();
  await expect(page.getByText("Layer 1, neuron 2", { exact: true })).toBeVisible();
  // Still running after three restarts, and nothing complained.
  await expect(page.locator(".progress")).toContainText("a second");
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.getByRole("button", { name: "Pause" }).click();
  await page.getByRole("button", { name: "Start over" }).click();
  await expect(page.locator(".progress")).toHaveText("0 steps");
  await page.getByRole("button", { name: "One step" }).click();
  await expect(page.locator(".progress")).toHaveText("1 step");
});

test("shapes: it learns points drawn by hand", async ({ page }) => {
  await page.goto("./");
  await page.getByRole("radio", { name: "Draw my own" }).check();
  await page.locator(".field").click({ position: { x: 40, y: 330 } });
  await page.getByRole("button", { name: "Cool points" }).click();
  await page.locator(".field").click({ position: { x: 330, y: 40 } });
  await expect(figure(page, "Right on its own points")).toHaveText("100%", { timeout: 30_000 });
});

test("digits: it learns to read, and reads handwriting", async ({ page }) => {
  await page.goto("./#digits");
  await page.getByRole("button", { name: "Train", exact: true }).click();
  await expect.poll(() => percentOf(page, "Right on 1,000 unseen digits"), { timeout: 50_000 }).toBeGreaterThan(88);
  // A one: a single stroke, drawn off-centre.
  await page.getByRole("button", { name: "Clear" }).click();
  const pad = (await page.getByRole("img", { name: "Draw a digit here" }).boundingBox())!;
  await page.mouse.move(pad.x + 70, pad.y + 40);
  await page.mouse.down();
  await page.mouse.move(pad.x + 66, pad.y + 190, { steps: 12 });
  await page.mouse.up();
  // The network gets the stroke 20 pixels tall, whatever size it was drawn.
  const inked = () => page.getByRole("img", { name: "What the network is looking at" }).evaluate((canvas: HTMLCanvasElement) => {
    const { data } = canvas.getContext("2d")!.getImageData(0, 0, 28, 28);
    const background = data[0]!;
    return Array.from({ length: 28 }, (_, y) => y).filter((y) =>
      Array.from({ length: 28 }, (_, x) => Math.abs(data[(y * 28 + x) * 4]! - background) > 100).some(Boolean)).length;
  });
  await expect.poll(inked).toBeGreaterThanOrEqual(19);
  await expect(page.locator(".guesses .best b")).toHaveText("1");
  await page.getByLabel("Show which ink decides").check();
  await expect(page.getByText("What counts for and against a 1")).toBeVisible();
  await page.getByRole("button", { name: /read as/ }).first().click();
});

test("digits: a stroke survives the page falling behind the pen", async ({ page }) => {
  await page.goto("./#digits");
  const rows = await page.getByRole("img", { name: "Draw a digit here" }).evaluate(async (canvas: HTMLCanvasElement) => {
    const { x, y } = canvas.getBoundingClientRect();
    const pen = (type: string, down: number) =>
      canvas.dispatchEvent(new PointerEvent(type, { bubbles: true, pointerId: 1, buttons: 1, clientX: x + 70, clientY: y + down }));
    canvas.setPointerCapture = () => {}; // Made-up pointers cannot be captured.
    // Messages let the next move in between a render and its effects.
    const channel = new MessageChannel();
    channel.port1.start();
    pen("pointerdown", 40);
    for (let down = 45; down <= 190; down += 5) {
      pen("pointermove", down);
      await new Promise((resolve) => {
        channel.port1.addEventListener("message", resolve, { once: true });
        channel.port2.postMessage(null);
      });
    }
    pen("pointerup", 190);
    await new Promise((resolve) => setTimeout(resolve, 200));
    const { data, width, height } = canvas.getContext("2d")!.getImageData(0, 0, canvas.width, canvas.height);
    return Array.from({ length: height }, (_, row) => row).filter((row) => data[(row * width + Math.round((70 / 236) * width)) * 4 + 3]! > 128).length;
  });
  expect(rows).toBeGreaterThan(140);
});

test("handwriting: it learns to write the number asked for", async ({ page }) => {
  await page.goto("./#handwriting");
  await page.getByRole("button", { name: "Train", exact: true }).click();
  const read = async (): Promise<number> => Number.parseInt((await figure(page, "Read as the digit asked for").textContent())!, 10);
  await expect.poll(read, { timeout: 55_000 }).toBeGreaterThan(25);
  await page.getByLabel("Write this number").fill("3a1");
  await expect(page.getByLabel("Write this number")).toHaveValue("31");
  await expect(page.getByRole("img", { name: /^A written/ })).toHaveCount(2);
  await page.getByRole("slider", { name: "From noise to digit", exact: true }).fill("0");
  await expect(page.getByText("Pure noise")).toBeVisible();
  await page.getByRole("slider", { name: "Steps from noise to digit" }).fill("0");
  await expect(page.getByText("In a single step")).toBeVisible();
});

test("training goes on alone when helper threads cannot start", async ({ page }) => {
  await page.route(/worker-.*js/, async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, body: (await response.text()).replace("helper-", "missing-") });
  });
  await page.goto("./#digits");
  await page.getByRole("button", { name: "Train", exact: true }).click();
  await expect(page.locator(".progress")).toHaveText(/^[1-9]\d+ steps/, { timeout: 20_000 });
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("text: it writes, improves and shows its attention", async ({ page }) => {
  await page.goto("./#text");
  await page.getByRole("button", { name: "Train", exact: true }).click();
  await expect(page.locator(".writing li").first()).toBeVisible({ timeout: 30_000 });
  await page.getByLabel(/Look inside/).fill("My lord");
  await expect(page.locator(".letters button")).toHaveCount(7);
  await page.getByRole("button", { name: "Position 2, y" }).hover();
  await expect(page.getByText("After “My” it expects")).toBeVisible();
  await page.getByRole("button", { name: "Layer 2, head 3" }).click();
  await expect(page.getByRole("button", { name: "Layer 2, head 3" })).toHaveAttribute("aria-pressed", "true");
});

test("text: it can be taught something else", async ({ page }) => {
  await page.goto("./#text");
  const learn = page.getByRole("button", { name: "Learn this" });
  await page.getByLabel("Teach it something else").fill("too short");
  await expect(learn).toBeDisabled();
  await page.getByLabel("Teach it something else").fill("abc ".repeat(800));
  await learn.click();
  await page.getByLabel(/Look inside/).fill("abc xyz");
  // Letters that the new text never used are not in its vocabulary.
  await expect(page.locator(".letters button")).toHaveCount(4);
});

test("lookup: it learns to look things up, and heads can be removed", async ({ page }) => {
  await page.goto("./#lookup");
  await page.getByLabel("Write a word").fill("abc-def-gh abc");
  await expect(page.getByLabel("Write a word")).toHaveValue("ABCDEFGHABC");
  await page.getByRole("button", { name: "Train", exact: true }).click();
  await expect.poll(() => percentOf(page, "Right where a row repeats"), { timeout: 55_000 }).toBeGreaterThan(50);
  await page.getByRole("button", { name: "Layer 1, head 3" }).click();
  await page.getByRole("button", { name: "Remove this head" }).click();
  await expect(page.getByRole("button", { name: "Layer 1, head 3, removed" })).toBeVisible();
  await expect(page.getByText("Without the removed head")).toBeVisible();
  await page.getByRole("radio", { name: "One" }).check();
  await expect(page.getByText("Layer 2", { exact: true })).toHaveCount(0);
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("optimizers: the race runs, and starts where you click", async ({ page }) => {
  await page.goto("./#optimizers");
  await page.getByRole("radio", { name: "Saddle" }).check();
  await expect(page.getByText("like a saddle")).toBeVisible();
  await expect(page.locator(".progress")).toHaveText(/^[1-9]\d* steps/);
  const before = await page.locator(".ground").textContent();
  await page.locator(".map").click({ position: { x: 300, y: 60 } });
  await expect(page.locator(".ground")).not.toHaveText(before!);
});

test("calculus: a formula becomes a graph with the right derivatives", async ({ page }) => {
  await page.goto("./#calculus");
  await page.getByLabel("f =").fill("x^2 * y");
  await expect(page.getByRole("row", { name: "x 3.0000 2.0000 3.0000" })).toBeVisible();
  await expect(page.locator(".vertex")).toHaveCount(4);
  await expect(page.locator(".vertex .gradient")).toHaveCount(4, { timeout: 10_000 });
  await page.getByLabel("f =").fill("x^2 *");
  await expect(page.getByRole("alert")).toHaveText("The formula stops too early.");
});

for (const { lab, measure, least } of [
  { lab: "digits", measure: "Right on 1,000 unseen digits", least: 97 },
  { lab: "lookup", measure: "Right where a row repeats", least: 95 },
]) {
  test(`${lab}: a visitor in a hurry can skip to a trained network, and start over`, async ({ page }) => {
    await page.goto(`./#${lab}`);
    await page.getByRole("button", { name: "Skip to trained" }).click();
    await expect.poll(() => percentOf(page, measure), { timeout: 15_000 }).toBeGreaterThan(least);
    await expect(page.getByRole("button", { name: "Skip to trained" })).toHaveCount(0);
    await page.getByRole("button", { name: "Start over" }).click();
    await expect(page.getByRole("button", { name: "Skip to trained" })).toBeVisible();
    await expect(page.locator(".progress")).toHaveText(/^0/);
  });
}

test("addition: a trained network adds, and only with its circles", async ({ page }) => {
  await page.goto("./#addition");
  await page.getByRole("button", { name: "Skip to trained" }).click();
  await expect.poll(() => percentOf(page, "Right on all other sums"), { timeout: 15_000 }).toBeGreaterThan(98);
  await page.getByLabel("First number").fill("50");
  await page.getByLabel("Second number").fill("12");
  await expect(page.locator(".ask")).toContainText("3");
  await expect(page.locator(".ask")).toContainText("sure, right.");
  await page.locator(".sums").click({ position: { x: 3, y: 3 } });
  await expect(page.getByLabel("First number")).toHaveValue("0");
  await page.getByRole("radio", { name: "All but the circles" }).check();
  await expect.poll(() => percentOf(page, "Right on all other sums")).toBeLessThan(15);
});

test("addition: it learns the practised half first", async ({ page }) => {
  await page.goto("./#addition");
  await page.getByRole("button", { name: "Train", exact: true }).click();
  await expect.poll(() => percentOf(page, "Right on practised sums"), { timeout: 40_000 }).toBeGreaterThan(90);
  expect(await percentOf(page, "Right on all other sums")).toBeLessThan(60);
});

test("handwriting and text: a trained network answers at once", async ({ page }) => {
  await page.goto("./#handwriting");
  await page.getByRole("button", { name: "Skip to trained" }).click();
  await expect(page.locator(".progress")).toHaveText(/^3,000/);
  await page.goto("./#text");
  await page.getByRole("button", { name: "Skip to trained" }).click();
  await expect(page.locator(".progress")).toHaveText(/^4,000/);
  const written = async (): Promise<number> => (await page.locator(".manuscript").textContent())!.length;
  await expect.poll(written).toBeGreaterThanOrEqual(160);
  const first = await page.locator(".manuscript").textContent();
  await page.getByRole("button", { name: "Write something else" }).click();
  await expect(page.locator(".manuscript")).not.toHaveText(first!);
  await expect.poll(written).toBeGreaterThanOrEqual(160);
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("a trained network that cannot be fetched says so, and training still works", async ({ page }) => {
  await page.route("**/trained/*", (route) => route.abort());
  await page.goto("./#lookup");
  await page.getByRole("button", { name: "Skip to trained" }).click();
  await expect(page.getByRole("alert")).toHaveText(/could not be loaded/);
  await page.getByRole("button", { name: "Train", exact: true }).click();
  await expect(page.locator(".progress")).toHaveText(/^[1-9]/);
});

test("a link opens the settings it was copied from", async ({ page }) => {
  await page.goto("./#shapes");
  await page.getByRole("radio", { name: "Moons" }).check();
  await page.getByRole("button", { name: "Fewer layers" }).click();
  await expect(page).toHaveURL(/#shapes\?points=moons&layers=8-8$/);
  await page.goto("./#calculus?f=x%5E2+*+y");
  await expect(page.getByLabel("f =")).toHaveValue("x^2 * y");
  await page.goBack();
  await expect(page.getByRole("radio", { name: "Moons" })).toBeChecked();
  await expect(page.getByRole("button", { name: "Layer 2, neuron 8" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Layer 3, neuron 1" })).toHaveCount(0);
  // The plain link in the menu starts afresh.
  await page.getByRole("navigation").getByRole("link", { name: "Shapes" }).click();
  await expect(page.getByRole("radio", { name: "Spirals" })).toBeChecked();
});

test("the theme can be switched, and is remembered", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "light" });
  await page.goto("./#calculus");
  await page.getByRole("button", { name: "Dark" }).click();
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(page.locator("body")).toHaveCSS("background-color", "rgb(12, 18, 17)");
});

for (const width of [360, 720]) {
  test(`every lab fits a screen ${width} pixels wide`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 });
    await page.goto("./");
    for (const lab of ["Digits", "Handwriting", "Text", "Lookup", "Addition", "Optimizers", "Calculus", "Shapes"]) {
      await page.getByRole("navigation").getByRole("link", { name: lab }).click();
      await expect(page.getByRole("main", { name: `${lab} lab` }).getByRole("heading", { level: 1 })).toBeVisible();
      await page.waitForTimeout(300);
      expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), lab).toBeLessThanOrEqual(0);
    }
  });
}

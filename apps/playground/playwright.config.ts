import { existsSync } from "node:fs";
import { defineConfig, devices } from "@playwright/test";

// Where a browser is already installed, use it. Elsewhere Playwright brings its own.
const installed = "/opt/pw-browsers/chromium";
const executablePath = !process.env.CI && existsSync(installed) ? installed : undefined;

const TOUCH = "touch.spec.ts";

export default defineConfig({
  testDir: "e2e",
  timeout: 60_000,
  forbidOnly: !!process.env.CI,
  use: { baseURL: "http://localhost:4174", trace: "retain-on-failure" },
  projects: [
    { name: "chromium", testIgnore: TOUCH, use: { ...devices["Desktop Chrome"], launchOptions: { executablePath } } },
    { name: "phone-chromium", testMatch: TOUCH, use: { ...devices["Pixel 7"], launchOptions: { executablePath } } },
    ...(process.env.CI
      ? [
          { name: "firefox", testIgnore: TOUCH, use: devices["Desktop Firefox"] },
          { name: "webkit", testIgnore: TOUCH, use: devices["Desktop Safari"] },
          { name: "phone-webkit", testMatch: TOUCH, use: devices["iPhone 15"] },
        ]
      : []),
  ],
  webServer: { command: "npm run preview -- --port 4174 --strictPort", port: 4174, reuseExistingServer: !process.env.CI },
});

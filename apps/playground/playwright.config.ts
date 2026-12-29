import { existsSync } from "node:fs";
import { defineConfig, devices } from "@playwright/test";

// Where a browser is already installed, use it. Elsewhere Playwright brings its own.
const installed = "/opt/pw-browsers/chromium";
const executablePath = !process.env.CI && existsSync(installed) ? installed : undefined;

export default defineConfig({
  testDir: "e2e",
  timeout: 60_000,
  forbidOnly: !!process.env.CI,
  use: { baseURL: "http://localhost:4174", trace: "retain-on-failure" },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"], launchOptions: { executablePath } } },
    ...(process.env.CI
      ? [
          { name: "firefox", use: devices["Desktop Firefox"] },
          { name: "webkit", use: devices["Desktop Safari"] },
        ]
      : []),
  ],
  webServer: { command: "npm run preview -- --port 4174 --strictPort", port: 4174, reuseExistingServer: !process.env.CI },
});

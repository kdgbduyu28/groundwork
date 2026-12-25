import { defineConfig, devices } from "@playwright/test";

const PORT = 4010;
const baseURL = `http://127.0.0.1:${PORT}`;

// Runs against the real static export and a fake API (e2e/server.mjs). Note that
// this rebuilds `out/` with the fake API's address in it: build again before
// deploying from the same checkout.
export default defineConfig({
  testDir: "e2e",
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: { baseURL, trace: "retain-on-failure", contextOptions: { reducedMotion: "reduce" } },
  projects: [
    {
      name: "desktop",
      testMatch: "chat.spec.ts",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1280, height: 800 } },
    },
    { name: "phone", testMatch: "phone.spec.ts", use: { ...devices["Pixel 7"] } },
  ],
  webServer: {
    command: "npm run build && node e2e/server.mjs",
    url: `${baseURL}/health`,
    timeout: 180_000,
    env: { NEXT_PUBLIC_API_URL: baseURL, NEXT_TELEMETRY_DISABLED: "1", E2E_PORT: String(PORT) },
  },
});

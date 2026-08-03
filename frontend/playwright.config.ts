import { defineConfig } from "@playwright/test";

// Runs against a dev stack that's already up (e.g. `docker compose up`),
// per the task brief — this config does not spawn the Next.js dev server
// itself.
export default defineConfig({
  testDir: "./tests",
  timeout: 30_000,
  fullyParallel: true,
  use: {
    baseURL: process.env.PLAYWRIGHT_BASE_URL ?? "http://localhost:3000",
    trace: "on-first-retry",
  },
});

import { defineConfig } from "../playwright.mjs";

// The response test serves a local build via route.fulfill, with no backend.
export default defineConfig({
  testDir: ".",
  outputDir: "../../.tmp/playwright-rendering",
  testMatch: "**/response-rendering.e2e.mjs",
  use: {
    channel: process.env.E2E_CHANNEL,
    baseURL: "http://127.0.0.1:18080",
    headless: true,
    serviceWorkers: "block",
    launchOptions: {
      args: ["--disable-background-networking", "--host-resolver-rules=MAP *.invalid ~NOTFOUND"],
    },
  },
});

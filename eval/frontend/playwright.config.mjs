import { defineConfig } from "./playwright.mjs";
import { randomUUID } from "node:crypto";
import { fileURLToPath } from "node:url";

// Test worker and ephemeral web server share this process-local fixture key.
process.env.CP_FIXTURE_KEY ??= randomUUID();
const executable = process.platform === "win32" ? "Scripts/python.exe" : "bin/python";
const python = process.env.E2E_PYTHON ?? fileURLToPath(new URL("../../.venv/" + executable, import.meta.url));

export default defineConfig({
  testDir: "./e2e",
  outputDir: "../.tmp/playwright",
  testMatch: "**/*.e2e.mjs",
  workers: 1,
  use: { channel: process.env.E2E_CHANNEL, baseURL: "http://127.0.0.1:18080", headless: true, screenshot: "only-on-failure" },
  webServer: {
    command: `"${python}" "serve_e2e.py"`,
    url: "http://127.0.0.1:18080/api/v1/health",
    timeout: 90_000,
    reuseExistingServer: false,
  },
});

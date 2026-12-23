import { defineConfig } from "@playwright/test";
import { resolve } from "node:path";

const python = process.env.E2E_PYTHON ?? resolve("..", ".venv", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");

export default defineConfig({
  testDir: "./e2e",
  testMatch: "**/*.e2e.mjs",
  workers: 1,
  use: { channel: process.env.E2E_CHANNEL, baseURL: "http://127.0.0.1:18080", headless: true, screenshot: "only-on-failure" },
  webServer: {
    command: `"${python}" "../scripts/serve_e2e.py"`,
    url: "http://127.0.0.1:18080/api/v1/health",
    timeout: 90_000,
    reuseExistingServer: false,
  },
});

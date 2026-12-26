// Resolve the runner from the application's single locked npm installation.
import { createRequire } from "node:module";
const requireWeb = createRequire(new URL("../../frontend/package.json", import.meta.url));
export const { defineConfig, test, expect } = requireWeb("@playwright/test");

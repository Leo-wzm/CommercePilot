import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
  // Unit tests live with the other checks, outside the production source tree.
  resolve: { dedupe: ["react", "react-dom", "vitest"] },
  test: {
    dir: "../eval/frontend/unit",
    environment: "node",
  },
});

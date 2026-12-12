import { defineConfig } from "@playwright/test";

const API_PORT = 8001;
const WEB_PORT = 5174;

export default defineConfig({
  testDir: "e2e",
  testMatch: "*.e2e.ts",
  outputDir: "../artifacts/drive/results",
  timeout: 60_000,
  retries: 0,
  workers: 1,
  reporter: "list",
  use: { baseURL: `http://localhost:${String(WEB_PORT)}`, trace: "retain-on-failure" },
  webServer: [
    {
      env: { PYTHONPATH: "." },
      command: `uv run python ../scripts/e2e_server.py ${String(API_PORT)}`,
      cwd: "../backend",
      url: `http://localhost:${String(API_PORT)}/api/health`,
      timeout: 180_000,
      reuseExistingServer: false,
      stdout: "pipe",
    },
    {
      command: `npx vite --port ${String(WEB_PORT)} --strictPort`,
      url: `http://localhost:${String(WEB_PORT)}`,
      env: { VITE_API_PROXY_TARGET: `http://localhost:${String(API_PORT)}` },
      timeout: 60_000,
      reuseExistingServer: false,
    },
  ],
});

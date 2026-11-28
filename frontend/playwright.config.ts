import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests',
  use: {
    baseURL: 'http://127.0.0.1:4173/hydroscope/',
    headless: true,
    launchOptions: { executablePath: process.env.HYDROSCOPE_CHROME },
    viewport: { width: 1440, height: 960 },
  },
  webServer: {
    command: 'npm run build:replay && node tests/static-server.mjs',
    url: 'http://127.0.0.1:4173/hydroscope/',
    reuseExistingServer: !process.env.CI && !process.env.HYDROSCOPE_SCREENSHOTS,
  },
})

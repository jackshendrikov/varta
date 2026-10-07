import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './e2e',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: 0,
  reporter: [['list'], ['json', { outputFile: 'test-results/results.json' }]],
  use: {
    headless: true,
    trace: 'retain-on-failure',
    channel: process.env.PLAYWRIGHT_CHANNEL || undefined,
  },
  projects: [
    {
      name: 'desktop',
      use: {
        baseURL: 'http://127.0.0.1:5173',
        viewport: { width: 1440, height: 1000 },
      },
      testMatch: /shell.spec.ts/,
    },
    {
      name: 'mobile',
      use: {
        baseURL: 'http://127.0.0.1:5173',
        viewport: { width: 360, height: 800 },
        isMobile: true,
        hasTouch: true,
      },
      testMatch: /shell.spec.ts/,
    },
    {
      name: 'flows',
      use: {
        baseURL: 'http://127.0.0.1:5173',
        viewport: { width: 1440, height: 1000 },
      },
      testMatch: /(tenders-flow|tender-detail|buyer-profile|review-workspace)\.spec\.ts/,
    },
    {
      name: 'production',
      use: { baseURL: 'http://127.0.0.1:4173' },
      testMatch: /production.spec.ts/,
    },
  ],
  webServer: [
    {
      command: 'npm run dev',
      url: 'http://127.0.0.1:5173',
      reuseExistingServer: false,
    },
    {
      command: 'npm run preview -- --host 127.0.0.1 --port 4173 --strictPort',
      url: 'http://127.0.0.1:4173',
      reuseExistingServer: false,
    },
  ],
})

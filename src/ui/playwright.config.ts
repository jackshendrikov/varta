import { defineConfig, devices } from '@playwright/test'

// Локальний Chrome (PLAYWRIGHT_CHANNEL) стосується лише Chromium-проєктів; Firefox і WebKit канал не мають.
const channel = process.env.PLAYWRIGHT_CHANNEL || undefined

export default defineConfig({
  testDir: './e2e',
  testIgnore: ['**/deployed/**', '**/*.test.ts'],
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: 0,
  reporter: [['list'], ['json', { outputFile: 'test-results/results.json' }]],
  use: {
    headless: true,
    trace: 'retain-on-failure',
  },
  projects: [
    {
      name: 'desktop',
      use: {
        channel,
        baseURL: 'http://127.0.0.1:5173',
        viewport: { width: 1440, height: 1000 },
      },
      testMatch: /shell.spec.ts/,
    },
    {
      name: 'mobile',
      use: {
        channel,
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
        channel,
        baseURL: 'http://127.0.0.1:5173',
        viewport: { width: 1440, height: 1000 },
      },
      testMatch:
        /(tenders-flow|tender-detail|buyer-profile|review-workspace|analytics|ui-ux|acceptance-journey)\.spec\.ts/,
    },
    // Основний сценарій приймання виконується в усіх трьох рушіях.
    {
      name: 'firefox',
      use: { ...devices['Desktop Firefox'], baseURL: 'http://127.0.0.1:5173', viewport: { width: 1440, height: 1000 } },
      testMatch: /acceptance-journey\.spec\.ts/,
    },
    {
      name: 'webkit',
      use: { ...devices['Desktop Safari'], baseURL: 'http://127.0.0.1:5173', viewport: { width: 1440, height: 1000 } },
      testMatch: /acceptance-journey\.spec\.ts/,
    },
    {
      name: 'production',
      use: {
        channel,
        baseURL: 'http://127.0.0.1:4173',
      },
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

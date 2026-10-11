import { defineConfig } from '@playwright/test'

const browsers = ['chromium', 'firefox', 'webkit'] as const
const widths = [1440, 768, 390]

export default defineConfig({
  testDir: './e2e',
  testMatch: /watchlist\.spec\.ts/,
  fullyParallel: true,
  forbidOnly: Boolean(process.env.CI),
  retries: 0,
  workers: 2,
  reporter: [['list'], ['json', { outputFile: '../../reports/metrics/watchlist_ui_e2e.json' }]],
  outputDir: 'test-results/watchlist',
  use: { baseURL: 'http://127.0.0.1:5173', headless: true, trace: 'retain-on-failure' },
  projects: browsers.flatMap((browserName) =>
    widths.map((width) => ({
      name: `${browserName}-${width}`,
      use: {
        browserName,
        viewport: { width, height: width === 390 ? 844 : 1000 },
        ...(browserName === 'chromium' && process.env.PLAYWRIGHT_CHANNEL
          ? { channel: process.env.PLAYWRIGHT_CHANNEL }
          : {}),
      },
    })),
  ),
  webServer: {
    command: 'npm run dev -- --host 127.0.0.1 --port 5173 --strictPort',
    url: 'http://127.0.0.1:5173',
    reuseExistingServer: !process.env.CI,
  },
})

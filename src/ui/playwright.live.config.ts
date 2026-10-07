import { defineConfig } from '@playwright/test'

const DEFAULT_ORIGIN = 'http://localhost:5173'
const TEST_TIMEOUT_MS = 120_000
const ASSERTION_TIMEOUT_MS = 20_000

if (process.env.VARTA_LIVE_OPT_IN !== '1') {
  throw new Error('Real API acceptance requires VARTA_LIVE_OPT_IN=1')
}
const origin = process.env.VARTA_LIVE_BASE_URL ?? DEFAULT_ORIGIN
const url = new URL(origin)
if (!['localhost', '127.0.0.1'].includes(url.hostname) || !['http:', 'https:'].includes(url.protocol)) {
  throw new Error('Real API acceptance only supports a local development origin')
}

export default defineConfig({
  testDir: './e2e/live',
  workers: 1,
  fullyParallel: false,
  retries: 0,
  timeout: TEST_TIMEOUT_MS,
  expect: { timeout: ASSERTION_TIMEOUT_MS },
  reporter: [
    ['list'],
    ['json', { outputFile: process.env.VARTA_UI_ACCEPTANCE_REPORT ?? '../../reports/metrics/ui5_live_browser.json' }],
  ],
  use: {
    baseURL: origin,
    headless: true,
    channel: process.env.PLAYWRIGHT_CHANNEL || undefined,
    trace: 'off',
    screenshot: 'off',
    video: 'off',
    viewport: { width: 1440, height: 1000 },
  },
  projects: [
    { name: 'real-api', testMatch: /api-acceptance\.spec\.ts/ },
    { name: 'virtualization', testMatch: /virtualization\.bench\.spec\.ts/ },
  ],
  webServer: {
    command: 'node node_modules/vite/bin/vite.js',
    url: origin,
    reuseExistingServer: true,
  },
})

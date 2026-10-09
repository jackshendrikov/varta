import { defineConfig } from '@playwright/test'

const TEST_TIMEOUT_MS = 180_000
const ASSERTION_TIMEOUT_MS = 30_000

function requireEnv(name: string): string {
  const value = process.env[name]?.trim()
  if (!value) throw new Error(`Deployed acceptance requires ${name}`)
  return value
}

const deployUrl = (() => {
  let parsed: URL
  try {
    parsed = new URL(requireEnv('VARTA_DEPLOY_URL'))
  } catch {
    throw new Error('VARTA_DEPLOY_URL must be a valid https origin')
  }
  const originOnly =
    parsed.protocol === 'https:' &&
    parsed.pathname === '/' &&
    !parsed.search &&
    !parsed.hash &&
    !parsed.username &&
    !parsed.password
  if (!originOnly) throw new Error('VARTA_DEPLOY_URL must be an https origin without path, query or credentials')
  return parsed.origin
})()
requireEnv('TESTMAIL_API_KEY')
requireEnv('TESTMAIL_NAMESPACE')

export default defineConfig({
  testDir: './e2e/deployed',
  workers: 1,
  fullyParallel: false,
  retries: 0,
  timeout: TEST_TIMEOUT_MS,
  expect: { timeout: ASSERTION_TIMEOUT_MS },
  reporter: [
    ['list'],
    ['json', { outputFile: process.env.VARTA_DEPLOY_REPORT ?? '../../reports/metrics/deployed_acceptance.json' }],
  ],
  use: {
    baseURL: deployUrl,
    headless: true,
    channel: process.env.PLAYWRIGHT_CHANNEL || undefined,
    trace: 'off',
    screenshot: 'off',
    video: 'off',
    viewport: { width: 1440, height: 1000 },
  },
})

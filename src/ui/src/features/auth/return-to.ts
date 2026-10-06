const DEFAULT_TARGET = '/dashboard'
// Керуючі символи браузер прибирає з адреси, тож «/\t/host» стає «//host».
const CONTROL_OR_BACKSLASH = /[\\\t\n\r]/

/** Дозволяє повернення лише на внутрішній шлях застосунку, без входу назад. */
export function safeReturnTo(value: string | null): string {
  if (!value || !value.startsWith('/') || value.startsWith('//')) {
    return DEFAULT_TARGET
  }
  if (CONTROL_OR_BACKSLASH.test(value)) return DEFAULT_TARGET
  if (value === '/login' || value.startsWith('/login?')) return DEFAULT_TARGET
  return value
}

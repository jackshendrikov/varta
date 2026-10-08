import { Badge } from './badge'

const TONES: Record<string, string> = {
  active: 'status-info',
  observed: 'status-info',
  new: 'status-info',
  completed: 'status-positive',
  addressed: 'status-positive',
  done: 'status-positive',
  declined: 'status-attention',
  censored: 'status-attention',
  in_progress: 'status-attention',
}

/** Колір доповнює текст стану; невідомі стани не отримують оцінки ризику. */
export function StatusBadge({ state, children }: { state: string; children: string }) {
  return <Badge className={TONES[state] ?? 'status-neutral'}>{children}</Badge>
}

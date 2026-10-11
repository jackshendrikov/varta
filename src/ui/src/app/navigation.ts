import {
  BookOpen,
  Bookmark,
  Building2,
  ChartNoAxesCombined,
  ClipboardCheck,
  LayoutDashboard,
  ListChecks,
  ListFilter,
} from 'lucide-react'

export const navigation = [
  {
    to: '/dashboard',
    label: 'Огляд',
    icon: LayoutDashboard,
    description: 'Почніть із загальної картини та оберіть, що перевірити.',
  },
  {
    to: '/tenders',
    label: 'Процедури',
    icon: ListFilter,
    description: 'Знаходьте закупівлі та досліджуйте підстави для перевірки.',
  },
  {
    to: '/watchlist',
    label: 'Черга за індикаторами',
    icon: ListChecks,
    description: 'Процедури поза областю моделі, де спрацювали предметні індикатори.',
  },
  {
    to: '/buyers',
    label: 'Замовники',
    icon: Building2,
    description: 'Досліджуйте закупівлі організацій та їхніх постачальників.',
  },
  {
    to: '/cases',
    label: 'Мої перевірки',
    icon: ClipboardCheck,
    description: 'Зберігайте докази та власні висновки в одному місці.',
  },
  {
    to: '/saved-searches',
    label: 'Збережені запити',
    icon: Bookmark,
    description: 'Повертайтеся до наборів фільтрів, які ви використовуєте найчастіше.',
  },
  {
    to: '/analytics',
    label: 'Аналітика',
    icon: ChartNoAxesCombined,
    description: 'Кількість і суми процедур з урахуванням повноти та режиму розкриття даних.',
  },
  {
    to: '/methodology',
    label: 'Як працює Varta',
    icon: BookOpen,
    description: 'Звідки дані, що означають бал і предметні індикатори та як ними користуватися.',
  },
] as const

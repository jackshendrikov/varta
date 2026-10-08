import { useQuery } from '@tanstack/react-query'
import { ArrowRight, ClipboardCheck, Database, FileSearch } from 'lucide-react'
import { Card } from '@/components/ui/card'
import { currentUserQuery } from '@/features/auth/session'
import { useAnalyticsDataset } from '@/features/analytics/use-stats'
import { formatUnscoredShare } from '@/features/tenders/ranking'
import { ModelBlock } from './model-block'

const SOURCES = [
  {
    title: 'Перелік завершених закупівель',
    description:
      'Початковий перелік процедур Prozorro сформовано з CSV-набору, опублікованого на Kaggle. Він визначає коло ' +
      'аналізу: скасовані та незавершені процедури до нього не входять. Це перелік для відбору, а не ' +
      'повний реєстр усіх закупівель України. Період і доступність відомостей показано в розділі «Аналітика».',
  },
  {
    title: 'Деталі та документи Prozorro',
    description:
      'Для частини процедур додатково зібрано відомості через відкритий API Prozorro. ' +
      'Це додаткові поля, зокрема відомості про предмет, замовника та постачальників. Для інших процедур цих даних ' +
      'може не бути. Біля показників зазначено, скільки закупівель вдалося врахувати.',
  },
  {
    title: 'Моніторинги Держаудитслужби',
    description:
      'Відомості про моніторинги та висновки отримано з відкритого API. Подія могла статися вже ' +
      'після закупівлі: пізніший висновок потрібно відрізняти від інформації, доступної на момент ' +
      'оцінювання. Модель використовує лише висновки, опубліковані до дати процедури.',
  },
]

const DISCLOSURE = [
  {
    title: 'Обов’язкове розкриття',
    description:
      'Процедури, для яких оприлюднення було обов’язковим. Аналітика за замовчуванням ' +
      'використовує цю групу для порівняння різних періодів.',
  },
  {
    title: 'Добровільне розкриття',
    description:
      'Для сум до 50 тис. грн з 19.10.2022 оприлюднення не обов’язкове, тому сукупність самовідібрана. ' +
      'У даних видно лише оприлюднені закупівлі. Результати для цього порога ' +
      'слід читати як нижню оцінку, а не повну кількість.',
  },
  {
    title: 'Відкладене розкриття',
    description:
      'Для прямих договорів за постановою № 169 (28.02–18.10.2022) звіти відкладено законом до завершення ' +
      'воєнного стану. Ці дані неповні й виключені з усіх порівнянь за часом.',
  },
]

const LIMITS = [
  'Група пріоритету й процентиль — порядкові ознаки, а не ймовірність корупції чи порушення: вони лише ' +
    'впорядковують процедури для перевірки. Модель розрізняє групи, а не окремі процедури.',
  'Мітка навчання — підтверджене порушення за моніторингом Держаудитслужби, а не неконкурентність як така. ' +
    'Моніторинги вибіркові, тож модель частково відображає відбір Держаудитслужби.',
  'Мітки 2025 року обрізані справа: частина моніторингів ще не завершена, тому якість моделі на цьому ' +
    'періоді не можна вважати незалежно підтвердженою.',
  'Бал залежить від суми закупівлі: навіть у межах страти нижчі суми можуть отримувати вищий пріоритет. ' +
    'Модель не є детектором дроблення; сигнали серій потребують окремої перевірки.',
  'Система не встановлює юридичних фактів і не оцінює переплату; цінового еталона й графіка переплати немає.',
  'Концентрація постачальників, серії й історія пар — окремі сигнали контексту, а не причини бала.',
  'Показник замовника — агрегат для відбору, а не валідована оцінка ризику замовника.',
  'Висновок користувача — його думка про сигнал. Він бачив бал під час оцінки, тому це не незалежна ' +
    'перевірка моделі; висновки не використовуються для навчання й не змінюють модель.',
  'Суми різних валют не додаються; поріг зіставляється з очікуваною вартістю як опубліковано, ' +
    'без приведення до суми без ПДВ.',
]

// Частка без бала залежить від публікації, тож без виміряного значення число не називається.
function applicabilityText(unscoredShare: string | null): string {
  const rest = unscoredShare
    ? `Решта (${unscoredShare} завершених процедур каталогу в гривнях) не має модельного бала`
    : 'Значна частина сукупності не має модельного бала'
  return (
    'Модель оцінює процедури з обов’язковим розкриттям і сумою в діапазоні навчання. ' +
    `${rest}: для неї показано лише предметні сигнали.`
  )
}

function readingItems(unscoredShare: string | null): string[][] {
  return [
    ['Область застосування', applicabilityText(unscoredShare)],
    [
      'Страта',
      'Страта — сегмент закупівлі й смуга суми, наприклад «сегмент A · 50–100 тис. грн». Процентиль і група ' +
        'пріоритету рахуються лише в межах страти, тож між стратами їх порівнювати не можна.',
    ],
    [
      'Процентиль і група пріоритету',
      '«87-й із 100» означає місце серед процедур своєї страти, а група A–C — грубішу градацію. Це порядкові ' +
        'ознаки, не ймовірність. Сирий бал — внутрішнє значення моделі, його не варто читати як відсоток.',
    ],
    [
      'Предметні сигнали',
      'Смуга біля порога, серія понад поріг, концентрація постачальників і перша взаємодія пари. Вони описові, ' +
        'не є валідованим балом і не доводять порушення.',
    ],
  ]
}

const FAQ = [
  [
    'Що означає високий пріоритет?',
    'Група A — найвищий пріоритет у своїй страті, C — найнижчий; процентиль уточнює місце всередині страти. ' +
      'Позначка «Верхній 1% у страті» виділяє найвищі значення. Це не доводить порушення, а нижча група не ' +
      'гарантує його відсутності.',
  ],
  [
    'Наскільки свіжі дані?',
    'Varta працює з підготовленим набором даних і не стежить за Prozorro в реальному часі. ' +
      'Період закупівель наведено на сторінках сервісу. Перед висновком відкрийте процедуру на Prozorro: ' +
      'там можуть бути нові документи або зміни, які ще не ввійшли до нашого набору.',
  ],
  [
    'Чому частина інформації може бути відсутня?',
    'Не всі процедури мають додаткові відомості або оцінку. У різні періоди діяли різні правила ' +
      'оприлюднення. «Немає даних» означає невідоме значення, а не нуль чи відсутність сигналу.',
  ],
]

/** Довідник: статичний текст для всіх, актуальні дані про модель і знімок — лише після входу. */
export function MethodologyPage() {
  const me = useQuery(currentUserQuery)
  // Той самий запит і ключ, що в блоці моделі; гість його не робить.
  const dataset = useAnalyticsDataset({ enabled: Boolean(me.data), fresh: true })
  const reading = readingItems(formatUnscoredShare(dataset.data?.meta))
  return (
    <div className="space-y-8">
      <div>
        <p className="eyebrow">Довідник Varta</p>
        <h1>Дані зрозумілі. Перевірки обґрунтовані.</h1>
        <p className="page-description">
          Varta допомагає знаходити закупівлі, які потребують уваги, розуміти причини їхнього пріоритету та вести власні
          перевірки. Тут — пояснення даних, показників і порядку роботи.
        </p>
      </div>
      <section className="guide-hero" aria-labelledby="guide-title">
        <div>
          <span className="text-xs font-semibold uppercase tracking-widest text-primary">
            Відкриті дані · уважний аналіз
          </span>
          <h2 id="guide-title" className="mt-5 text-2xl font-semibold leading-snug tracking-tight sm:text-3xl">
            Помічайте сигнали.
            <br />
            Знаходьте пояснення.
          </h2>
          <p className="mt-5 max-w-xl text-sm leading-7 text-muted-foreground">
            Varta допомагає визначити, які закупівлі варто дослідити уважніше. Незвична сума чи повторюваний
            постачальник — привід поставити запитання. Для висновку потрібні документи та контекст.
          </p>
        </div>
        <ol className="space-y-3">
          {[
            { icon: Database, title: 'Дані закупівель', description: 'Відомості та документи з відкритих джерел' },
            { icon: FileSearch, title: 'Сигнали для перевірки', description: 'Пояснення пріоритету та повноти даних' },
            { icon: ClipboardCheck, title: 'Ваш висновок', description: 'Докази й обґрунтування результату' },
          ].map(({ icon: Icon, title, description }) => (
            <li key={title} className="flex gap-4 rounded-xl border border-primary/15 bg-white/80 p-4">
              <Icon aria-hidden="true" className="mt-1 size-5 shrink-0 text-primary" />
              <div>
                <h3 className="text-sm font-semibold">{title}</h3>
                <p className="mt-1 text-xs leading-6 text-muted-foreground">{description}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>
      <section aria-labelledby="steps-title">
        <h2 id="steps-title" className="mb-5 text-xl font-semibold">
          Як користуватися результатами
        </h2>
        <div className="grid gap-4 lg:grid-cols-3">
          {[
            [
              '01',
              'Оберіть процедуру',
              'Відкрийте «Процедури», оберіть період, регіон або предмет закупівлі. Оцінені процедури ' +
                'впорядковані за процентилем у страті; у вкладці «Усі завершені» доступні також закупівлі без оцінки.',
            ],
            [
              '02',
              'Перевірте пояснення',
              'На картці закупівлі перегляньте причини бала, попередні моніторинги й пов’язані процедури. ' +
                'Зіставте їх із документами за посиланням на Prozorro. Пропущені дані не означають відсутності ризику.',
            ],
            [
              '03',
              'Зафіксуйте висновок',
              'Додайте закупівлю до «Моїх перевірок», запишіть спостереження й посилання на докази. ' +
                'Ваші робочі записи приватні. Збережіть налаштований пошук, щоб повернутися до нього пізніше.',
            ],
          ].map(([number, title, description]) => (
            <Card key={number}>
              <span
                className={
                  'mb-5 inline-flex size-9 items-center justify-center rounded-lg bg-primary-soft ' +
                  'text-xs font-bold text-primary'
                }
              >
                {number}
              </span>
              <h3 className="font-semibold">{title}</h3>
              <p className="mt-3 text-sm leading-7 text-muted-foreground">{description}</p>
            </Card>
          ))}
        </div>
      </section>
      <Card>
        <h2 className="text-xl font-semibold">Звідки беруться дані</h2>
        <div className="mt-3 divide-y divide-border">
          {SOURCES.map((source) => (
            <Source key={source.title} {...source} />
          ))}
        </div>
        <a
          href="https://prozorro.gov.ua/"
          target="_blank"
          rel="noreferrer"
          className="mt-3 inline-flex min-h-11 items-center gap-2 text-sm font-semibold text-primary"
        >
          Перейти до Prozorro <ArrowRight aria-hidden="true" className="size-4" />
        </a>
      </Card>
      <Card>
        <h2 className="text-xl font-semibold">Режими розкриття</h2>
        <p className="mt-2 text-sm leading-7 text-muted-foreground">
          У різні періоди діяли різні правила оприлюднення, тому дані одного режиму не можна механічно зіставляти з
          іншим.
        </p>
        <div className="mt-3 divide-y divide-border">
          {DISCLOSURE.map((item) => (
            <Source key={item.title} {...item} />
          ))}
        </div>
      </Card>
      <Card>
        <h2 className="text-xl font-semibold">Модель і її межі</h2>
        <p className="mt-3 text-sm leading-7 text-muted-foreground">
          Модель допомагає впорядкувати закупівлі для перевірки: вона враховує характеристики процедури й попередні
          висновки Держаудитслужби, опубліковані до її дати. На картці видно, які фактори підвищили або знизили
          результат. Ймовірності порушення модель не оцінює.
        </p>
        <dl className="mt-4 grid gap-4 text-sm sm:grid-cols-2">
          {reading.map(([term, description]) => (
            <div key={term}>
              <dt className="font-semibold">{term}</dt>
              <dd className="mt-1 leading-7 text-muted-foreground">{description}</dd>
            </div>
          ))}
        </dl>
        <details className="mt-3 text-sm">
          <summary className="min-h-11 cursor-pointer py-3 font-semibold">Як обчислюється бал</summary>
          <p className="text-sm leading-7 text-muted-foreground">
            Адитивна логістична модель додає базове значення й внески ознак у шкалі log-odds, а потім застосовує функцію
            sigmoid до всієї суми. До кожного внеску окремо sigmoid не застосовується. Отримане число — внутрішнє
            значення моделі: користувачеві показано процентиль у страті та групу пріоритету.
          </p>
        </details>
        <ul className="mt-4 list-inside list-disc space-y-2 text-sm leading-7 text-muted-foreground">
          {LIMITS.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </Card>
      <ModelBlock />
      <Card>
        <h2 className="mb-4 text-xl font-semibold">Що важливо пам’ятати</h2>
        {FAQ.map(([question, answer]) => (
          <details key={question} className="border-t border-border py-1">
            <summary className="min-h-11 cursor-pointer py-4 text-sm font-semibold leading-6">{question}</summary>
            <p className="pb-5 text-sm leading-7 text-muted-foreground">{answer}</p>
          </details>
        ))}
      </Card>
    </div>
  )
}

function Source({ title, description }: { title: string; description: string }) {
  return (
    <div className="py-5">
      <h3 className="text-sm font-semibold">{title}</h3>
      <p className="mt-2 max-w-4xl text-sm leading-7 text-muted-foreground">{description}</p>
    </div>
  )
}

import { useQuery } from '@tanstack/react-query'
import { ArrowRight } from 'lucide-react'
import { Link } from 'react-router'
import { Card } from '@/components/ui/card'
import { currentUserQuery } from '@/features/auth/session'
import { useAnalyticsDataset } from '@/features/analytics/use-stats'
import { formatUnscoredShare } from '@/features/tenders/ranking'
import { ARCHITECTURE_ANCHOR, ArchitectureBlock } from './architecture-block'
import { ModelBlock } from './model-block'

const STEPS = [
  'Відкрийте «Процедури» для оцінених закупівель або «Чергу за індикаторами» для процедур поза областю моделі.',
  'Відкрийте картку процедури: там видно причини оцінки, попередні перевірки аудиторів і посилання на Prozorro.',
  'Додайте процедуру до «Моїх перевірок» і запишіть висновок. Ваші записи приватні.',
]

const NOT_DOING = [
  [
    'Не доводить порушення.',
    'Висока група означає лише привід переглянути документи. Низька не гарантує, що все гаразд.',
  ],
  [
    'Модель не оцінює суми до 99 550 грн.',
    'Для таких сум немає достатньо прикладів, перевірених аудиторами, тому навчити на них оцінку неможливо. ' +
      'Для процедур поза областю моделі є черга за предметними індикаторами, ' +
      'насамперед у смузі 50-99,55 тис. грн з обов’язковим оприлюдненням.',
  ],
  [
    'Залежить від суми.',
    'Серед закупівель схожого масштабу нижчі суми часто отримують вищу оцінку. Тому групи різного масштабу суми ' +
      'між собою не порівнюйте.',
  ],
  [
    'Не бачить усього.',
    'До 50 тис. грн оприлюднення добровільне, тому в даних лише частина таких закупівель. ' +
      'Також у даних є тільки завершені процедури: скасованих і тих, що не відбулися, немає.',
  ],
]

const GROUPS = [
  ['A', 'Найвищий пріоритет: верхній 1% своєї групи схожих закупівель.'],
  ['B', 'Середній пріоритет: ще 4%, разом із групою A до верхніх 5%.'],
  ['C', 'Нижчий пріоритет: решта оцінених закупівель.'],
]

function coverageText(unscoredShare: string | null): string {
  const rest = unscoredShare
    ? `Решта (${unscoredShare} завершених закупівель у гривнях) не має оцінки`
    : 'Значна частина закупівель не має оцінки'
  return (
    'Оцінка є лише в частини закупівель: тих, чия сума й правила публікації схожі на перевірені аудиторами. ' +
    `${rest}, для них показано предметні індикатори й відповідну чергу.`
  )
}

/** Довідник: основна частина для всіх, технічний блок для фахівців, актуальні дані про модель лише після входу. */
export function MethodologyPage() {
  const me = useQuery(currentUserQuery)
  // Той самий запит і ключ, що в блоці моделі; гість його не робить.
  const dataset = useAnalyticsDataset({ enabled: Boolean(me.data), fresh: true })
  const unscored = formatUnscoredShare(dataset.data?.meta)
  return (
    <div className="space-y-8">
      <div>
        <p className="eyebrow">Довідник Varta</p>
        <h1>Дані зрозумілі. Перевірки обґрунтовані.</h1>
        <p className="page-description">
          Коротко про те, навіщо створена Varta, звідки беруться дані та як читати результат.
        </p>
      </div>
      <Card className="space-y-4">
        <h2 className="text-xl font-semibold">Що таке Varta і як вона працює</h2>
        <p className="text-sm leading-7 text-muted-foreground">
          Закупівлі без конкурсу дозволені законом, але потребують уважнішого погляду. Varta допомагає помітити серед
          мільйонів завершених закупівель ті, що відхиляються від типової поведінки, щоб аудитор, журналіст чи
          небайдужий громадянин знав, на що дивитися першим.
        </p>
        <p className="text-sm leading-7 text-muted-foreground">
          Дані беруться з відкритої системи Prozorro. Це не повний реєстр усіх закупівель країни, а набір, підготовлений
          заздалегідь, тому Varta не стежить за змінами в реальному часі. Перед висновком відкрийте процедуру на
          Prozorro: там можуть бути новіші документи.
        </p>
        <p className="text-sm leading-7 text-muted-foreground">
          Принцип простий. Бал показує, наскільки процедура схожа на ті, де аудитори Держаудитслужби раніше знаходили
          порушення. Це підказка, куди дивитися першими, а не вирок і не ймовірність порушення. Закупівлі порівнюються
          лише з подібними за масштабом суми, а результат подається як група пріоритету: A, B або C.
        </p>
        <div>
          <p className="text-sm font-semibold">Як користуватися</p>
          <ol className="mt-2 list-inside list-decimal space-y-1 text-sm leading-7 text-muted-foreground">
            {STEPS.map((step) => (
              <li key={step}>{step}</li>
            ))}
          </ol>
        </div>
        <a
          href="https://prozorro.gov.ua/"
          target="_blank"
          rel="noreferrer"
          className="inline-flex min-h-11 items-center gap-2 text-sm font-semibold text-primary"
        >
          Перейти до Prozorro <ArrowRight aria-hidden="true" className="size-4" />
        </a>
      </Card>
      <Card className="space-y-4">
        <h2 className="text-xl font-semibold">Чого Varta не робить і як читати групи</h2>
        <ul className="space-y-3 text-sm leading-7 text-muted-foreground">
          {NOT_DOING.map(([lead, text]) => (
            <li key={lead}>
              <span className="font-semibold text-foreground">{lead}</span> {text}
            </li>
          ))}
          <li>{coverageText(unscored)}</li>
        </ul>
        <div>
          <p className="text-sm font-semibold">Групи пріоритету</p>
          <dl className="mt-2 grid gap-3 text-sm sm:grid-cols-3">
            {GROUPS.map(([group, text]) => (
              <div key={group} className="rounded-lg bg-muted p-4">
                <dt className="font-semibold">Група {group}</dt>
                <dd className="mt-1 leading-7 text-muted-foreground">{text}</dd>
              </div>
            ))}
          </dl>
          <p className="mt-3 text-sm leading-7 text-muted-foreground">
            Групи лише впорядковують процедури. Вони не є відсотком ризику, а нижча група не гарантує відсутності
            порушення.
          </p>
        </div>
        <p className="text-sm leading-7 text-muted-foreground">
          Технічні подробиці для фахівців:{' '}
          <Link to={{ hash: `#${ARCHITECTURE_ANCHOR}` }} className="font-semibold text-primary">
            Архітектура оцінки та алгоритми
          </Link>
          .
        </p>
      </Card>
      <Card className="space-y-4" aria-labelledby="method-contours">
        <h2 id="method-contours" className="text-xl font-semibold">
          Два способи впорядкувати перевірку
        </h2>
        <p className="text-sm leading-7 text-muted-foreground">
          У межах застосування моделі бал визначає групу A, B або C серед процедур близької суми. Поза цією областю
          черга за предметними індикаторами використовує прозорі правила I1-I4: серія досягає порога, сума лежить у
          межах 1% під ним, витрати замовника зосереджені в небагатьох постачальників або повторюється пара з
          постачальником.
        </p>
        <dl className="grid gap-3 text-sm sm:grid-cols-3">
          <div className="rounded-lg bg-muted p-4">
            <dt className="font-semibold">Рівень I-1</dt>
            <dd className="mt-1 leading-7 text-muted-foreground">
              Правило порога I1 чи I2 разом із правилом постачальників I3 чи I4.
            </dd>
          </div>
          <div className="rounded-lg bg-muted p-4">
            <dt className="font-semibold">Рівень I-2</dt>
            <dd className="mt-1 leading-7 text-muted-foreground">Лише правило порога I1 чи I2.</dd>
          </div>
          <div className="rounded-lg bg-muted p-4">
            <dt className="font-semibold">Рівень I-3</dt>
            <dd className="mt-1 leading-7 text-muted-foreground">
              Лише I3 чи I4; доступний через фільтр, у типовий список не входить.
            </dd>
          </div>
        </dl>
        <p className="text-sm leading-7 text-muted-foreground">
          Рівень не є модельним балом, правила не мають ваг і самі по собі не доводять порушення. Невідоме значення
          означає брак даних. Черга містить лише завершені неконкурентні процедури у гривнях з обов’язковим
          оприлюдненням від 19.10.2022, без модельного бала через вихід за його область. Добровільно оприлюднені
          закупівлі до 50 тис. грн до черги не входять. Індикатори оцінених процедур також видно в їхніх картках.
        </p>
        <Link to="/watchlist" className="inline-flex min-h-11 items-center gap-2 text-sm font-semibold text-primary">
          Черга за індикаторами <ArrowRight aria-hidden="true" className="size-4" />
        </Link>
      </Card>
      <Card className="space-y-3">
        <h2 className="text-xl font-semibold">Правовий контекст процедури</h2>
        <p className="text-sm leading-7 text-muted-foreground">
          У картці наведено поріг, вимогу до закупівлі, режим оприлюднення, діапазон сум, період дії норми й нормативний
          акт за датою процедури. Порівнюється очікувана вартість як опубліковано, без приведення до суми без ПДВ; сума
          договору для порога не використовується. Правовий контекст пояснює норму, а її дотримання перевіряють за
          документами на Prozorro.
        </p>
      </Card>
      <ArchitectureBlock />
      <ModelBlock />
    </div>
  )
}

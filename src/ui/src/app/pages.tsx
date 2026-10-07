import { ArrowRight, Database, FileSearch, ClipboardCheck } from 'lucide-react'
import { Link, useLocation } from 'react-router'
import { EmptyState } from '@/components/states'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { navigation } from './navigation'

export function WorkspacePage() {
  const { pathname } = useLocation()
  const page = navigation.find(({ to }) => pathname.startsWith(to))
  return (
    <div className="space-y-7">
      <div>
        <p className="eyebrow">Робочий простір</p>
        <h1>{page?.label ?? 'Вхід до Varta'}</h1>
        <p className="page-description">{page?.description ?? 'Особистий простір для дослідження закупівель.'}</p>
      </div>
      <EmptyState
        title="Розділ готується до роботи"
        description={
          'Пошук закупівель і особисті перевірки ще недоступні. Ознайомтеся з джерелами ' +
          'даних і принципами аналізу, щоб почати роботу, коли сервіс буде готовий.'
        }
      >
        <Button asChild>
          <Link to="/methodology">
            Як працює Varta <ArrowRight aria-hidden="true" />
          </Link>
        </Button>
      </EmptyState>
      <Card className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h2 className="font-semibold">Від сигналу до обґрунтованого висновку</h2>
          <p className="mt-2 text-sm leading-7 text-muted-foreground">
            Перевіряйте деталі закупівлі та першоджерела перед висновком.
          </p>
        </div>
        <FileSearch aria-hidden="true" className="size-8 shrink-0 text-primary" />
      </Card>
    </div>
  )
}

export function MethodologyPage() {
  return (
    <div className="space-y-8">
      <div>
        <p className="eyebrow">Довідник Varta</p>
        <h1>Дані зрозумілі. Перевірки обґрунтовані.</h1>
        <p className="page-description">
          Коротко про те, як обрати закупівлю для перевірки та правильно прочитати результати.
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
            {
              icon: Database,
              title: 'Дані закупівель',
              description: 'Відомості та документи з відкритих джерел',
            },
            {
              icon: FileSearch,
              title: 'Сигнали для перевірки',
              description: 'Пояснення пріоритету та повноти даних',
            },
            {
              icon: ClipboardCheck,
              title: 'Ваш висновок',
              description: 'Докази й обґрунтування результату',
            },
          ].map(({ icon: Icon, title, description }) => {
            return (
              <li key={title} className="flex gap-4 rounded-xl border border-primary/15 bg-white/80 p-4">
                <Icon aria-hidden="true" className="mt-1 size-5 shrink-0 text-primary" />
                <div>
                  <h3 className="text-sm font-semibold">{title}</h3>
                  <p className="mt-1 text-xs leading-6 text-muted-foreground">{description}</p>
                </div>
              </li>
            )
          })}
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
              'Почніть із процедур, яким система надала вищий пріоритет. Зважайте на період, ' +
                'валюту та наявність даних.',
            ],
            [
              '02',
              'Перевірте пояснення',
              'Зіставте сигнали з умовами закупівлі та документами Prozorro. Пропущені дані не ' +
                'означають відсутності ризику.',
            ],
            [
              '03',
              'Зафіксуйте висновок',
              'Запишіть обґрунтування й посилання на докази. Власна оцінка сигналу не є юридичним рішенням.',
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
          <Source
            title="Перелік завершених закупівель"
            description={
              'Початковий перелік сформовано з відкритого набору Prozorro за 2022–2025 роки, ' +
              'опублікованого на Kaggle. Він визначає коло дослідження; скасовані та ' +
              'незавершені процедури до нього не входять.'
            }
          />
          <Source
            title="Деталі та документи Prozorro"
            description={
              'Для частини процедур додатково зібрано відомості через відкритий API Prozorro. ' +
              'Повнота таких відомостей відрізняється. Після підключення даних кожен розділ ' +
              'показуватиме доступний період і охоплення.'
            }
          />
          <Source
            title="Моніторинги Держаудитслужби"
            description={
              'Відомості про моніторинги та висновки отримано з відкритого API. Подія могла ' +
              'статися вже після закупівлі: пізніший висновок потрібно відрізняти від ' +
              'інформації, доступної на момент оцінювання.'
            }
          />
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
        <h2 className="mb-4 text-xl font-semibold">Що важливо пам’ятати</h2>
        {[
          [
            'Що означає високий пріоритет?',
            'Модель допомагає впорядкувати чергу перевірок. Її бал не є ймовірністю ' +
              'корупції. Високий пріоритет не доводить порушення, а низький не гарантує його ' +
              'відсутності.',
          ],
          [
            'Наскільки свіжі дані?',
            'Аналіз ґрунтується на раніше зібраних відомостях і не оновлюється в реальному ' +
              'часі. Дата збору, коли вона відома, показує, на який момент отримано ' +
              'інформацію. Час побудови звіту не замінює дату збору.',
          ],
          [
            'Чому частина інформації може бути відсутня?',
            'Не всі процедури мають додаткові відомості або оцінку. У різні періоди діяли ' +
              'різні правила оприлюднення. «Немає даних» означає невідоме значення, а не нуль ' +
              'чи відсутність сигналу.',
          ],
        ].map(([question, answer]) => (
          <details key={question} className="border-t border-border py-1">
            <summary className="cursor-pointer py-4 text-sm font-semibold leading-6">{question}</summary>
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

export function NotFoundPage() {
  return (
    <>
      <h1 className="mb-7">Сторінку не знайдено</h1>
      <EmptyState description="Перевірте адресу або поверніться до огляду.">
        <Button asChild>
          <Link to="/dashboard">До огляду</Link>
        </Button>
      </EmptyState>
    </>
  )
}

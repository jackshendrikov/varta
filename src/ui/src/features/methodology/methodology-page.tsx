import { ArrowRight, ClipboardCheck, Database, FileSearch } from 'lucide-react'
import { Card } from '@/components/ui/card'
import { ModelBlock } from './model-block'

const SOURCES = [
  {
    title: 'Перелік завершених закупівель',
    description:
      'Початковий перелік процедур Prozorro сформовано з CSV-набору, опублікованого на Kaggle. Він визначає коло ' +
      'дослідження: скасовані та незавершені процедури до нього не входять. Період і повноту ' +
      'поточного знімка показано в розділі «Аналітика».',
  },
  {
    title: 'Деталі та документи Prozorro',
    description:
      'Для частини процедур додатково зібрано відомості через відкритий API Prozorro. ' +
      'Повнота таких відомостей відрізняється, тому кожен розділ показує охоплення поруч із числами.',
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
    description: 'Порівнянна сукупність: лише її можна зіставляти за часом.',
  },
  {
    title: 'Добровільне розкриття',
    description:
      'Для сум до 50 тис. грн з 19.10.2022 оприлюднення не обов’язкове, тому сукупність самовідібрана. ' +
      'Результати для цього порога слід читати як нижню оцінку.',
  },
  {
    title: 'Відкладене розкриття',
    description:
      'Для прямих договорів за постановою № 169 (28.02–18.10.2022) звіти відкладено законом до завершення ' +
      'воєнного стану. Ці дані неповні й виключені з усіх порівнянь за часом.',
  },
]

const LIMITS = [
  'Бал не є ймовірністю корупції чи порушення: він лише впорядковує процедури для перевірки.',
  'Система не встановлює юридичних фактів і не оцінює переплату; цінового еталона й графіка переплати немає.',
  'Концентрація постачальників, серії й історія пар — окремі сигнали контексту, а не причини бала.',
  'Показник замовника — агрегат для відбору, а не валідована оцінка ризику замовника.',
  'Висновок користувача — його думка про сигнал. Він бачив бал під час оцінки, тому це не незалежна ' +
    'перевірка моделі; висновки не використовуються для навчання й не змінюють модель.',
  'Суми різних валют не додаються; поріг зіставляється з очікуваною вартістю як опубліковано, ' +
    'без приведення до суми без ПДВ.',
]

const FAQ = [
  [
    'Що означає високий пріоритет?',
    'Модель допомагає впорядкувати чергу перевірок. Позначка «Верхній 1%» означає, що бал процедури входить до ' +
      'найвищих серед оцінених процедур; однаковий бал дає однакову позначку. Це не доводить порушення, а ' +
      'нижчий бал не гарантує його відсутності.',
  ],
  [
    'Наскільки свіжі дані?',
    'Аналіз ґрунтується на раніше зібраних відомостях і не оновлюється в реальному часі. Дата отримання ' +
      'даних, коли вона відома, показує, на який момент зібрано інформацію. Час побудови знімка її не ' +
      'замінює, а дата актуальності джерел може бути не встановлена.',
  ],
  [
    'Чому частина інформації може бути відсутня?',
    'Не всі процедури мають додаткові відомості або оцінку. У різні періоди діяли різні правила ' +
      'оприлюднення. «Немає даних» означає невідоме значення, а не нуль чи відсутність сигналу.',
  ],
]

/** Довідник: статичний текст для всіх, актуальні дані про модель і знімок — лише після входу. */
export function MethodologyPage() {
  return (
    <div className="space-y-8">
      <div>
        <p className="eyebrow">Довідник Varta</p>
        <h1>Дані зрозумілі. Перевірки обґрунтовані.</h1>
        <p className="page-description">
          Коротко про те, як обрати закупівлю для перевірки та правильно прочитати результати. Знімок даних — збережена
          версія отриманих відомостей, а не оновлення в реальному часі.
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
              'Почніть із процедур, яким система надала вищий пріоритет. ' +
                'Зважайте на період, валюту та наявність даних.',
            ],
            [
              '02',
              'Перевірте пояснення',
              'Зіставте сигнали з умовами закупівлі та документами Prozorro. ' +
                'Пропущені дані не означають відсутності ризику.',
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
          Бал — пріоритет перевірки. Модель враховує характеристики процедури й попередні висновки Держаудитслужби,
          опубліковані до дати процедури. Пояснення на картці показує, які ознаки підвищили або знизили пріоритет.
        </p>
        <details className="mt-3 text-sm">
          <summary className="min-h-11 cursor-pointer py-3 font-semibold">Як обчислюється бал</summary>
          <p className="text-sm leading-7 text-muted-foreground">
            Адитивна логістична модель додає базове значення й внески ознак у шкалі log-odds, а потім застосовує функцію
            sigmoid до всієї суми. До кожного внеску окремо sigmoid не застосовується.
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

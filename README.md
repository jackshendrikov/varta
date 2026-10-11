<a id="readme-top"></a>
<div align="center">
  <img src="src/ui/public/varta-mark.svg" alt="Логотип Varta: літера V із радаром" width="112" height="112">
  <h1>Varta</h1>
  <p><b>Оцінювання ризиків неконкурентних процедур у публічних закупівлях Prozorro</b></p>
  <p>Конвеєр даних, пояснюваний скоринг, FastAPI і React. Від 12,9 млн процедур до короткого списку того, що варто перевірити першим.</p>
  <p>
    <img src="https://img.shields.io/badge/python-3.13-08BEB5?style=flat-square&logo=python&logoColor=white&labelColor=03292D" alt="Python 3.13">
    <img src="https://img.shields.io/badge/FastAPI-backend-08BEB5?style=flat-square&logo=fastapi&logoColor=white&labelColor=03292D" alt="FastAPI">
    <img src="https://img.shields.io/badge/PostgreSQL-18-08BEB5?style=flat-square&logo=postgresql&logoColor=white&labelColor=03292D" alt="PostgreSQL 18">
    <img src="https://img.shields.io/badge/React-19-08BEB5?style=flat-square&logo=react&logoColor=white&labelColor=03292D" alt="React 19">
    <img src="https://img.shields.io/badge/mypy-strict-08BEB5?style=flat-square&labelColor=03292D" alt="mypy strict">
    <img src="https://img.shields.io/badge/domain_coverage-99.78%25-10E5DD?style=flat-square&labelColor=03292D" alt="Покриття домену 99.78%">
  </p>
</div>

## 📑 Зміст

| 🧭 Огляд | ⚙️ Як влаштовано | 🚀 Робота з проєктом |
|---|---|---|
| [Про проєкт](#about)<br>[Можливості](#features)<br>[Результати в цифрах](#results)<br>[Дорожня карта](#roadmap) | [Як працює оцінка](#method)<br>[Архітектура](#architecture)<br>[Технології](#stack)<br>[Архітектурні принципи](#principles) | [Швидкий старт](#quick-start)<br>[Команди](#commands)<br>[Розробка](#development)<br>[Структура](#structure) · [Якість](#quality) |

<a id="about"></a>

## 🎯 Про проєкт

Переважна частина коштів у публічних закупівлях України воєнного періоду витрачається **поза конкурентними торгами**.
Відомі індекси корупційного ризику побудовані навколо поведінки учасників торгів, і їхнім ядром здебільшого є
індикатор єдиної пропозиції. Там, де торгів не було взагалі (прямі договори, звіти про укладений договір,
переговорна процедура), такі індикатори **не мають області визначення**.

Varta оцінює ризик за ознаками, що обчислюються **без даних про пропозиції учасників**: структурними, часовими,
концентраційними. Метод має **два контури**: бал адитивної моделі там, де є достатньо мічених прикладів, і прозора
черга за предметними індикаторами для процедур поза областю моделі. Метод доведено до працездатного сервісу,
розгорнутого для запрошених користувачів. Бал і рівень черги є підказкою, куди дивитися першим, а не вироком
і не ймовірністю порушення.

<table>
<tr>
<td width="33%" valign="top">

**📥 Дані**<br>
Відкритий CSV-каркас 2022-2025 (12,88 млн записів) і первинний збір із публічного API Prozorro: стратифікована вибірка для верифікації та суцільне збагачення аналітичної сукупності.

</td>
<td width="33%" valign="top">

**⚙️ Метод**<br>
Індикатори скупчення біля порогів, дроблення, концентрації, часових аномалій та історії пар замовник-постачальник. Адитивна модель, навчена на результатах моніторингів Держаудитслужби, і правила черги I1-I4 поза її областю.

</td>
<td width="33%" valign="top">

**🖥️ Сервіс**<br>
FastAPI з email-входом і серверними сесіями та React SPA для відбору процедур, профілів замовників, макроаналітики й особистих перевірок.

</td>
</tr>
</table>

> [!IMPORTANT]
> **Правило номер один:** відкритий датасет є лише вибірковим каркасом, а не джерелом істини.
> Кожне число роботи походить або з власного прогону конвеєра, або з вибіркової оцінки з довірчим інтервалом.

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="features"></a>

## ✨ Можливості

| | Розділ | Що дає |
|:---:|---|---|
| 🧭 | **Огляд** | Загальна картина й точка входу: з чого почати перевірку. |
| 🔎 | **Процедури** | Відбір за періодом, регіоном, предметом закупівлі й групою пріоритету. Фільтри живуть в URL, стрічка гортається keyset-курсором. |
| 🧭 | **Черга за індикаторами** | Процедури поза областю моделі, впорядковані правилами I1-I4 і рівнями I-1…I-3, з поясненням кожного правила, порогом і процедурами серії. |
| 🧾 | **Картка процедури** | Реквізити, правовий контекст (поріг, вимога, режим оприлюднення, нормативний акт), пояснення бала у внесках log-odds, предметні індикатори, моніторинги аудиторів до й після дати процедури, пов'язані процедури. |
| 🏛️ | **Замовники** | Профіль організації: агрегати, зрізи за періодом і CPV, постачальники, серії процедур, моніторинги. |
| 📋 | **Мої перевірки** | Приватна черга з доказами, нотатками й власним висновком. Ревізії, захист від конкурентних записів, ідемпотентність. |
| 🔖 | **Збережені запити** | Набори фільтрів, до яких повертаєтеся найчастіше. |
| 📈 | **Аналітика** | Кількості й суми з урахуванням повноти та режиму розкриття даних, карта регіонів. |
| 📖 | **Як працює Varta** | Відкрита методика: звідки дані, два контури оцінювання, що означають предметні індикатори і чого система **не** робить. |

<details>
<summary><b>Під капотом</b></summary>

- 🔐 Вхід за одноразовим кодом на email (лист з текстовою й HTML-версією та вбудованим логотипом) і серверні cookie-сесії, без JWT у `localStorage`.
- 🧮 Пояснюваність за побудовою: сервер розкладає бал на адитивні внески, UI лише відображає їх і має табличну альтернативу графіку.
- 📜 Пагінація тільки keyset, з HMAC-курсором, прив'язаним до набору даних, фільтра й сортування.
- 📦 Атомарна публікація вітрин: версійні проєкції в PostgreSQL, `COPY ... FROM STDIN (FORMAT BINARY)`, індекси після завантаження.
- 🧷 Відтворюваність: незмінні snapshot-пакети з SHA-256, кожен крок конвеєра пише `meta_pipeline_run` з git SHA і параметрами.
- ♿ Доступність і адаптивність: перевірки axe, клавіатурна навігація, мобільні макети, віртуалізовані таблиці.

</details>

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="method"></a>

## 🧠 Як працює оцінка

```mermaid
flowchart LR
    T["Процедура без<br/>конкурентних торгів"] --> S{"Сума й правила<br/>публікації в області<br/>підтримки моделі?"}
    S -- так --> F["Ознаки: структурні,<br/>часові, концентраційні,<br/>історія"]
    F --> M["Адитивна модель,<br/>навчена на моніторингах<br/>Держаудитслужби"]
    M --> R["Ранг серед процедур<br/>схожого масштабу суми"]
    R --> A["Група A: верхній 1%"]
    R --> B["Група B: наступні 4%"]
    R --> C["Група C: решта"]
    S -- ні --> Q["Правила I1-I4<br/>без ваг"]
    Q --> L1["Рівень I-1"]
    Q --> L2["Рівень I-2"]
    Q --> L3["Рівень I-3<br/>лише за фільтром"]

    classDef core fill:#03292D,stroke:#08BEB5,color:#E2FFFD
    classDef hot fill:#4A1D17,stroke:#FF725E,color:#FFE3DE
    classDef muted fill:#0B1F24,stroke:#2E5A5E,color:#9FC9C6
    class T,F,M,R,Q core
    class A,B,L1 hot
    class C,L2,L3 muted
```

**Перший контур: бал моделі.** Область підтримки: гривневі процедури з обов'язковим оприлюдненням і очікуваною
вартістю від 99 550 грн (нижче мічених прикладів замало для навчання). Бал порядковий: його читають як групу A/B/C у
межах схожої суми, а не як відсоток ризику. Бал залежить від суми й не виявляє дроблення, тож саме для цього потрібен
другий контур.

**Другий контур: черга за предметними індикаторами.** Охоплює завершені неконкурентні процедури у гривнях із
обов'язковим оприлюдненням від 19.10.2022, для яких немає бала (насамперед суми 50-99,55 тис. грн). Правила фіксовані:

| Правило | Що перевіряє |
|---|---|
| **I1** | Серія процедур одного замовника з тим самим постачальником і CPV за 30 днів досягає порога, якого жоден договір окремо не досягає |
| **I2** | Очікувана вартість лежить у смузі 1 % нижче найближчого порога |
| **I3** | Індекс концентрації витрат замовника не менший за 0,25 за наявності щонайменше 5 його процедур за 365 днів (для процедур до 19.10.2023 не оцінюється: вікно перетинає відкладений період) |
| **I4** | Щонайменше 3 попередні договори тієї самої пари замовник-постачальник за 365 днів |

Рівень I-1: правило порога (I1 або I2) разом із I3 чи I4; I-2: лише правило порога; I-3: лише I3 та/або I4.
Невідоме значення правила є станом `unknown`, а не відсутністю сигналу. Індикатор не є балом і ймовірністю.

**Сімейства індикаторів** (`src/varta/domain/indicators/`):

| Індикатор | Що ловить |
|---|---|
| `bunching` | Скупчення очікуваних вартостей одразу під значущими порогами на дату процедури |
| `splitting` | Серії дрібних процедур, які разом перетинають поріг, як ознака дроблення |
| `concentration` | Концентрацію замовника на постачальниках (індекс Герфіндаля-Гіршмана) |
| `temporal` | Аномалії місячної активності відносно базового рівня, міжрегіональні договори |
| `supplier_history` · `pair_history` | Історію постачальника й пари замовник-постачальник **у вікні до дати процедури** |
| `context` | Масштаб суми, відношення суми до застосовного порога, період дії порогів |

> [!TIP]
> Пороги не захардкоджені. Застосовний поріг визначає `ThresholdResolver` над `data/external/thresholds.csv`
> з датами дії та режимом розкриття (`mandatory` / `voluntary` / `deferred`). У вікні 28.02-28.06.2022 порогів
> немає за законом, тож порожня множина є коректним результатом, а не помилкою даних.

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="architecture"></a>

## 🏗️ Архітектура

```mermaid
flowchart LR
    subgraph SRC["Джерела"]
        CSV[("CSV-каркас<br/>2022-2025")]
        API(["Prozorro<br/>public API"])
        EXT[("Довідники<br/>data/external")]
    end

    subgraph LAKE["Озеро даних: Polars, DuckDB, Parquet"]
        RAW["raw<br/>незмінний"] --> BR["bronze"] --> SI["silver<br/>snapshot"] --> GO["gold<br/>індикатори, скоринг"]
    end

    subgraph SERVE["Сервіс"]
        PG[("PostgreSQL 18<br/>вітрини + workspace")]
        FA["FastAPI"]
        UI["React SPA"]
    end

    CSV --> RAW
    API -- "httpx + asyncio" --> RAW
    EXT --> SI
    GO -- "COPY BINARY" --> PG
    PG --> FA -- "OpenAPI, typed client" --> UI

    classDef src fill:#01181F,stroke:#0AA69F,color:#BFFFFA
    classDef lake fill:#03292D,stroke:#08BEB5,color:#E2FFFD
    classDef serve fill:#063D3D,stroke:#5BFFF8,color:#FFFFFF
    class CSV,API,EXT src
    class RAW,BR,SI,GO lake
    class PG,FA,UI serve
```

- Шари даних **односпрямовані**: `raw → bronze → silver → gold → PostgreSQL`, назад не пишеться ніколи.
- **Індикатори в PostgreSQL не рахуються ніколи.** База віддає підготовлені вітрини й прості агрегати.
- `src/varta/domain/` містить чисту логіку без I/O, межу перевіряє архітектурний тест.

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="results"></a>

## 📊 Результати в цифрах

| Каркас | Верифікація через API | Оцінено моделлю | ROC AUC, 2025 | У черзі за індикаторами |
|:---:|:---:|:---:|:---:|:---:|
| **12,88 млн**<br><sub>процедур</sub> | **40 000 / 40 000**<br><sub>зіставлено</sub> | **628 411**<br><sub>5,4 % сегмента A, 34,5 % за сумою</sub> | **0,693**<br><sub>95% CI [0,655; 0,729], 959 мічених</sub> | **334 552**<br><sub>I-1 49 327 · I-2 39 129 · I-3 246 096</sub> |

<sub>Джерела: `reports/metrics/support_scoring.json`, `support_validation.json`, `indicator_watchlist.json`, `indicator_watchlist_validation.json`. Звіти генеруються кодом і в репозиторій не потрапляють.</sub>

> [!CAUTION]
> Результати описують **ретроспективне ранжування** на міченому перетині з моніторингами Держаудитслужби
> (базова частка позитивів 0,708). Це не ймовірність корупції, не доказ причинності і не незалежний проспективний тест.
> Ручна перевірка 60 + 60 процедур переваги верхньої групи **не підтвердила**. Для черги за індикаторами мітки ДАСУ
> теж не підтверджують правил: серед мічених процедур області підтримки зі спрацьованим правилом частка підтверджених
> порушень нижча (53,8 % проти 69,3 %), а сліпа перевірка рівня I-1 має обмеження (рецензент бачив суму, у контролі
> 73 % «недостатньо інформації»). Ці негативні результати є частиною роботи.

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="stack"></a>

## 🛠️ Технології

<table>
<tr>
<td><b>Дані й аналітика</b></td>
<td>
<img src="https://img.shields.io/badge/Polars-CD792C?style=for-the-badge&logo=polars&logoColor=white" alt="Polars">
<img src="https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black" alt="DuckDB">
<img src="https://img.shields.io/badge/Parquet_(zstd)-50ABF1?style=for-the-badge&logo=apacheparquet&logoColor=white" alt="Parquet">
<img src="https://img.shields.io/badge/httpx_+_asyncio-03292D?style=for-the-badge&logo=python&logoColor=white" alt="httpx">
</td>
</tr>
<tr>
<td><b>Моделювання</b></td>
<td>
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge&logo=microsoft&logoColor=white" alt="LightGBM">
<img src="https://img.shields.io/badge/matplotlib-11557C?style=for-the-badge" alt="matplotlib">
</td>
</tr>
<tr>
<td><b>Backend</b></td>
<td>
<img src="https://img.shields.io/badge/Python_3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
<img src="https://img.shields.io/badge/Pydantic_v2-E92063?style=for-the-badge&logo=pydantic&logoColor=white" alt="Pydantic">
<img src="https://img.shields.io/badge/SQLAlchemy_2.0-D71F00?style=for-the-badge&logo=sqlalchemy&logoColor=white" alt="SQLAlchemy">
<img src="https://img.shields.io/badge/Typer-03292D?style=for-the-badge&logo=typer&logoColor=white" alt="Typer">
</td>
</tr>
<tr>
<td><b>Сховище</b></td>
<td>
<img src="https://img.shields.io/badge/PostgreSQL_18-4169E1?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL">
<img src="https://img.shields.io/badge/psycopg_3-336791?style=for-the-badge&logo=postgresql&logoColor=white" alt="psycopg">
<img src="https://img.shields.io/badge/Alembic-6BA81E?style=for-the-badge" alt="Alembic">
</td>
</tr>
<tr>
<td><b>Frontend</b></td>
<td>
<img src="https://img.shields.io/badge/React_19-20232A?style=for-the-badge&logo=react&logoColor=61DAFB" alt="React">
<img src="https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript">
<img src="https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white" alt="Vite">
<img src="https://img.shields.io/badge/Tailwind_CSS-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white" alt="Tailwind">
<img src="https://img.shields.io/badge/shadcn/ui-000000?style=for-the-badge&logo=shadcnui&logoColor=white" alt="shadcn/ui">
<img src="https://img.shields.io/badge/TanStack-FF4154?style=for-the-badge&logo=reactquery&logoColor=white" alt="TanStack">
<img src="https://img.shields.io/badge/Recharts-22B5BF?style=for-the-badge" alt="Recharts">
</td>
</tr>
<tr>
<td><b>Якість та інфраструктура</b></td>
<td>
<img src="https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest">
<img src="https://img.shields.io/badge/Vitest-6E9F18?style=for-the-badge&logo=vitest&logoColor=white" alt="Vitest">
<img src="https://img.shields.io/badge/Playwright-2EAD33?style=for-the-badge&logo=playwright&logoColor=white" alt="Playwright">
<img src="https://img.shields.io/badge/Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black" alt="Ruff">
<img src="https://img.shields.io/badge/uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white" alt="uv">
<img src="https://img.shields.io/badge/Docker_Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker">
<img src="https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white" alt="GitHub Actions">
</td>
</tr>
<tr>
<td><b>Production</b></td>
<td>
<img src="https://img.shields.io/badge/AWS_EC2_+_S3-FF9900?style=for-the-badge&logo=amazonwebservices&logoColor=white" alt="AWS">
<img src="https://img.shields.io/badge/Cloudflare_Tunnel-F38020?style=for-the-badge&logo=cloudflare&logoColor=white" alt="Cloudflare">
<img src="https://img.shields.io/badge/Caddy-1F88C0?style=for-the-badge&logo=caddy&logoColor=white" alt="Caddy">
</td>
</tr>
</table>

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="quick-start"></a>

## 🚀 Швидкий старт

**Потрібно:** Python 3.13 · [uv](https://docs.astral.sh/uv/) · [Just](https://github.com/casey/just) · Docker · Node 24.19.0 + npm 12.0.2

```bash
# 1. Каркас пакета й залежності
python tools/bootstrap.py
uv sync --all-groups
uv run pre-commit install

# 2. Конфігурація та база
cp .env.example .env          # вписати паролі
docker compose up -d --wait   # varta-postgres, varta-adminer

# 3. Сервіс і інтерфейс
just api                      # http://localhost:8000
npm --prefix src/ui ci
just ui                       # http://127.0.0.1:5173
```

> [!TIP]
> Для локальної розробки встановіть `API_ENVIRONMENT=development` (інтерактивна документація на `/docs`)
> і `API_CORS_ORIGINS=http://localhost:5173`. У production документація вимкнена за замовчуванням.

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="commands"></a>

## ⌨️ Команди

Повний перелік дає `just --list`. Кожен крок конвеєра є окремою ідемпотентною Typer-командою `varta`.

| Група | Команди |
|---|---|
| 🧰 Середовище | `just bootstrap` · `just setup` · `just up` / `just down` |
| ✅ Якість | `just fmt` · `just lint` · `just test` · `just test-int` · `just cov-domain` · **`just check`** |
| 🌐 Збір з API | `just sampling` · `just crawl-verify` · `just scope` · `just crawl-enrich` · `just parse` |
| 🔄 Конвеєр | `just bronze` · `just silver` · `just indicators` · `just score` · `just gold` · `just load` |
| 🗄️ База | `just migrate` · `just db-dump` · `just er` |
| 🧭 Черга | `just indicator-watchlist` · `just load-watchlist` · `varta analysis watchlist validate` · `varta analysis validate-support` |
| 🚢 Реліз | `just deploy` · `just smoke <url>` · `just schedule on\|off\|status` · `just backup-private` |
| 📑 Дисертація | `just metrics` · `just figures` · `just tables` · `just final-run` |
| 🖥️ Застосунок | `just api` · `just ui` · `just ui-check` · `just ui-test-e2e` · `just openapi` |

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="development"></a>

## 🧑‍💻 Розробка

<details>
<summary><b>HTTP-сервіс</b></summary>

`just api` запускає сервер на `http://localhost:8000`.

`just openapi` записує [`openapi.json`](openapi.json) без підключення до БД чи запуску ETL та оновлює TypeScript-типи клієнта.
CI перевіряє відповідність API, OpenAPI та згенерованих типів.

`/healthz` перевіряє процес, `/readyz` перевіряє доступність БД, міграції та активну публікацію.
До появи продуктової публікації readiness повертає `503`. Захищені маршрути без сесії повертають `401`.

</details>

<details>
<summary><b>Черга за предметними індикаторами</b></summary>

Збирач працює над уже опублікованою базою й не змінює її таблиць та `dataset_id`: рядки черги привʼязуються до
наявної публікації, а ідентичність вітрини задає `watchlist_id`. Застосована дельта балів передається явно,
інакше вітрину буде зібрано на застарілих балах.

```bash
just migrate
just indicator-watchlist data/products/<dataset_id> data/products/<score_refresh>/score_refresh_manifest.json
just load-watchlist data/products/watchlist_<watchlist_id>
uv run varta analysis watchlist validate --scope full ...   # параметри: --help
```

Завантаження виконується в одній транзакції через `COPY ... (FORMAT BINARY)`, індекси створюються після нього.

</details>

<details>
<summary><b>Веб-інтерфейс</b></summary>

Залежності фіксує `src/ui/package-lock.json`.

```bash
npm --prefix src/ui ci
just ui            # dev-сервер
just ui-check      # lint, typecheck, unit, build
just ui-test-e2e   # Playwright
```

Галерея компонентів доступна на `/dev/components` лише в режимі розробки. Production-збірка не містить ні її, ні підставних даних.

Для браузерних тестів спочатку встановіть Chromium: `npm --prefix src/ui exec -- playwright install chromium`.
Альтернативно встановлений Chrome обирається змінною `PLAYWRIGHT_CHANNEL=chrome`.

Production SPA потребує маршрутизації невідомих шляхів на `index.html`. Шляхи `/api`, `/healthz`, `/readyz` проксіюються до FastAPI окремо.

</details>

<details>
<summary><b>Узгоджений snapshot збагачення</b></summary>

Після parse потрібних планів `just silver` об'єднує всі локальні `data/bronze/api/*/tenders.parquet`, крім службового `accepted`.
Нових запитів до API немає. Для кожного ID вибирається цілий запис із найбільшим `date_modified`, а за рівності
перша назва плану в лексикографічному порядку. Два відсутні поля назв у старій схемі допускаються як явно
зафіксовані `NULL`, інші розбіжності схем потребують повторного parse.

```bash
just silver
# Явний набір планів:
uv run varta etl silver --plan accepted --source-plan verification --source-plan enrichment_full
# Повернення вже збереженого snapshot за SHA-256 із маніфесту:
just silver-snapshot <snapshot_id>
```

Незмінний пакет у `data/snapshots/<snapshot_id>/` містить вхідні Parquet і довідники, копію фактичного коду
й конфігурації, union із походженням кожного запису, silver, метрики та попередній silver/метрики.
Поточний accepted manifest лежить у `reports/metrics/data_snapshot_manifest.json`, покриття й зміни labeled-вибірки
у `reports/metrics/enrichment_coverage.json` та `reports/tables/cohort_attrition.md`.

Публікація перевіряє контрольні суми й контракт silver, а помилка копіювання відновлює попередні файли.
Після аварійного завершення наступний accepted-виклик спершу відновлює незавершену публікацію.
Команду виконують послідовно, без паралельних читачів і записувачів ETL під час публікації.

Snapshot **ретроспективний**: для старих відповідей час отримання невідомий, і `date_modified` його не замінює.
Після зміни accepted snapshot індикатори, скоринг, gold і залежні оцінки потребують повтору. `just gold`
використовує той самий accepted API union. Окремий `uv run varta etl silver --plan verification` лишається
доступним для відтворення старого одно-планового режиму й не створює accepted manifest.

</details>

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="structure"></a>

## 🗂️ Структура репозиторію

```text
varta/
├── src/
│   ├── varta/
│   │   ├── domain/        # чиста логіка без I/O: індикатори, ознаки, скоринг, пороги
│   │   ├── services/      # ETL, клієнт Prozorro, аналіз, ML, автентифікація
│   │   ├── repository/    # протоколи доступу до даних
│   │   ├── api/           # FastAPI: маршрути, DTO, пагінація, middleware
│   │   ├── db/            # схема й підключення
│   │   ├── viz/           # рисунки дисертації
│   │   └── cli/           # Typer-команди конвеєра
│   └── ui/                # React SPA (Vite, TypeScript strict)
├── tests/                 # unit · integration · contract · architecture · e2e
├── alembic/               # міграції схеми
├── docker/                # образи API/web, скрипти розгортання й резервних копій
├── sql/                   # SQL вітрин
├── config/                # версіонована конфігурація експериментів
├── data/external/         # нормативні довідники (у репозиторії)
├── data/                  # решта шарів даних, лише локально
├── reports/               # згенеровані числа, таблиці й рисунки, лише локально
├── tools/                 # службові скрипти, незалежні від пакета
├── Justfile
├── compose.prod.yml       # production-стек
└── docker-compose.yml     # локальна розробка
```

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="quality"></a>

## 🧪 Якість і тестування

Розробка ведеться за TDD: спочатку тест, потім реалізація. Перед кожним PR `just check` має пройти повністю.

| Гейт | Поріг | Факт |
|---|:---:|:---:|
| Покриття `src/varta/domain/` | 90 % | **99,78 %** |
| Покриття `services` · `repository` · `api` | 80 % | ✅ |
| Покриття проєкту загалом | 75 % | ✅ |
| `mypy --strict` на `src/` | 0 помилок | ✅ |

- 🐍 **4 102** тести Python у 171 модулі: unit, integration з реальним PostgreSQL, контрактні та архітектурні.
- ⚛️ **424** UI-тести (Vitest + Testing Library) у 43 файлах і 10 наборів браузерних сценаріїв Playwright у Chromium, Firefox, WebKit та production-збірці.
- 🧱 Архітектурні тести стежать, щоб домен не імпортував інфраструктуру, а pandas не потрапив у продакшн-шлях.
- 🧪 Індикатори перевіряються на синтетичних кейсах із наперед відомою відповіддю. Зовнішній API мокається через `respx` на реальних збережених відповідях.

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="principles"></a>

## 📐 Архітектурні принципи

- **Гроші без float.** Цілі копійки `Int64` у Polars, `NUMERIC(18,2)` у PostgreSQL, `Decimal` у Python.
- **Пороги за опублікованою очікуваною вартістю.** Сума договору для порогів не використовується, негривневі процедури виключаються зі звітуванням їхньої частки.
- **Без витоку майбутнього.** Показники замовника й постачальника рахуються з таблиці тендерів у вікні до дати процедури. Передобчислені агрегати за весь період до ознак не входять.
- **Режим розкриття є фільтром.** Часові порівняння ведуться лише там, де розкриття обов'язкове в обох періодах.
- **Локальний час.** У базі `TIMESTAMPTZ`, обчислення в UTC, але «місяць» і «квартал» рахуються за київським часом.
- **Приватність.** Персональні дані не потрапляють у логи, звіти, рисунки й відповіді API. У вітрині вони зберігаються хешованими.
- **Наука окремо від продукту.** Наукові дані й модель заморожені. Власні нотатки й вердикти користувачів не використовуються для автоматичного донавчання.

<p align="right"><a href="#readme-top">↑ нагору</a></p>

<a id="roadmap"></a>

## 🗺️ Дорожня карта

- [x] Конвеєр збору й оброблення: CSV-каркас, стратифікована верифікація, суцільне збагачення
- [x] Індикатори, протокол оцінювання й заморожений скорер
- [x] Продуктові вітрини й атомарна публікація в PostgreSQL
- [x] API: процедури, замовники, особистий робочий простір, email-вхід
- [x] UI: огляд, відбір, картка процедури, профіль замовника, перевірки, аналітика, методика
- [x] Другий контур: черга за предметними індикаторами, правовий контекст, валідація розгорнутої моделі
- [x] **Деплой і приймання релізу**: AWS, Cloudflare Tunnel, вхід за запрошеннями

**Джерела даних.** [Prozorro](https://prozorro.gov.ua/) та його відкритий API; результати моніторингів
Державної аудиторської служби України як мітки для навчання й валідації; відкритий CSV-датасет процедур
Prozorro 2022-2025 як вибірковий каркас.

---

<div align="center">
  <img src="src/ui/public/varta-mark.svg" alt="" width="36" height="36"><br>
  <sub><b>Varta</b> · аналітика публічних закупівель для громадського контролю · КПІ ім. Ігоря Сікорського, ФІОТ</sub>
</div>

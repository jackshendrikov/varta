import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

import duckdb
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from sqlalchemy import Index
from sqlalchemy.schema import CreateIndex, DropIndex

from varta.core.exceptions import PipelineError, SchemaError
from varta.db import orm_models  # noqa: F401 - реєструє метадані індексів fact_tender.
from varta.db.base import Base
from varta.db.product_load import copy_parquet_rows
from varta.db.region_summary import refresh_region_summary
from varta.db.score_refresh_schema import AGGREGATE_TABLES, REFRESH_TABLES, ROW_TABLES, RefreshTable, compile_ddl
from varta.services.etl._score_refresh_models import RefreshManifest
from varta.services.etl.score_refresh import verify_refresh_bundle

type Connection = psycopg.Connection[tuple[object, ...]]
type Journal = dict[str, Any]

_LOCK_KEY: Final = "varta.product.publication"
_GIB: Final = 1024**3
# Накладні витрати рядка в купі PostgreSQL: заголовок кортежу, вказівник на рядок і вирівнювання
_ROW_OVERHEAD_BYTES: Final = 32
_FRESH_STATE: Final = "refreshing"
_DONE_STATE: Final = "applied"


@dataclass(frozen=True, slots=True)
class RefreshOptions:
    """Параметри оновлення: розміри пакетів, межі безпеки за місцем і режими запуску."""

    batch_size: int = 100_000
    copy_batch_size: int = 10_000
    vacuum_every: int = 10
    min_free_gb: float = 25.0
    max_growth_gb: float = 20.0
    disk_path: Path | None = None
    resume: bool = False
    api_stopped: bool = False
    dry_run: bool = False
    acceptance: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """Відхиляє параметри, що зробили б цикл оновлення безкінечним або безглуздим."""
        if min(self.batch_size, self.copy_batch_size, self.vacuum_every) < 1:
            raise SchemaError("Розміри пакетів і періодичність VACUUM мають бути додатними")
        if self.min_free_gb < 0 or self.max_growth_gb <= 0:
            raise SchemaError("Межі за місцем мають бути невід'ємними, ліміт зростання - додатним")


@dataclass(frozen=True, slots=True)
class PhaseEstimate:
    """Оцінка місця таблиці: stage, нові версії між VACUUM і найгірший випадок без перевикористання."""

    table: str
    rows: int
    stage_bytes: int
    row_bytes: int
    peak_bytes: int
    worst_bytes: int


@dataclass(slots=True)
class RefreshReport:
    """Підсумок запуску: що перевірено, скільки змінено і як змінився розмір бази."""

    delta_id: str
    dataset_id: str
    status: Literal["dry_run", "applied", "already_applied"]
    rows: dict[str, int]
    lines: list[str] = field(default_factory=list)
    estimates: list[PhaseEstimate] = field(default_factory=list)
    estimated_peak_bytes: int = 0
    db_size_before: int = 0
    db_size_peak: int = 0
    db_size_after: int = 0
    batches: int = 0
    vacuums: int = 0
    resumed: bool = False
    indexes_dropped: tuple[str, ...] = ()
    indexes_restored: tuple[str, ...] = ()
    analyzed: tuple[str, ...] = ()
    acceptance: dict[str, Any] | None = None

    def as_metrics(self) -> dict[str, Any]:
        """Числа, що йдуть у reports/metrics: розмір бази до, на піку й після та кількість пакетів."""
        return {
            "delta_id": self.delta_id,
            "dataset_id": self.dataset_id,
            "status": self.status,
            "rows": self.rows,
            "estimated_peak_bytes": self.estimated_peak_bytes,
            "db_size_before_bytes": self.db_size_before,
            "db_size_peak_bytes": self.db_size_peak,
            "db_size_after_bytes": self.db_size_after,
            "peak_growth_bytes": max(self.db_size_peak - self.db_size_before, 0),
            "batches": self.batches,
            "vacuums": self.vacuums,
            "resumed": self.resumed,
            "indexes_dropped": list(self.indexes_dropped),
            "indexes_restored": list(self.indexes_restored),
            "analyzed": list(self.analyzed),
            "acceptance": self.acceptance,
        }


def _gb(value: float) -> str:
    return f"{value / _GIB:.2f} ГБ"


def _literal(text: str) -> sql.SQL:
    # Текст походить лише з метаданих ORM у коді, не з вводу користувача
    return sql.SQL(text)


def _scalar(connection: Connection, query: sql.SQL | sql.Composed, params: tuple[object, ...] = ()) -> int:
    row = connection.execute(query, params).fetchone()
    if row is None or not isinstance(row[0], int):
        raise SchemaError("Запит перевірки не повернув число")
    return row[0]


def _int(value: object) -> int:
    if not isinstance(value, int):
        raise SchemaError("Запит перевірки не повернув ціле число")
    return value


def _database_size(connection: Connection) -> int:
    return _scalar(connection, sql.SQL("SELECT pg_database_size(current_database())"))


def _stored_manifest(connection: Connection, dataset_id: str) -> dict[str, Any]:
    row = connection.execute("SELECT manifest FROM dataset_publication WHERE dataset_id = %s", (dataset_id,)).fetchone()
    if row is None:
        raise SchemaError("Набір не опубліковано: оновлення на місці неможливе, потрібна повна публікація")
    if not isinstance(row[0], dict):
        raise SchemaError("Manifest опублікованого набору має неочікуваний формат")
    return row[0]


def _fact_indexes() -> list[Index]:
    """Усі вторинні індекси fact_tender: кожне не-HOT оновлення рядка вносило б запис у кожен із них."""
    return sorted(Base.metadata.tables["fact_tender"].indexes, key=lambda index: index.name or "")


def _index_statement(index: Index, *, drop: bool) -> sql.SQL:
    element = DropIndex(index, if_exists=True) if drop else CreateIndex(index, if_not_exists=True)
    return _literal(compile_ddl(element))


def _require_columns(connection: Connection) -> None:
    """Вимагає колонок страт у БД: інакше міграція 0010 ще не застосована."""
    for table in REFRESH_TABLES:
        rows = connection.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_schema = current_schema() "
            "AND table_name = %s",
            (table.target,),
        ).fetchall()
        missing = set(table.copy.columns) - {str(row[0]) for row in rows}
        if missing:
            raise SchemaError(
                f"У таблиці {table.target} немає колонок {', '.join(sorted(missing))}; виконайте alembic upgrade head"
            )


def _free_bytes(options: RefreshOptions) -> tuple[Path, int]:
    path = options.disk_path or Path.cwd()
    return path, shutil.disk_usage(path).free


def _estimate(
    connection: Connection,
    reader: duckdb.DuckDBPyConnection,
    directory: Path,
    manifest: RefreshManifest,
    options: RefreshOptions,
) -> list[PhaseEstimate]:
    """Оцінює місце за розпакованим розміром Parquet і середнім розміром рядка цільової таблиці."""
    estimates = []
    for table in REFRESH_TABLES:
        rows = manifest.files[table.copy.name].rows
        uncompressed = reader.execute(
            "SELECT COALESCE(SUM(total_uncompressed_size), 0) FROM parquet_metadata(?)",
            [str(directory / table.copy.file_name)],
        ).fetchone()
        stage_bytes = (int(uncompressed[0]) if uncompressed else 0) + rows * _ROW_OVERHEAD_BYTES
        stats = connection.execute(
            "SELECT pg_table_size(c.oid), c.reltuples::bigint FROM pg_class c WHERE c.oid = to_regclass(%s)",
            (table.target,),
        ).fetchone()
        size, tuples = (_int(stats[0]), _int(stats[1])) if stats is not None else (0, 0)
        row_bytes = size // tuples if tuples > 0 else (stage_bytes // rows if rows else 0)
        # Між двома VACUUM нові версії рядків накопичуються, мертві версії поки не перевикористані
        window = min(rows, options.vacuum_every * options.batch_size) if table.batched else rows
        estimates.append(
            PhaseEstimate(
                table=table.target,
                rows=rows,
                stage_bytes=stage_bytes,
                row_bytes=row_bytes,
                peak_bytes=stage_bytes + window * row_bytes,
                worst_bytes=stage_bytes + rows * row_bytes,
            )
        )
    return estimates


def _wal_budget(connection: Connection) -> int:
    return _scalar(connection, sql.SQL("SELECT pg_size_bytes(current_setting('max_wal_size'))"))


def _check_space(
    connection: Connection, report: RefreshReport, estimates: list[PhaseEstimate], options: RefreshOptions
) -> list[str]:
    """Звіряє вільне місце диска з оцінкою піку; сам том Docker із процесу недоступний, тож це лише хостовий диск."""
    path, free = _free_bytes(options)
    # Таблиці оновлюються послідовно, stage попередньої видаляється, тож пік - максимум фаз, а не сума
    peak = max((item.peak_bytes for item in estimates), default=0) + _wal_budget(connection)
    report.estimated_peak_bytes = peak
    report.lines.append(
        f"Диск {path}: вільно {_gb(free)}, оцінка піку {_gb(peak)} "
        "(stage + нові версії рядків між VACUUM + max_wal_size), "
        f"мінімальний залишок {options.min_free_gb:.1f} ГБ"
    )
    report.lines.append(
        f"pg_database_size: {_gb(report.db_size_before)}; ліміт зростання за запуск {options.max_growth_gb:.1f} ГБ"
    )
    problems = []
    if free - peak < options.min_free_gb * _GIB:
        problems.append(
            f"після оціненого піку {_gb(peak)} на диску {path} лишилось би {_gb(free - peak)}, "
            f"потрібно щонайменше {options.min_free_gb:.1f} ГБ"
        )
    biggest = max((item.stage_bytes for item in estimates), default=0)
    if biggest > options.max_growth_gb * _GIB:
        problems.append(
            f"stage найбільшої таблиці ({_gb(biggest)}) перевищує ліміт зростання {options.max_growth_gb:.1f} ГБ"
        )
    return problems


class _Journal:
    """Журнал прогресу в dataset_publication.manifest.score_refresh; кожен запис атомарний із пакетом."""

    def __init__(self, connection: Connection, dataset_id: str, state: Journal) -> None:
        self._connection = connection
        self._dataset_id = dataset_id
        self.state = state

    def save(self, **fields: object) -> None:
        """Зливає поля у стан і записує його у тій самій транзакції, що й сама робота."""
        self.state.update(fields)
        self._connection.execute(
            "UPDATE dataset_publication SET manifest = jsonb_set(manifest, '{score_refresh}', %s) "
            "WHERE dataset_id = %s",
            (Jsonb(self.state), self._dataset_id),
        )

    def mark_done(self, name: str) -> None:
        self.save(done=[*self.state["done"], name])


def _update_rows_batch(
    connection: Connection, table: RefreshTable, dataset_id: str, after: str, size: int
) -> tuple[str | None, int, int]:
    """Оновлює один діапазон ключів keyset-методом; повертає верхню межу, кількість у stage та оновлених рядків."""
    key = sql.Identifier(table.key[0])
    bounds = connection.execute(
        sql.SQL(
            "SELECT max({key}), count(*) FROM (SELECT {key} FROM {stage} WHERE {key} > %s ORDER BY {key} LIMIT %s) b"
        ).format(key=key, stage=sql.Identifier(table.stage)),
        (after, size),
    ).fetchone()
    if bounds is None or bounds[0] is None:
        return None, 0, 0
    high, staged = str(bounds[0]), _int(bounds[1])
    assignments = sql.SQL(", ").join(
        sql.SQL("{column} = s.{column}").format(column=sql.Identifier(column)) for column in table.refreshed
    )
    cursor = connection.execute(
        sql.SQL(
            "UPDATE {target} f SET {assignments} FROM {stage} s "
            "WHERE f.dataset_id = %s AND f.{key} = s.{key} AND s.{key} > %s AND s.{key} <= %s"
        ).format(
            target=sql.Identifier(table.target), assignments=assignments, stage=sql.Identifier(table.stage), key=key
        ),
        (dataset_id, after, high),
    )
    return high, staged, cursor.rowcount


class _Refresh:
    """Виконує оновлення на місці: stage, видалення індексів, пакетні UPDATE, агрегати, відновлення індексів."""

    def __init__(
        self,
        connection: Connection,
        reader: duckdb.DuckDBPyConnection,
        manifest: RefreshManifest,
        directory: Path,
        options: RefreshOptions,
        report: RefreshReport,
        journal: _Journal,
    ) -> None:
        self._connection = connection
        self._reader = reader
        self._manifest = manifest
        self._directory = directory
        self._options = options
        self._report = report
        self._journal = journal
        self._dataset_id = manifest.base_dataset_id

    def run(self) -> None:
        """Проходить фази за журналом; завершені фази пропускає, тож перезапуск продовжує з місця зупинки."""
        for table in ROW_TABLES:
            if table.target in self._journal.state["done"]:
                continue
            if self._manifest.files[table.copy.name].rows:
                self._ensure_stage(table)
                if table.target == "fact_tender":
                    self._drop_indexes()
                self._apply_rows(table)
                self._vacuum(table)
            self._finish(table)
        for table in AGGREGATE_TABLES:
            if table.target in self._journal.state["done"]:
                continue
            self._ensure_stage(table)
            self._apply_aggregate(table)
        self._restore_indexes()
        self._analyze()
        self._finalize()

    def _guard(self) -> None:
        """Зупиняє оновлення, якщо база зросла понад ліміт або на диску лишилось менше мінімуму."""
        size = _database_size(self._connection)
        self._report.db_size_peak = max(self._report.db_size_peak, size)
        if size - self._report.db_size_before > self._options.max_growth_gb * _GIB:
            raise PipelineError(
                f"Розмір бази зріс на {_gb(size - self._report.db_size_before)}, що перевищує ліміт "
                f"{self._options.max_growth_gb:.1f} ГБ; зупинено, продовжте з --resume"
            )
        path, free = _free_bytes(self._options)
        if free < self._options.min_free_gb * _GIB:
            raise PipelineError(
                f"На диску {path} лишилось {_gb(free)}, менше мінімуму {self._options.min_free_gb:.1f} ГБ; "
                "зупинено, продовжте з --resume"
            )

    def _ensure_stage(self, table: RefreshTable) -> None:
        """Створює UNLOGGED stage одним атомарним кроком; наявний повний stage перевикористовується."""
        stage = sql.Identifier(table.stage)
        rows = self._manifest.files[table.copy.name].rows
        exists = self._connection.execute("SELECT to_regclass(%s)", (table.stage,)).fetchone()
        if exists is not None and exists[0] is not None:
            staged = _scalar(self._connection, sql.SQL("SELECT count(*) FROM {}").format(stage))
            if staged == rows:
                return
        columns = sql.SQL(", ").join(map(sql.Identifier, table.copy.columns))
        keys = sql.SQL(", ").join(map(sql.Identifier, table.key))
        with self._connection.transaction():
            self._connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(stage))
            self._connection.execute(
                sql.SQL("CREATE UNLOGGED TABLE {} AS SELECT {} FROM {} WITH NO DATA").format(
                    stage, columns, sql.Identifier(table.target)
                )
            )
            copied = copy_parquet_rows(
                self._connection,
                self._reader,
                table.copy,
                self._directory / table.copy.file_name,
                stage,
                self._options.copy_batch_size,
            )
            if copied != rows:
                raise SchemaError(f"Кількість рядків не збігається: {table.copy.name}")
            self._connection.execute(sql.SQL("ALTER TABLE {} ADD PRIMARY KEY ({})").format(stage, keys))
        self._connection.execute(sql.SQL("ANALYZE {}").format(stage))
        self._guard()

    def _drop_indexes(self) -> None:
        """Видаляє всі вторинні індекси до масового UPDATE; повторний виклик добирає ті, що лишились після обриву."""
        indexes = _fact_indexes()
        dropped = list(
            dict.fromkeys([*self._journal.state["indexes_dropped"], *(str(index.name) for index in indexes)])
        )
        with self._connection.transaction():
            for index in indexes:
                self._connection.execute(_index_statement(index, drop=True))
            self._journal.save(indexes_dropped=dropped)
        self._report.indexes_dropped = tuple(dropped)

    def _apply_rows(self, table: RefreshTable) -> None:
        """Пакети за діапазонами ключа; кожен пакет і запис прогресу - одна транзакція."""
        after = str(self._journal.state["after"].get(table.target, ""))
        batches = 0
        while True:
            with self._connection.transaction():
                high, staged, updated = _update_rows_batch(
                    self._connection, table, self._dataset_id, after, self._options.batch_size
                )
                if high is None:
                    return
                if staged != updated:
                    raise SchemaError(f"У {table.target} оновлено {updated} рядків замість {staged}")
                self._journal.save(after={**self._journal.state["after"], table.target: high})
            after = high
            batches += 1
            self._report.batches += 1
            self._guard()
            if batches % self._options.vacuum_every == 0:
                self._vacuum(table)

    def _vacuum(self, table: RefreshTable) -> None:
        # Мертві версії рядків потрапляють у FSM і перевикористовуються наступними пакетами, а таблиця не росте
        self._connection.execute(sql.SQL("VACUUM {}").format(sql.Identifier(table.target)))
        self._report.vacuums += 1
        self._guard()

    def _finish(self, table: RefreshTable) -> None:
        with self._connection.transaction():
            self._connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(table.stage)))
            self._journal.mark_done(table.target)

    def _apply_aggregate(self, table: RefreshTable) -> None:
        """Перераховані значення переносяться в наявні рядки; ключі й колонки, незалежні від бала, мусять збігатися."""
        stage, target = sql.Identifier(table.stage), sql.Identifier(table.target)
        same_key = sql.SQL(" AND ").join(
            sql.SQL("t.{key} = s.{key}").format(key=sql.Identifier(key)) for key in table.key
        )
        first = sql.Identifier(table.key[0])
        drift = sql.SQL(" OR ").join(
            sql.SQL("s.{column} IS DISTINCT FROM t.{column}").format(column=sql.Identifier(column))
            for column in table.static
        )
        assignments = sql.SQL(", ").join(
            sql.SQL("{column} = s.{column}").format(column=sql.Identifier(column)) for column in table.refreshed
        )
        with self._connection.transaction():
            mismatched = _scalar(
                self._connection,
                sql.SQL(
                    "SELECT count(*) FROM {stage} s FULL JOIN (SELECT * FROM {target} WHERE dataset_id = %s) t "
                    "ON {same_key} WHERE s.{first} IS NULL OR t.{first} IS NULL OR {drift}"
                ).format(stage=stage, target=target, same_key=same_key, first=first, drift=drift),
                (self._dataset_id,),
            )
            if mismatched:
                raise SchemaError(
                    f"Агрегат {table.target} не збігається з опублікованим набором за ключами чи сталими колонками"
                )
            self._connection.execute(
                sql.SQL(
                    "UPDATE {target} t SET {assignments} FROM {stage} s WHERE t.dataset_id = %s AND {same_key}"
                ).format(target=target, assignments=assignments, stage=stage, same_key=same_key),
                (self._dataset_id,),
            )
            self._connection.execute(sql.SQL("DROP TABLE {}").format(stage))
            self._journal.mark_done(table.target)
        self._connection.execute(sql.SQL("VACUUM {}").format(target))
        self._report.vacuums += 1

    def _restore_indexes(self) -> None:
        """Відновлює індекси після всіх оновлень; CREATE INDEX IF NOT EXISTS робить крок повторюваним."""
        names = list(self._journal.state["indexes_dropped"])
        by_name = {index.name: index for index in _fact_indexes()}
        for name in names:
            self._connection.execute(_index_statement(by_name[name], drop=False))
            self._guard()
        self._report.indexes_restored = tuple(names)

    def _analyze(self) -> None:
        analyzed = []
        for table in REFRESH_TABLES:
            self._connection.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(table.target)))
            analyzed.append(table.target)
        self._report.analyzed = tuple(analyzed)

    def _finalize(self) -> None:
        """Оновлює публікацію: модель, ознаки, покриття й підсумок; dataset_id та active_dataset лишаються."""
        refresh_region_summary(self._connection, self._dataset_id)
        stored = _stored_manifest(self._connection, self._dataset_id)
        delta = self._manifest.model_dump(mode="json")
        previous = self._journal.state["previous"]
        summary = {
            "state": _DONE_STATE,
            "delta_id": delta["delta_id"],
            "revision": delta["delta_id"],
            "applied_at": datetime.now(UTC).isoformat(),
            "model_id": delta["model_id"],
            "model_sha256": delta["model_sha256"],
            "previous": previous,
            "rows": self._report.rows,
            "acceptance": self._options.acceptance,
        }
        merged = {
            **stored,
            "built_at": delta["built_at"],
            "model_id": delta["model_id"],
            "model_sha256": delta["model_sha256"],
            "feature_names": delta["feature_names"],
            "training_start": delta["training_start"],
            "training_end": delta["training_end"],
            "stratification": delta["stratification"],
            "assets": delta["assets"],
            "source_sha256": {**stored["source_sha256"], **delta["source_sha256"]},
            "coverage": {**stored["coverage"], "scored": delta["coverage"]["scored"]},
            "score_refresh": summary,
        }
        model = (self._directory / "model.json").read_text(encoding="utf-8")
        vocabulary = (self._directory / "vocabulary.json").read_text(encoding="utf-8")
        with self._connection.transaction():
            self._connection.execute(
                "UPDATE dataset_publication SET manifest = %s, model_artifact = %s::jsonb, "
                "category_vocabulary = %s::jsonb WHERE dataset_id = %s",
                (Jsonb(merged), model, vocabulary, self._dataset_id),
            )


def _decide(
    stored: dict[str, Any], manifest: RefreshManifest, options: RefreshOptions
) -> Literal["fresh", "resume", "applied"]:
    """Визначає режим за журналом: застосовано, перервано або ще не починалось; чужі стани відхиляє."""
    journal = stored.get("score_refresh")
    if journal is None:
        if (
            stored.get("dataset_id") != manifest.base_dataset_id
            or stored.get("model_sha256") != manifest.base_model_sha256
        ):
            raise SchemaError("Опублікований набір не відповідає базі, від якої побудовано дельту")
        return "fresh"
    if journal.get("delta_id") != manifest.delta_id:
        raise SchemaError(
            f"Для набору вже є оновлення {str(journal.get('delta_id'))[:12]} у стані {journal.get('state')}; "
            "інша дельта не застосовується поверх нього"
        )
    if journal.get("state") == _DONE_STATE:
        return "applied"
    if not options.resume:
        raise SchemaError("Попереднє оновлення перервано; продовжте його з --resume")
    return "resume"


def _inspect(
    connection: Connection,
    reader: duckdb.DuckDBPyConnection,
    directory: Path,
    manifest: RefreshManifest,
    options: RefreshOptions,
    report: RefreshReport,
) -> tuple[dict[str, Any], Literal["fresh", "resume", "applied"]]:
    """Спільна для запуску й dry-run перевірка стану, схеми, сукупності та місця."""
    stored = _stored_manifest(connection, manifest.base_dataset_id)
    mode = _decide(stored, manifest, options)
    report.db_size_before = _database_size(connection)
    report.lines.append(f"Набір {manifest.base_dataset_id[:12]}: режим {mode}, дельта {manifest.delta_id[:12]}")
    if mode == "applied":
        return stored, mode
    _require_columns(connection)
    report.lines.append("Схема: колонки страт у fact_tender і buyer_summary наявні")
    if mode == "fresh":
        catalog = _scalar(
            connection, sql.SQL("SELECT count(*) FROM fact_tender WHERE dataset_id = %s"), (manifest.base_dataset_id,)
        )
        if catalog != manifest.coverage["catalog"]:
            raise SchemaError(f"У fact_tender {catalog} рядків, у дельті очікується {manifest.coverage['catalog']}")
        scored = _scalar(
            connection,
            sql.SQL("SELECT count(*) FROM fact_tender WHERE dataset_id = %s AND score_final IS NOT NULL"),
            (manifest.base_dataset_id,),
        )
        if scored != manifest.base_scored:
            raise SchemaError(f"У fact_tender {scored} скорованих рядків, у базі дельти {manifest.base_scored}")
        report.lines.append(
            f"Сукупність: {catalog} процедур, скорованих зараз {scored}, після оновлення {manifest.coverage['scored']}"
        )
    estimates = _estimate(connection, reader, directory, manifest, options)
    report.estimates = estimates
    problems = _check_space(connection, report, estimates, options)
    if problems and not options.dry_run:
        raise PipelineError("Перевірку місця не пройдено: " + "; ".join(problems))
    report.lines.extend(f"ПЕРЕВІРКУ МІСЦЯ НЕ ПРОЙДЕНО: {problem}" for problem in problems)
    return stored, mode


def _describe_plan(connection: Connection, report: RefreshReport) -> None:
    """Перелік дій dry-run: що буде створено, видалено й змінено."""
    for item in report.estimates:
        report.lines.append(
            f"{item.table}: {item.rows} рядків дельти, stage ≈ {_gb(item.stage_bytes)}, "
            f"рядок ≈ {item.row_bytes} Б, пік фази ≈ {_gb(item.peak_bytes)}, "
            f"найгірший випадок без перевикористання ≈ {_gb(item.worst_bytes)}"
        )
    sizes = []
    for index in _fact_indexes():
        found = connection.execute("SELECT pg_relation_size(to_regclass(%s))", (index.name,)).fetchone()
        sizes.append(f"{index.name} ({_gb(_int(found[0])) if found and found[0] is not None else 'немає'})")
    report.lines.append("Дії: stage UNLOGGED для кожної таблиці по черзі; DROP INDEX " + ", ".join(sizes))
    report.lines.append(
        "Дії: UPDATE пакетами по ключу tender_id (fact_tender, tender_features), VACUUM кожні N пакетів; "
        "UPDATE агрегатів buyer_summary, buyer_activity_monthly, macro_summary; CREATE INDEX; ANALYZE; "
        "оновлення dataset_publication (dataset_id та active_dataset не змінюються)"
    )


def refresh_scores(conninfo: str, directory: Path, options: RefreshOptions) -> RefreshReport:
    """Застосовує нові бали до вже завантаженого набору без нового dataset_id і повного перезавантаження."""
    manifest = verify_refresh_bundle(directory)
    rows = {table.target: manifest.files[table.copy.name].rows for table in REFRESH_TABLES}
    report = RefreshReport(
        manifest.delta_id, manifest.base_dataset_id, "dry_run" if options.dry_run else "applied", rows
    )
    report.acceptance = options.acceptance
    if not options.dry_run and not options.api_stopped:
        raise SchemaError(
            "Підтвердьте, що API зупинено, прапорцем --api-stopped: під час оновлення читачі бачать змішаний стан"
        )
    try:
        with (
            psycopg.connect(conninfo, autocommit=True) as connection,
            duckdb.connect(
                config={"memory_limit": "1024MB", "threads": 1, "preserve_insertion_order": False}
            ) as reader,
        ):
            if options.dry_run:
                with connection.transaction():
                    connection.execute("SET TRANSACTION READ ONLY")
                    _, mode = _inspect(connection, reader, directory, manifest, options, report)
                    if mode != "applied":
                        _describe_plan(connection, report)
                return report
            locked = connection.execute("SELECT pg_try_advisory_lock(hashtext(%s))", (_LOCK_KEY,)).fetchone()
            if locked is None or not locked[0]:
                raise SchemaError("Інший процес публікації або оновлення вже працює з цією базою")
            stored, mode = _inspect(connection, reader, directory, manifest, options, report)
            if mode == "applied":
                report.status = "already_applied"
                report.db_size_after = report.db_size_peak = report.db_size_before
                return report
            if mode == "fresh":
                state: Journal = {
                    "state": _FRESH_STATE,
                    "delta_id": manifest.delta_id,
                    "model_id": manifest.model_id,
                    "model_sha256": manifest.model_sha256,
                    "started_at": datetime.now(UTC).isoformat(),
                    "acceptance": options.acceptance,
                    "after": {},
                    "done": [],
                    "indexes_dropped": [],
                    "previous": {
                        "model_id": stored.get("model_id"),
                        "model_sha256": stored.get("model_sha256"),
                        "scored": stored.get("coverage", {}).get("scored"),
                    },
                }
                journal = _Journal(connection, manifest.base_dataset_id, state)
                with connection.transaction():
                    journal.save()
            else:
                report.resumed = True
                journal = _Journal(connection, manifest.base_dataset_id, dict(stored["score_refresh"]))
            report.db_size_peak = report.db_size_before
            _Refresh(connection, reader, manifest, directory, options, report, journal).run()
            report.db_size_after = _database_size(connection)
            report.db_size_peak = max(report.db_size_peak, report.db_size_after)
            return report
    except (psycopg.Error, duckdb.Error, OSError) as exc:
        raise PipelineError(
            f"Оновлення балів перервано: {type(exc).__name__}: {exc}. Стан збережено в журналі, продовжте з --resume"
        ) from exc

import json
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

import polars as pl
import zstandard
from pydantic import ValidationError

from varta.core import money
from varta.core.exceptions import IngestError, SchemaError
from varta.models.tender import Item, RawAmount, TenderRaw

# Версія схеми обох таблиць; зростає щоразу, коли змінюється набір або тип колонок.
SCHEMA_VERSION: Final = 2

_KYIV_TZ_NAME: Final = "Europe/Kyiv"
_KYIV_TZ: Final = ZoneInfo(_KYIV_TZ_NAME)
_ACTIVE: Final = "active"

# 10 було замало: постачання теплової енергії (CPV 09320000-8, гігакалорії) в живих даних (ярус 2,
# план enrichment) регулярно несе до 12 знаків після коми - точний лічильник, не шум округлення float.
# 15 - запас поверх спостереженого максимуму й приблизна стеля значущої точності float64.
_QUANTITY_SCALE: Final = 15
_QUANTITY_PRECISION: Final = 38

_MAX_REPORTED_IDS: Final = 10

_KNOWN_METHOD_TYPES: Final = frozenset(
    {
        "belowThreshold",
        "aboveThresholdUA",
        "aboveThresholdEU",
        "aboveThresholdUA.defense",
        "reporting",
        "negotiation",
        "negotiation.quick",
        "esco",
        "closeFrameworkAgreementUA",
        "closeFrameworkAgreementSelectionUA",
        "competitiveDialogueEU",
        "competitiveDialogueUA",
        "competitiveDialogueEU.stage2",
        "competitiveDialogueUA.stage2",
        "priceQuotation",
    }
)
_KNOWN_ENTITY_KINDS: Final = frozenset({"general", "authority", "special", "defense"})
_KNOWN_TENDER_STATUSES: Final = frozenset({"active", "complete", "cancelled", "unsuccessful"})
_KNOWN_LOT_STATUSES: Final = frozenset({"active", "complete", "cancelled", "unsuccessful"})
_KNOWN_CONTRACT_STATUSES: Final = frozenset({"active", "cancelled"})
_KNOWN_AWARD_STATUSES: Final = frozenset({"active", "cancelled", "unsuccessful"})
_KNOWN_SUPPLIER_SCALES: Final = frozenset({"micro", "sme", "mid", "large", "not specified"})

_STRING: Final = pl.String
_INT: Final = pl.Int64
_BOOL: Final = pl.Boolean
_STRINGS: Final = pl.List(pl.String)
_INTS: Final = pl.List(pl.Int64)
_TIMESTAMP: Final = pl.Datetime(time_unit="us", time_zone=_KYIV_TZ_NAME)
_QUANTITY: Final = pl.Decimal(precision=_QUANTITY_PRECISION, scale=_QUANTITY_SCALE)

TENDER_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "schema_version": _INT,
    "id": _STRING,
    "ocid": _STRING,
    "tender_id": _STRING,
    "status": _STRING,
    "procurement_method": _STRING,
    "procurement_method_type": _STRING,
    "main_procurement_category": _STRING,
    "date": _TIMESTAMP,
    "date_created": _TIMESTAMP,
    "date_modified": _TIMESTAMP,
    "value_amount_kop": _INT,
    "value_currency": _STRING,
    "value_vat_included": _BOOL,
    "value_source": _STRING,
    "n_lots": _INT,
    "lot_ids": _STRINGS,
    "lot_statuses": _STRINGS,
    "lot_amounts_kop": _INTS,
    "procuring_entity_id": _STRING,
    "procuring_entity_scheme": _STRING,
    "procuring_entity_region": _STRING,
    "procuring_entity_kind": _STRING,
    "procuring_entity_name": _STRING,
    "n_items": _INT,
    "n_bids": _INT,
    "n_tenderers": _INT,
    "n_awards": _INT,
    "award_statuses": _STRINGS,
    "award_amount_kop": _INT,
    "supplier_ids": _STRINGS,
    "supplier_schemes": _STRINGS,
    "supplier_scales": _STRINGS,
    "supplier_regions": _STRINGS,
    "supplier_names": _STRINGS,
    "n_contracts": _INT,
    "contract_statuses": _STRINGS,
    "n_active_contracts": _INT,
    "contract_amount_kop": _INT,
    "contract_amount_net_kop": _INT,
    "n_contracts_with_amount_net": _INT,
    "contract_date_signed": _TIMESTAMP,
    "cause_code": _STRING,
    "cause_scheme": _STRING,
    "cause_title": _STRING,
}

ITEM_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "schema_version": _INT,
    "id": _STRING,
    "item_id": _STRING,
    "item_index": _INT,
    "description": _STRING,
    "classification_id": _STRING,
    "quantity": _QUANTITY,
    "unit_code": _STRING,
    "unit_name": _STRING,
    "unit_value_amount_kop": _INT,
    "related_lot": _STRING,
}


@dataclass(slots=True, frozen=True)
class TenderRow:
    """Рядок api_tenders: поля процедури та агрегати її рішень і договорів."""

    schema_version: int
    id: str
    ocid: str | None = None
    tender_id: str | None = None
    status: str | None = None
    procurement_method: str | None = None
    procurement_method_type: str | None = None
    main_procurement_category: str | None = None
    date: datetime | None = None
    date_created: datetime | None = None
    date_modified: datetime | None = None
    value_amount_kop: int | None = None
    value_currency: str | None = None
    value_vat_included: bool | None = None
    value_source: str = "tender"
    n_lots: int = 0
    lot_ids: tuple[str | None, ...] = ()
    lot_statuses: tuple[str | None, ...] = ()
    lot_amounts_kop: tuple[int | None, ...] = ()
    procuring_entity_id: str | None = None
    procuring_entity_scheme: str | None = None
    procuring_entity_region: str | None = None
    procuring_entity_kind: str | None = None
    procuring_entity_name: str | None = None
    n_items: int = 0
    n_bids: int = 0
    n_tenderers: int = 0
    n_bids_without_identifier: int = 0
    n_awards: int = 0
    award_statuses: tuple[str | None, ...] = ()
    award_amount_kop: int | None = None
    supplier_ids: tuple[str | None, ...] = ()
    supplier_schemes: tuple[str | None, ...] = ()
    supplier_scales: tuple[str | None, ...] = ()
    supplier_regions: tuple[str | None, ...] = ()
    supplier_names: tuple[str | None, ...] = ()
    all_award_scales: tuple[str | None, ...] = ()
    n_contracts: int = 0
    contract_statuses: tuple[str | None, ...] = ()
    n_active_contracts: int = 0
    contract_amount_kop: int | None = None
    contract_amount_net_kop: int | None = None
    n_contracts_with_amount_net: int = 0
    contract_date_signed: datetime | None = None
    cause_code: str | None = None
    cause_scheme: str | None = None
    cause_title: str | None = None


@dataclass(slots=True, frozen=True)
class ItemRow:
    """Рядок api_items. item_id ідентифікує позицію, item_index зберігає її порядок у відповіді API."""

    schema_version: int
    id: str
    item_id: str | None = None
    item_index: int = 0
    description: str | None = None
    classification_id: str | None = None
    quantity: Decimal | None = None
    unit_code: str | None = None
    unit_name: str | None = None
    unit_value_amount_kop: int | None = None
    related_lot: str | None = None


@dataclass(slots=True, frozen=True)
class ParseReport:
    """Підсумок кроку parse: обсяги даних, розподіли значень і невідомі енуми."""

    files: int = 0
    tenders: int = 0
    items: int = 0
    duration_s: float = 0.0
    tenders_bytes: int = 0
    items_bytes: int = 0
    method_types: dict[str, int] = field(default_factory=dict)
    tender_statuses: dict[str, int] = field(default_factory=dict)
    entity_kinds: dict[str, int] = field(default_factory=dict)
    award_statuses: dict[str, int] = field(default_factory=dict)
    contract_statuses: dict[str, int] = field(default_factory=dict)
    lot_statuses: dict[str, int] = field(default_factory=dict)
    supplier_scales: dict[str, int] = field(default_factory=dict)
    currencies: dict[str, int] = field(default_factory=dict)
    tenders_with_items: int = 0
    tenders_with_bids: int = 0
    bids_total: int = 0
    bids_without_identifier: int = 0
    tenders_with_cause: int = 0
    tenders_with_lots: int = 0
    items_with_quantity: int = 0
    items_with_unit_value: int = 0
    supplier_records: int = 0
    contracts_total: int = 0
    contracts_active: int = 0
    contracts_with_amount_net: int = 0
    unknown_enums: dict[str, dict[str, int]] = field(default_factory=dict)

    def as_metrics(self) -> dict[str, Any]:
        """Формує метрики для reports/metrics/parse.json: лічильники та відповідні частки."""
        return {
            "schema_version": SCHEMA_VERSION,
            "files": self.files,
            "tenders": self.tenders,
            "items": self.items,
            "duration_s": self.duration_s,
            "tenders_bytes": self.tenders_bytes,
            "items_bytes": self.items_bytes,
            "method_types": self.method_types,
            "tender_statuses": self.tender_statuses,
            "entity_kinds": self.entity_kinds,
            "award_statuses": self.award_statuses,
            "contract_statuses": self.contract_statuses,
            "lot_statuses": self.lot_statuses,
            "supplier_scales": self.supplier_scales,
            "currencies": self.currencies,
            "tenders_with_items": self.tenders_with_items,
            "share_tenders_with_items": _share(self.tenders_with_items, self.tenders),
            "tenders_with_bids": self.tenders_with_bids,
            "share_tenders_with_bids": _share(self.tenders_with_bids, self.tenders),
            "bids_total": self.bids_total,
            "bids_without_identifier": self.bids_without_identifier,
            "tenders_with_cause": self.tenders_with_cause,
            "share_tenders_with_cause": _share(self.tenders_with_cause, self.tenders),
            "tenders_with_lots": self.tenders_with_lots,
            "share_tenders_with_lots": _share(self.tenders_with_lots, self.tenders),
            "items_with_quantity": self.items_with_quantity,
            "share_items_with_quantity": _share(self.items_with_quantity, self.items),
            "items_with_unit_value": self.items_with_unit_value,
            "share_items_with_unit_value": _share(self.items_with_unit_value, self.items),
            "supplier_records": self.supplier_records,
            "contracts_total": self.contracts_total,
            "contracts_active": self.contracts_active,
            "contracts_with_amount_net": self.contracts_with_amount_net,
            "share_contracts_with_amount_net": _share(self.contracts_with_amount_net, self.contracts_total),
            "unknown_enums": self.unknown_enums,
        }


def iter_raw_bodies(root: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Повертає пари (id процедури, тіло JSON) з плоского або шардованого каталогу сирих відповідей."""
    if not root.is_dir():
        raise IngestError(f"Parser: каталог сирих відповідей не знайдено: {root}")

    decompressor = zstandard.ZstdDecompressor()
    for path in _raw_paths(root):
        yield _file_stem(path), _read_body(path, decompressor)


def parse_tender(body: dict[str, Any]) -> tuple[TenderRow, list[ItemRow]]:
    """Валідує тіло API та будує рядок процедури й рядки її позицій; суми переводить у копійки."""
    if not isinstance(body, dict):
        raise SchemaError(f"Parser: тіло відповіді не є об'єктом процедури: {type(body).__name__}")

    try:
        raw = TenderRaw.model_validate(body)
    except ValidationError as exc:
        raise SchemaError(f"Parser: {_validation_brief(body, exc)}") from exc

    active_contracts = [contract for contract in raw.contracts if contract.status == _ACTIVE]
    # До постачальників процедури входять лише контрагенти з чинних рішень; скасовані та невдалі award не враховуються.
    active_awards = [award for award in raw.awards if award.status == _ACTIVE]
    suppliers = [supplier for award in active_awards for supplier in award.suppliers]
    signed = [contract.date_signed for contract in active_contracts if contract.date_signed is not None]
    entity = raw.procuring_entity

    # number_of_tenderers каркаса - кількість організацій із поданою пропозицією: унікальні непорожні identifier.id.
    tenderer_ids = {
        code for bid in raw.bids for tenderer in bid.tenderers if (code := _clean_code(tenderer.id)) is not None
    }
    # Замаскована пропозиція (без розпізнаваного identifier.id) не додає учасника, але лишається в number_of_bids.
    bids_without_identifier = sum(
        1 for bid in raw.bids if not any(_clean_code(tenderer.id) for tenderer in bid.tenderers)
    )

    row = TenderRow(
        schema_version=SCHEMA_VERSION,
        id=raw.id,
        ocid=raw.ocid,
        tender_id=raw.tender_id,
        status=raw.status,
        procurement_method=raw.procurement_method,
        procurement_method_type=raw.procurement_method_type,
        main_procurement_category=raw.main_procurement_category,
        date=_to_kyiv(raw.date),
        date_created=_to_kyiv(raw.date_created),
        date_modified=_to_kyiv(raw.date_modified),
        value_amount_kop=_kopiyky(raw.value.amount) if raw.value is not None else None,
        value_currency=raw.value.currency if raw.value is not None else None,
        value_vat_included=raw.value.vat_included if raw.value is not None else None,
        value_source="lot" if raw.lots else "tender",
        n_lots=len(raw.lots),
        lot_ids=tuple(lot.id for lot in raw.lots),
        lot_statuses=tuple(lot.status for lot in raw.lots),
        lot_amounts_kop=tuple(_kopiyky(lot.value_amount) for lot in raw.lots),
        procuring_entity_id=_clean_code(entity.identifier_id) if entity is not None else None,
        procuring_entity_scheme=entity.scheme if entity is not None else None,
        procuring_entity_region=entity.region if entity is not None else None,
        procuring_entity_kind=entity.kind if entity is not None else None,
        procuring_entity_name=entity.name if entity is not None else None,
        n_items=len(raw.items),
        n_bids=len(raw.bids),
        n_tenderers=len(tenderer_ids),
        n_bids_without_identifier=bids_without_identifier,
        n_awards=len(raw.awards),
        award_statuses=tuple(award.status for award in raw.awards),
        award_amount_kop=_sum_kopiyky(award.value_amount for award in active_awards),
        supplier_ids=tuple(_clean_code(supplier.id) for supplier in suppliers),
        supplier_schemes=tuple(supplier.scheme for supplier in suppliers),
        supplier_scales=tuple(supplier.scale for supplier in suppliers),
        supplier_regions=tuple(supplier.region for supplier in suppliers),
        supplier_names=tuple(supplier.name for supplier in suppliers),
        all_award_scales=tuple(s.scale for award in raw.awards for s in award.suppliers),
        n_contracts=len(raw.contracts),
        contract_statuses=tuple(contract.status for contract in raw.contracts),
        n_active_contracts=len(active_contracts),
        contract_amount_kop=_sum_kopiyky(contract.value_amount for contract in active_contracts),
        contract_amount_net_kop=_sum_kopiyky(contract.amount_net for contract in active_contracts),
        n_contracts_with_amount_net=sum(1 for contract in raw.contracts if contract.amount_net is not None),
        contract_date_signed=_to_kyiv(min(signed)) if signed else None,
        cause_code=raw.cause_details.code if raw.cause_details is not None else None,
        cause_scheme=raw.cause_details.scheme if raw.cause_details is not None else None,
        cause_title=raw.cause_details.title if raw.cause_details is not None else None,
    )

    items = [_item_row(raw.id, index, item) for index, item in enumerate(raw.items)]
    return row, items


def write_cause_details(rows: Sequence[TenderRow], path: Path) -> None:
    """Записує емпіричний розподіл кодів і схем causeDetails у JSON-звіт."""
    codes = Counter(row.cause_code for row in rows if row.cause_code is not None)
    schemes = Counter(row.cause_scheme for row in rows if row.cause_scheme is not None)
    with_cause = sum(1 for row in rows if row.cause_code is not None)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "tenders_total": len(rows),
        "tenders_with_cause": with_cause,
        "share_with_cause": _share(with_cause, len(rows)),
        "codes": dict(codes.most_common()),
        "schemes": dict(schemes.most_common()),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


class TenderParser:
    """Крок parse: перетворює сирі відповіді API на api_tenders.parquet і api_items.parquet."""

    def __init__(self, raw_root: Path) -> None:
        self._raw_root = raw_root
        self._tender_rows: list[TenderRow] = []

    @property
    def tender_rows(self) -> Sequence[TenderRow]:
        """Рядки процедур останнього прогону; звіти будуються з них без повторного читання Parquet."""
        return self._tender_rows

    def run(self, out_tenders: Path, out_items: Path) -> ParseReport:
        """Парсить усі файли, перевіряє повноту обробки та записує обидві таблиці."""
        if not self._raw_root.is_dir():
            raise IngestError(f"Parser: каталог сирих відповідей не знайдено: {self._raw_root}")

        paths = _raw_paths(self._raw_root)
        if not paths:
            raise IngestError(f"Parser: у каталозі немає сирих відповідей: {self._raw_root}")

        started = time.perf_counter()
        tender_rows, item_rows, failures = self._collect(paths)
        if failures or len(tender_rows) != len(paths):
            raise SchemaError(_failure_message(len(paths), len(tender_rows), failures))
        _reject_duplicate_ids(tender_rows)
        self._tender_rows = tender_rows

        _write(out_tenders, tender_rows, TENDER_SCHEMA)
        _write(out_items, item_rows, ITEM_SCHEMA)

        return _build_report(
            files=len(paths),
            tender_rows=tender_rows,
            item_rows=item_rows,
            duration_s=time.perf_counter() - started,
            tenders_bytes=out_tenders.stat().st_size,
            items_bytes=out_items.stat().st_size,
        )

    def _collect(self, paths: Sequence[Path]) -> tuple[list[TenderRow], list[ItemRow], list[tuple[str, str]]]:
        """Обробляє файли по черзі та накопичує помилки, щоб повідомити всі проблемні id за один запуск."""
        decompressor = zstandard.ZstdDecompressor()
        tender_rows: list[TenderRow] = []
        item_rows: list[ItemRow] = []
        failures: list[tuple[str, str]] = []

        for path in paths:
            try:
                row, items = parse_tender(_read_body(path, decompressor))
            except SchemaError as exc:
                failures.append((_file_stem(path), str(exc)))
                continue
            tender_rows.append(row)
            item_rows.extend(items)

        return tender_rows, item_rows, failures


def _item_row(tender_id: str, index: int, item: Item) -> ItemRow:
    """Будує рядок позиції; основне позначення одиниці виміру - unit.code, unit.name лишається довідковим."""
    return ItemRow(
        schema_version=SCHEMA_VERSION,
        id=tender_id,
        item_id=item.item_id,
        item_index=index,
        description=item.description,
        classification_id=item.classification_id,
        quantity=_quantity(item.quantity),
        unit_code=item.unit.code if item.unit is not None else None,
        unit_name=item.unit.name if item.unit is not None else None,
        unit_value_amount_kop=_kopiyky(item.unit_value_amount),
        related_lot=item.related_lot,
    )


def _reject_duplicate_ids(rows: Sequence[TenderRow]) -> None:
    """Відхиляє повтори id: .json і .json.zst однієї процедури дали б дубльовані рядки у bronze."""
    duplicates = [tender_id for tender_id, count in Counter(row.id for row in rows).items() if count > 1]
    if duplicates:
        shown = ", ".join(duplicates[:_MAX_REPORTED_IDS])
        tail = f" та ще {len(duplicates) - _MAX_REPORTED_IDS}" if len(duplicates) > _MAX_REPORTED_IDS else ""
        raise SchemaError(f"Parser: дубльовані id процедур ({len(duplicates)}): {shown}{tail}")


def _clean_code(code: str | None) -> str | None:
    """Прибирає лише крайні пробіли з коду організації, не змінюючи його значення та провідні нулі."""
    if not code:
        return None
    code = code.strip()
    return code or None


def _kopiyky(amount: RawAmount | None) -> int | None:
    """Переводить суму RawAmount у цілі копійки; None лишається None."""
    return None if amount is None else money.parse_amount(amount)


def _sum_kopiyky(amounts: Iterable[RawAmount | None]) -> int | None:
    """Підсумовує наявні суми в копійках; повертає None, якщо жодної суми немає."""
    present = [value for value in (_kopiyky(amount) for amount in amounts) if value is not None]
    return sum(present) if present else None


def _quantity(value: Decimal | None) -> Decimal | None:
    """Перевіряє сумісність кількості з Decimal(38,15), не допускаючи мовчазного обрізання розрядності Polars."""
    if value is None:
        return None
    exponent = value.as_tuple().exponent
    if not isinstance(exponent, int) or -exponent > _QUANTITY_SCALE:
        raise SchemaError(f"Parser: кількість {value} не подається з {_QUANTITY_SCALE} знаками після коми")
    return value


def _to_kyiv(value: datetime | None) -> datetime | None:
    """Конвертує часову позначку в київський час для коректного визначення локального місяця й кварталу."""
    return None if value is None else value.astimezone(_KYIV_TZ)


def _raw_paths(root: Path) -> list[Path]:
    """Повертає всі .json.zst і .json файли в детермінованому порядку."""
    return sorted([*root.rglob("*.json.zst"), *root.rglob("*.json")])


def _file_stem(path: Path) -> str:
    """Витягує id процедури з імені файлу .json або .json.zst."""
    return path.stem.removesuffix(".json")


def _read_body(path: Path, decompressor: zstandard.ZstdDecompressor) -> dict[str, Any]:
    """Читає одну відповідь; .json.zst розпаковується, а .json читається без змін."""
    try:
        raw = path.read_bytes()
        payload = decompressor.decompress(raw) if path.suffix == ".zst" else raw
    except (OSError, zstandard.ZstdError) as exc:
        raise SchemaError(f"Parser: не вдалося прочитати {path.name}: {exc}") from exc

    try:
        body: object = json.loads(payload)
    except ValueError as exc:
        raise SchemaError(f"Parser: {path.name} не є коректним JSON") from exc

    if not isinstance(body, dict):
        raise SchemaError(f"Parser: {path.name} не містить об'єкта процедури")
    return body


def _write(path: Path, rows: Sequence[TenderRow] | Sequence[ItemRow], schema: dict[str, Any]) -> None:
    """Записує рядки у Parquet за явною схемою, не виводячи типи колонок із даних."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [[getattr(row, column) for column in schema] for row in rows]
    pl.DataFrame(data, schema=schema, orient="row").write_parquet(path, compression="zstd")


def _build_report(
    files: int,
    tender_rows: Sequence[TenderRow],
    item_rows: Sequence[ItemRow],
    duration_s: float,
    tenders_bytes: int,
    items_bytes: int,
) -> ParseReport:
    """Збирає метрики прогону й окремо фіксує значення енумів поза відомими переліками."""
    method_types = _counts(row.procurement_method_type for row in tender_rows)
    tender_statuses = _counts(row.status for row in tender_rows)
    entity_kinds = _counts(row.procuring_entity_kind for row in tender_rows)
    award_statuses = _counts(status for row in tender_rows for status in row.award_statuses)
    contract_statuses = _counts(status for row in tender_rows for status in row.contract_statuses)
    lot_statuses = _counts(status for row in tender_rows for status in row.lot_statuses)
    supplier_scales = _counts(scale for row in tender_rows for scale in row.supplier_scales)
    all_award_scales = _counts(scale for row in tender_rows for scale in row.all_award_scales)

    return ParseReport(
        files=files,
        tenders=len(tender_rows),
        items=len(item_rows),
        duration_s=duration_s,
        tenders_bytes=tenders_bytes,
        items_bytes=items_bytes,
        method_types=method_types,
        tender_statuses=tender_statuses,
        entity_kinds=entity_kinds,
        award_statuses=award_statuses,
        contract_statuses=contract_statuses,
        lot_statuses=lot_statuses,
        supplier_scales=supplier_scales,
        currencies=_counts(row.value_currency for row in tender_rows),
        tenders_with_items=sum(1 for row in tender_rows if row.n_items),
        tenders_with_bids=sum(1 for row in tender_rows if row.n_bids),
        bids_total=sum(row.n_bids for row in tender_rows),
        bids_without_identifier=sum(row.n_bids_without_identifier for row in tender_rows),
        tenders_with_cause=sum(1 for row in tender_rows if row.cause_code is not None),
        tenders_with_lots=sum(1 for row in tender_rows if row.n_lots),
        items_with_quantity=sum(1 for item in item_rows if item.quantity is not None),
        items_with_unit_value=sum(1 for item in item_rows if item.unit_value_amount_kop is not None),
        supplier_records=sum(len(row.supplier_ids) for row in tender_rows),
        contracts_total=sum(row.n_contracts for row in tender_rows),
        contracts_active=sum(row.n_active_contracts for row in tender_rows),
        contracts_with_amount_net=sum(row.n_contracts_with_amount_net for row in tender_rows),
        unknown_enums={
            "procurementMethodType": _unknown(method_types, _KNOWN_METHOD_TYPES),
            "status": _unknown(tender_statuses, _KNOWN_TENDER_STATUSES),
            "procuringEntity.kind": _unknown(entity_kinds, _KNOWN_ENTITY_KINDS),
            "awards[].status": _unknown(award_statuses, _KNOWN_AWARD_STATUSES),
            "contracts[].status": _unknown(contract_statuses, _KNOWN_CONTRACT_STATUSES),
            "lots[].status": _unknown(lot_statuses, _KNOWN_LOT_STATUSES),
            "awards[].suppliers[].scale": _unknown(all_award_scales, _KNOWN_SUPPLIER_SCALES),
        },
    )


def _counts(values: Iterable[str | None]) -> dict[str, int]:
    """Рахує частоти непорожніх значень у порядку спадання; None не є значенням енуму."""
    counter = Counter(value for value in values if value is not None)
    return dict(counter.most_common())


def _unknown(counts: dict[str, int], known: frozenset[str]) -> dict[str, int]:
    """Повертає значення поза відомим переліком: вони не зупиняють парсинг, а потрапляють у звіт."""
    return {value: count for value, count in counts.items() if value not in known}


def _share(part: int, total: int) -> float:
    """Обчислює частку; за нульового знаменника повертає 0.0."""
    return part / total if total else 0.0


def _failure_message(files: int, parsed: int, failures: Sequence[tuple[str, str]]) -> str:
    """Формує повідомлення про неповний парсинг зі скороченим переліком проблемних id."""
    shown = ", ".join(tender_id for tender_id, _ in failures[:_MAX_REPORTED_IDS])
    tail = f" та ще {len(failures) - _MAX_REPORTED_IDS}" if len(failures) > _MAX_REPORTED_IDS else ""
    reason = f"; перша причина: {failures[0][1]}" if failures else ""
    return f"Parser: розпарсано {parsed} процедур із {files} файлів; проблемні: {shown}{tail}{reason}"


def _validation_brief(body: dict[str, Any], exc: ValidationError) -> str:
    """Стисло описує помилку Pydantic: id процедури, перше поле та текст помилки без значень полів."""
    tender_id = body.get("id", "<без id>")
    first = exc.errors()[0]
    location = ".".join(str(part) for part in first["loc"]) or "<корінь>"
    return f"процедура {tender_id}: поле {location} - {first['msg']}"

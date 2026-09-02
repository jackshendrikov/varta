"""Контракт парсера на 84 збережених відповідях API: числа звірені з docs/API_CONTRACT.md §4."""

import collections
import json
from pathlib import Path

import polars as pl
import pytest

from varta.services.prozorro.parser import (
    ItemRow,
    ParseReport,
    TenderParser,
    TenderRow,
    iter_raw_bodies,
    parse_tender,
    write_cause_details,
)

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "tenders"

# Процедура з лотами: один лот, 28 позицій, кожна з посиланням на лот (максимум лотів по всіх 84 фікстурах - 1)
_LOTTED_ID = "9474e9fb25dc4593950c2fd4d8115a0a"


@pytest.fixture(scope="module")
def parsed() -> tuple[list[TenderRow], list[ItemRow]]:
    """Парсить усі фікстури один раз на модуль: 84 файли, жодного 404."""
    tenders: list[TenderRow] = []
    items: list[ItemRow] = []
    for _stem, body in iter_raw_bodies(_FIXTURES):
        tender_row, item_rows = parse_tender(body)
        tenders.append(tender_row)
        items.extend(item_rows)
    return tenders, items


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> ParseReport:
    """Проганяє повний крок парсера на фікстурах у тимчасовий каталог."""
    out = tmp_path_factory.mktemp("parser-contract")
    return TenderParser(_FIXTURES).run(out / "api_tenders.parquet", out / "api_items.parquet")


@pytest.fixture(scope="module")
def frames(tmp_path_factory: pytest.TempPathFactory) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Читає записані Parquet, щоб перевірити фактичні типи колонок."""
    out = tmp_path_factory.mktemp("parser-parquet")
    tenders_path = out / "api_tenders.parquet"
    items_path = out / "api_items.parquet"
    TenderParser(_FIXTURES).run(tenders_path, items_path)
    return pl.read_parquet(tenders_path), pl.read_parquet(items_path)


# ── Повнота ─────────────────────────────────────────────────────────────────


def test_parse_when_all_fixtures_read_then_no_procedure_lost(parsed):
    tenders, _ = parsed

    assert len(tenders) == 84
    assert len({row.id for row in tenders}) == 84


def test_run_when_fixtures_parsed_then_report_counts_match_input(report):
    assert report.files == 84
    assert report.tenders == 84
    assert report.items == 230


# ── Розподіли ───────────────────────────────────────────────────────────────


def test_parse_when_fixtures_parsed_then_method_type_distribution_matches_contract(parsed):
    tenders, _ = parsed

    distribution = collections.Counter(row.procurement_method_type for row in tenders)

    assert distribution == {
        "reporting": 43,
        "belowThreshold": 22,
        "aboveThreshold": 10,
        "aboveThresholdUA": 5,
        "negotiation.quick": 2,
        "priceQuotation": 1,
        "negotiation": 1,
    }


def test_parse_when_fixtures_parsed_then_entity_kind_distribution_matches_contract(parsed):
    tenders, _ = parsed

    distribution = collections.Counter(row.procuring_entity_kind for row in tenders)

    assert distribution == {"general": 65, "authority": 9, "special": 8, "defense": 2}


def test_parse_when_method_type_undocumented_then_kept_verbatim_and_reported(parsed, report):
    tenders, _ = parsed

    above = [row for row in tenders if row.procurement_method_type == "aboveThreshold"]

    assert len(above) == 10
    assert report.unknown_enums["procurementMethodType"] == {"aboveThreshold": 10}


def test_parse_when_entity_kinds_are_documented_then_no_unknown_kind_reported(report):
    unknown = report.unknown_enums.get("procuringEntity.kind", {})

    assert unknown == {}


# ── Дати, статус, ocid ─────────────────────────────────────────────────────


def test_parse_when_fixtures_parsed_then_date_equals_date_modified_not_creation(parsed):
    tenders, _ = parsed

    assert all(row.date == row.date_modified for row in tenders)
    assert all(row.date_created is not None for row in tenders)
    assert any(row.date_created < row.date_modified for row in tenders)


def test_parse_when_fixtures_parsed_then_status_is_captured(parsed):
    tenders, _ = parsed

    assert {row.status for row in tenders} == {"complete"}


def test_parse_when_fixtures_lack_ocid_then_column_is_null(parsed):
    tenders, _ = parsed

    assert all(row.ocid is None for row in tenders)


# ── Гроші: конверсія гривень у копійки на реальних сумах ────────────────────


def test_parse_when_amounts_converted_then_exact_kopiyky_on_real_fixtures(parsed):
    tenders, _ = parsed
    by_id = {row.id: row for row in tenders}

    # value.amount 83325.78 грн -> 8 332 578 коп; активний amountNet 69438.15 -> 6 943 815
    assert by_id["049f865d378a4424a01cfb30b56906bb"].value_amount_kop == 8_332_578
    assert by_id["049f865d378a4424a01cfb30b56906bb"].contract_amount_net_kop == 6_943_815
    # value.amount 123136.56 -> 12 313 656; amountNet 102613.8 -> 10 261 380
    assert by_id["12493857aa0940839036288d0a82bed8"].value_amount_kop == 12_313_656
    assert by_id["12493857aa0940839036288d0a82bed8"].contract_amount_net_kop == 10_261_380


def test_parse_when_unit_value_present_then_converted_to_kopiyky(parsed):
    _, items = parsed

    item = next(row for row in items if row.id == "172d58d3238847c8815985090f9cae67" and row.item_index == 0)

    # unit.value.amount 53.9 грн -> 5390 коп
    assert item.unit_value_amount_kop == 5390


# ── Позиції ─────────────────────────────────────────────────────────────────


def test_parse_when_fixtures_parsed_then_item_count_matches_contract(parsed):
    _, items = parsed

    assert len(items) == 230


def test_parse_when_fixtures_parsed_then_item_id_present_in_every_item(parsed):
    _, items = parsed

    assert sum(1 for item in items if item.item_id) == 230


def test_parse_when_fixtures_parsed_then_item_id_is_unique_within_procedure(parsed):
    _, items = parsed

    per_tender = collections.Counter(item.id for item in items)
    distinct = collections.defaultdict(set)
    for item in items:
        distinct[item.id].add(item.item_id)

    assert all(len(distinct[tender_id]) == count for tender_id, count in per_tender.items())


def test_parse_when_fixtures_parsed_then_quantity_present_in_every_item(parsed):
    _, items = parsed

    assert sum(1 for item in items if item.quantity is not None) == 230


def test_parse_when_fixtures_parsed_then_unit_value_present_in_sixteen_items(parsed):
    _, items = parsed

    assert sum(1 for item in items if item.unit_value_amount_kop is not None) == 16


def test_parse_when_unit_name_is_dirty_then_grouping_by_unit_code_still_works(parsed):
    _, items = parsed

    by_code = collections.Counter(item.unit_code for item in items)
    names_for_pieces = {item.unit_name for item in items if item.unit_code == "H87"}

    assert by_code["H87"] == 100
    assert names_for_pieces == {"штуки", "штука"}


# ── Договори ────────────────────────────────────────────────────────────────


def test_parse_when_fixtures_parsed_then_contract_status_distribution_matches_contract(parsed):
    tenders, _ = parsed

    statuses = collections.Counter(status for row in tenders for status in row.contract_statuses)

    assert statuses == {"active": 84, "cancelled": 3}
    assert sum(row.n_contracts for row in tenders) == 87


def test_parse_when_contract_cancelled_then_excluded_from_active_aggregates(parsed):
    tenders, _ = parsed

    with_cancelled = [row for row in tenders if "cancelled" in row.contract_statuses]

    assert len(with_cancelled) == 3
    assert sum(row.n_active_contracts for row in tenders) == 84
    assert all(row.n_active_contracts < row.n_contracts for row in with_cancelled)


def test_run_when_fixtures_parsed_then_amount_net_counted_over_all_contracts(report):
    assert report.contracts_total == 87
    assert report.contracts_active == 84
    assert report.contracts_with_amount_net == 87


# ── Лоти ────────────────────────────────────────────────────────────────────


def test_parse_when_fixtures_parsed_then_eleven_procedures_carry_lots(parsed):
    tenders, _ = parsed

    with_lots = [row for row in tenders if row.n_lots > 0]

    assert len(with_lots) == 11
    assert all(row.value_source == "lot" for row in with_lots)
    assert all(row.value_source == "tender" for row in tenders if row.n_lots == 0)


def test_parse_when_procedure_has_lots_then_items_reference_the_lot(parsed):
    tenders, items = parsed

    row = next(tender for tender in tenders if tender.id == _LOTTED_ID)
    lot_items = [item for item in items if item.id == _LOTTED_ID]

    assert row.n_lots == 1
    assert row.value_source == "lot"
    assert row.value_amount_kop is not None
    assert len(row.lot_amounts_kop) == 1
    assert len(lot_items) == 28
    assert all(item.related_lot is not None for item in lot_items)


# ── Замовник і постачальники ────────────────────────────────────────────────


def test_parse_when_identifier_starts_with_zero_then_leading_zero_survives(parsed):
    tenders, _ = parsed

    with_zero = [row for row in tenders if (row.procuring_entity_id or "").startswith("0")]

    assert len(with_zero) == 33
    assert all(len(row.procuring_entity_id or "") == 8 for row in with_zero)


def test_parse_when_supplier_code_has_whitespace_then_only_trimmed_not_padded(parsed):
    tenders, _ = parsed

    supplier_ids = [code for row in tenders for code in row.supplier_ids if code is not None]

    assert supplier_ids
    assert all(code == code.strip() for code in supplier_ids)
    assert sorted({len(code) for code in supplier_ids}) == [8, 9, 10]


def test_parse_when_all_suppliers_are_residents_then_scheme_is_ua_edr(parsed):
    tenders, _ = parsed

    schemes = {scheme for row in tenders for scheme in row.supplier_schemes}

    assert schemes == {"UA-EDR"}


def test_parse_when_awards_not_active_then_their_suppliers_excluded(parsed):
    tenders, _ = parsed

    # 97 записів постачальників на 84 фікстурах, з них 13 у неактивних award; процедура - контрагент за чинним рішенням
    assert sum(len(row.supplier_ids) for row in tenders) == 84
    assert sum(len(row.supplier_scales) for row in tenders) == 84
    assert sum(len(row.supplier_schemes) for row in tenders) == 84


def test_parse_when_raw_awards_scanned_then_full_supplier_record_count_is_ninety_seven(parsed):
    total = 0
    for _stem, body in iter_raw_bodies(_FIXTURES):
        for award in body.get("awards", []):
            total += len(award.get("suppliers", []))

    assert total == 97


# ── Пропозиції та учасники ──────────────────────────────────────────────────


def test_parse_when_fixtures_parsed_then_thirty_eight_procedures_carry_bids(parsed):
    tenders, _ = parsed

    with_bids = [row for row in tenders if row.n_bids > 0]

    assert len(with_bids) == 38
    assert sum(1 for row in tenders if row.n_bids == 0) == 46


def test_parse_when_bids_present_then_counts_match_primary_source(parsed):
    tenders, _ = parsed
    by_id = {row.id: row for row in tenders}

    def counts(tender_id: str) -> tuple[int, int]:
        return by_id[tender_id].n_bids, by_id[tender_id].n_tenderers

    # Три процедури з відомим числом пропозицій; у фікстурах кожна пропозиція - від окремого учасника
    assert counts("314b2c3b0f94408aa11b7d8834a46300") == (11, 11)
    assert counts("1686362bf3f34635ac138858aa663d0f") == (7, 7)
    assert counts(_LOTTED_ID) == (3, 3)


def test_parse_when_bids_counted_then_tenderers_do_not_exceed_bids_on_this_set(parsed):
    tenders, _ = parsed

    # Емпірично для набору фікстур: жодна пропозиція не консорціумна, тож n_tenderers <= n_bids.
    # Для консорціумної пропозиції (кілька identifier.id в одному bid) інваріант не гарантований.
    assert all(row.n_tenderers <= row.n_bids for row in tenders)


def test_run_when_fixtures_parsed_then_bid_report_totals_match(report):
    assert report.bids_total == 76
    assert report.tenders_with_bids == 38
    assert report.bids_without_identifier == 0


def test_run_when_parquet_written_then_bid_columns_are_int64(frames):
    tenders, _ = frames

    assert tenders.schema["n_bids"] == pl.Int64
    assert tenders.schema["n_tenderers"] == pl.Int64


def test_run_when_parquet_written_then_schema_version_is_two(frames):
    tenders, items = frames

    assert tenders["schema_version"].unique().to_list() == [2]
    assert items["schema_version"].unique().to_list() == [2]


# ── Підстава ────────────────────────────────────────────────────────────────


def test_parse_when_fixtures_parsed_then_cause_codes_match_contract(parsed):
    tenders, _ = parsed

    codes = collections.Counter(row.cause_code for row in tenders if row.cause_code is not None)

    assert sum(codes.values()) == 7
    assert codes == {"technicalReasons": 3, "combatArea": 1, "openUnsuccessful": 1, "quick": 1, "twiceUnsuccessful": 1}


def test_parse_when_fixtures_parsed_then_cause_schemes_match_contract(parsed):
    tenders, _ = parsed

    schemes = collections.Counter(row.cause_scheme for row in tenders if row.cause_scheme is not None)

    assert schemes == {"DECREE1178": 4, "LAW922": 3}


def test_parse_when_cause_details_lacks_description_en_then_still_parsed(parsed):
    tenders, _ = parsed

    with_cause = [row for row in tenders if row.cause_code is not None]

    assert len(with_cause) == 7
    assert all(row.cause_title for row in with_cause)


def test_write_cause_details_when_fixtures_parsed_then_report_lists_codes(parsed, tmp_path):
    tenders, _ = parsed
    path = tmp_path / "cause_details.json"

    write_cause_details(tenders, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["tenders_total"] == 84
    assert payload["tenders_with_cause"] == 7
    assert payload["codes"]["technicalReasons"] == 3
    assert payload["schemes"] == {"DECREE1178": 4, "LAW922": 3}


# ── Типи колонок у Parquet ──────────────────────────────────────────────────


def test_run_when_parquet_written_then_money_columns_are_integer_kopiyky(frames):
    tenders, items = frames

    money_columns = ["value_amount_kop", "award_amount_kop", "contract_amount_kop", "contract_amount_net_kop"]

    assert all(tenders.schema[column] == pl.Int64 for column in money_columns)
    assert items.schema["unit_value_amount_kop"] == pl.Int64
    assert tenders.schema["procuring_entity_id"] == pl.String


def test_run_when_parquet_written_then_quantity_keeps_decimal_type(frames):
    _, items = frames

    assert isinstance(items.schema["quantity"], pl.Decimal)


def test_run_when_parquet_written_then_row_counts_match_fixtures(frames):
    tenders, items = frames

    assert tenders.height == 84
    assert items.height == 230

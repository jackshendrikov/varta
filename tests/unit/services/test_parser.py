import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import zstandard

from tests.constants import VALID_COMPANY_CODE_1
from varta.core.exceptions import IngestError, SchemaError
from varta.services.prozorro.parser import (
    SCHEMA_VERSION,
    TenderParser,
    iter_raw_bodies,
    parse_tender,
    write_cause_details,
)

_ID = "0000734c7e774f1ca2576754f13d8664"


def _body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": _ID,
        "tenderID": "UA-2022-01-28-000725-a",
        "procurementMethod": "limited",
        "procurementMethodType": "reporting",
        "mainProcurementCategory": "goods",
        "date": "2022-02-08T13:16:32.456005+02:00",
        "value": {"amount": 30250.0, "currency": "UAH", "valueAddedTaxIncluded": True},
        "procuringEntity": {
            "identifier": {"scheme": "UA-EDR", "id": "02142891"},
            "address": {"region": "Донецька область"},
            "kind": "general",
        },
        "items": [],
        "awards": [],
        "contracts": [],
    }
    body.update(overrides)
    return body


def _item(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": "eed5c2038db99b7f63e6fa90ac782447",
        "description": "Комплект",
        "quantity": 3.0,
        "classification": {"scheme": "ДК021", "id": "35110000-8"},
        "unit": {"name": "штуки", "code": "H87"},
    }
    item.update(overrides)
    return item


def _write_flat(root: Path, bodies: dict[str, dict[str, Any]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for stem, body in bodies.items():
        (root / f"{stem}.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")


# ── Скалярні поля процедури ─────────────────────────────────────────────────


def test_parse_tender_when_minimal_body_then_scalar_fields_mapped():
    body = _body()

    row, items = parse_tender(body)

    assert row.id == _ID
    assert row.tender_id == "UA-2022-01-28-000725-a"
    assert row.procurement_method == "limited"
    assert row.procurement_method_type == "reporting"
    assert row.main_procurement_category == "goods"
    assert row.schema_version == SCHEMA_VERSION
    assert items == []


def test_parse_tender_when_date_has_offset_then_datetime_is_aware():
    body = _body(date="2022-02-08T13:16:32.456005+02:00")

    row, _ = parse_tender(body)

    assert row.date is not None
    assert row.date.utcoffset() is not None


def test_parse_tender_when_ocid_status_and_dates_present_then_all_captured():
    body = _body(
        ocid="ocds-be6bcu-1919396b311440698311036861875336",
        status="complete",
        dateCreated="2025-02-07T15:06:50+02:00",
        dateModified="2025-03-31T11:23:22+03:00",
    )

    row, _ = parse_tender(body)

    assert row.ocid == "ocds-be6bcu-1919396b311440698311036861875336"
    assert row.status == "complete"
    assert row.date_created is not None
    assert row.date_created.month == 2
    assert row.date_modified is not None
    assert row.date_modified.month == 3


def test_parse_tender_when_status_differs_then_rows_differ():
    complete, _ = parse_tender(_body(status="complete"))
    cancelled, _ = parse_tender(_body(status="cancelled"))

    assert complete.status == "complete"
    assert cancelled.status == "cancelled"
    assert complete != cancelled


def test_parse_tender_when_date_crosses_year_in_kyiv_then_local_year_wins():
    # 23:30 UTC 31 грудня - це вже 01:30 1 січня в Києві: рік і квартал беруться за київським часом
    body = _body(date="2021-12-31T23:30:00+00:00")

    row, _ = parse_tender(body)

    assert row.date is not None
    assert row.date.year == 2022
    assert (row.date.month - 1) // 3 + 1 == 1


def test_parse_tender_when_value_amount_is_float_then_amount_in_kopiyky():
    body = _body(value={"amount": 30250.0, "currency": "UAH", "valueAddedTaxIncluded": True})

    row, _ = parse_tender(body)

    assert row.value_amount_kop == 3025000
    assert row.value_currency == "UAH"
    assert row.value_vat_included is True


def test_parse_tender_when_amount_is_string_with_space_and_comma_then_amount_in_kopiyky():
    body = _body(value={"amount": "1 234,56", "currency": "UAH", "valueAddedTaxIncluded": False})

    row, _ = parse_tender(body)

    assert row.value_amount_kop == 123456


def test_parse_tender_when_entity_identifier_has_leading_zero_then_kept_as_string():
    body = _body(procuringEntity={"identifier": {"id": "04378209"}, "address": {"region": "Київ"}, "kind": "authority"})

    row, _ = parse_tender(body)

    assert row.procuring_entity_id == "04378209"
    assert row.procuring_entity_region == "Київ"
    assert row.procuring_entity_kind == "authority"


# ── Лоти ────────────────────────────────────────────────────────────────────


def test_parse_tender_when_no_lots_then_value_source_is_tender():
    body = _body()

    row, _ = parse_tender(body)

    assert row.n_lots == 0
    assert row.value_source == "tender"


def test_parse_tender_when_lots_present_then_value_source_is_lot():
    body = _body(
        lots=[{"id": "ee46696bc65f40449adf432b96dd589e", "value": {"amount": 415708.0, "currency": "UAH"}}],
        items=[_item(relatedLot="ee46696bc65f40449adf432b96dd589e")],
        value={"amount": 415708.0, "currency": "UAH", "valueAddedTaxIncluded": True},
    )

    row, items = parse_tender(body)

    assert row.n_lots == 1
    assert row.value_source == "lot"
    assert row.value_amount_kop == 41570800
    assert items[0].related_lot == "ee46696bc65f40449adf432b96dd589e"


def test_parse_tender_when_multiple_lots_then_lot_amounts_kept_per_lot():
    body = _body(
        lots=[
            {"id": "l1", "value": {"amount": 100000.0, "currency": "UAH"}},
            {"id": "l2", "value": {"amount": 250000.0, "currency": "UAH"}},
            {"id": "l3", "value": {"amount": 50000.5, "currency": "UAH"}},
        ],
        items=[_item(relatedLot="l1"), _item(relatedLot="l2"), _item(relatedLot="l3")],
        value={"amount": 400000.5, "currency": "UAH", "valueAddedTaxIncluded": True},
    )

    row, items = parse_tender(body)

    assert row.n_lots == 3
    assert row.value_source == "lot"
    assert row.lot_ids == ("l1", "l2", "l3")
    assert row.lot_amounts_kop == (10_000_000, 25_000_000, 5_000_050)
    # Верхньорівневий value лишається як опубліковано, не перераховується із суми лотів
    assert row.value_amount_kop == 40_000_050
    assert [item.related_lot for item in items] == ["l1", "l2", "l3"]


def test_parse_tender_when_lot_cancelled_then_status_kept_for_downstream_filtering():
    body = _body(
        lots=[
            {"id": "l1", "status": "active", "value": {"amount": 100000.0}},
            {"id": "l2", "status": "cancelled", "value": {"amount": 999.0}},
        ],
        items=[_item(relatedLot="l1")],
    )

    row, _ = parse_tender(body)

    # n_lots і lot_amounts_kop лишаються повними; скасований лот відсіює вже споживач за lot_statuses
    assert row.n_lots == 2
    assert row.lot_statuses == ("active", "cancelled")
    assert row.lot_amounts_kop == (10_000_000, 99_900)


# ── Позиції ─────────────────────────────────────────────────────────────────


def test_parse_tender_when_items_present_then_rows_carry_unit_code_and_quantity():
    body = _body(items=[_item(), _item(unit={"name": "штука", "code": "H87"}, quantity=1.5)])

    row, items = parse_tender(body)

    assert row.n_items == 2
    assert [item.item_index for item in items] == [0, 1]
    assert [item.unit_code for item in items] == ["H87", "H87"]
    assert [item.quantity for item in items] == [Decimal("3.0"), Decimal("1.5")]
    assert items[0].classification_id == "35110000-8"
    assert items[0].id == _ID


def test_parse_tender_when_item_has_own_id_then_it_identifies_the_row():
    body = _body(items=[_item(id="aaa"), _item(id="bbb")])

    _, items = parse_tender(body)

    assert [item.item_id for item in items] == ["aaa", "bbb"]
    assert [item.item_index for item in items] == [0, 1]


def test_parse_tender_when_item_id_absent_then_index_still_orders_rows():
    body = _body(items=[_item(id=None), _item(id=None)])

    _, items = parse_tender(body)

    assert [item.item_id for item in items] == [None, None]
    assert [item.item_index for item in items] == [0, 1]


def test_parse_tender_when_unit_value_present_then_amount_in_kopiyky():
    body = _body(items=[_item(unit={"name": "штуки", "code": "H87", "value": {"amount": 12.34, "currency": "UAH"}})])

    _, items = parse_tender(body)

    assert items[0].unit_value_amount_kop == 1234


def test_parse_tender_when_unit_absent_then_unit_fields_are_none():
    body = _body(items=[_item(unit=None)])

    _, items = parse_tender(body)

    assert items[0].unit_code is None
    assert items[0].unit_name is None
    assert items[0].unit_value_amount_kop is None


def test_parse_tender_when_quantity_is_zero_then_kept_as_zero():
    body = _body(items=[_item(quantity=0)])

    _, items = parse_tender(body)

    assert items[0].quantity == Decimal(0)


def test_parse_tender_when_quantity_missing_then_none():
    body = _body(items=[_item(quantity=None)])

    _, items = parse_tender(body)

    assert items[0].quantity is None


def test_parse_tender_when_items_empty_then_no_item_rows():
    body = _body(items=[])

    row, items = parse_tender(body)

    assert row.n_items == 0
    assert items == []


# ── Рішення й постачальники ─────────────────────────────────────────────────


def test_parse_tender_when_awards_present_then_statuses_and_suppliers_collected():
    body = _body(
        awards=[
            {
                "status": "active",
                "value": {"amount": 27899.0, "currency": "UAH"},
                "suppliers": [
                    {"identifier": {"id": "25216209"}, "address": {"region": "Запорізька область"}, "scale": "mid"}
                ],
            },
            {"status": "cancelled", "value": {"amount": 100.0}, "suppliers": []},
        ]
    )

    row, _ = parse_tender(body)

    assert row.n_awards == 2
    assert row.award_statuses == ("active", "cancelled")
    assert row.award_amount_kop == 2789900
    assert row.supplier_ids == ("25216209",)
    assert row.supplier_scales == ("mid",)
    assert row.supplier_regions == ("Запорізька область",)


def test_parse_tender_when_award_not_active_then_its_suppliers_excluded():
    body = _body(
        awards=[
            {
                "status": "active",
                "value": {"amount": 500.0, "currency": "UAH"},
                "suppliers": [{"identifier": {"id": "25216209", "scheme": "UA-EDR"}, "scale": "mid"}],
            },
            {
                "status": "unsuccessful",
                "value": {"amount": 400.0, "currency": "UAH"},
                "suppliers": [{"identifier": {"id": "31111111", "scheme": "UA-EDR"}, "scale": "sme"}],
            },
        ]
    )

    row, _ = parse_tender(body)

    # award_statuses лишається повним переліком, а постачальники - лише за чинним рішенням
    assert row.award_statuses == ("active", "unsuccessful")
    assert row.supplier_ids == ("25216209",)
    assert row.supplier_scales == ("mid",)
    assert row.award_amount_kop == 50000


def test_parse_tender_when_supplier_code_present_then_kept_verbatim_not_padded():
    body = _body(
        awards=[
            {
                "status": "active",
                "suppliers": [
                    {"identifier": {"id": "1234567", "scheme": "UA-EDR"}},  # 7 знаків - як у джерелі
                    {"identifier": {"id": "123456789", "scheme": "UA-EDR"}},  # 9 знаків - серія паспорта, не РНОКПП
                ],
            }
        ]
    )

    row, _ = parse_tender(body)

    # Провідний нуль у рядку JSON не губиться, тому доповнювати нема чого; форматну звірку з
    # каркасом робить перевірка валідності
    assert row.supplier_ids == ("1234567", "123456789")


def test_parse_tender_when_supplier_code_has_leading_space_then_only_trimmed():
    body = _body(
        awards=[{"status": "active", "suppliers": [{"identifier": {"id": " 3288103682", "scheme": "UA-EDR"}}]}]
    )

    row, _ = parse_tender(body)

    assert row.supplier_ids == ("3288103682",)


def test_parse_tender_when_supplier_is_non_resident_then_code_and_scheme_kept():
    body = _body(
        awards=[
            {
                "status": "active",
                "suppliers": [{"identifier": {"id": "BE0123456789", "scheme": "BE-BCE_KBO"}, "scale": "large"}],
            }
        ]
    )

    row, _ = parse_tender(body)

    assert row.supplier_ids == ("BE0123456789",)
    assert row.supplier_schemes == ("BE-BCE_KBO",)


def test_parse_tender_when_entity_code_present_then_kept_verbatim():
    body = _body(procuringEntity={"identifier": {"id": "04378209", "scheme": "UA-EDR"}, "kind": "general"})

    row, _ = parse_tender(body)

    assert row.procuring_entity_id == "04378209"
    assert row.procuring_entity_scheme == "UA-EDR"


def test_parse_tender_when_entity_identifier_absent_then_code_is_none():
    body = _body(procuringEntity={"address": {"region": "Київ"}, "kind": "general"})

    row, _ = parse_tender(body)

    assert row.procuring_entity_id is None
    assert row.procuring_entity_kind == "general"


def test_parse_tender_when_supplier_code_is_blank_then_dropped_to_none():
    body = _body(awards=[{"status": "active", "suppliers": [{"identifier": {"id": "   ", "scheme": "UA-EDR"}}]}])

    row, _ = parse_tender(body)

    assert row.supplier_ids == (None,)


def test_parse_tender_when_awards_absent_then_counts_are_zero():
    body = _body()
    body.pop("awards")
    body.pop("contracts")

    row, _ = parse_tender(body)

    assert row.n_awards == 0
    assert row.n_contracts == 0
    assert row.award_amount_kop is None
    assert row.supplier_ids == ()


# ── Договори ────────────────────────────────────────────────────────────────


def test_parse_tender_when_contracts_active_then_amounts_summed_in_kopiyky():
    body = _body(
        contracts=[
            {
                "status": "active",
                "value": {"amount": 27899.0, "amountNet": 23249.17, "currency": "UAH"},
                "dateSigned": "2022-02-08T13:16:32+02:00",
            },
            {
                "status": "active",
                "value": {"amount": 100.5, "amountNet": 83.75, "currency": "UAH"},
                "dateSigned": "2022-03-01T10:00:00+02:00",
            },
        ]
    )

    row, _ = parse_tender(body)

    assert row.n_contracts == 2
    assert row.n_active_contracts == 2
    assert row.contract_amount_kop == 2799950
    assert row.contract_amount_net_kop == 2333292
    assert row.n_contracts_with_amount_net == 2
    assert row.contract_date_signed is not None
    assert row.contract_date_signed.year == 2022


def test_parse_tender_when_contracts_only_cancelled_then_active_aggregates_empty():
    body = _body(contracts=[{"status": "cancelled", "value": {"amount": 27899.0, "amountNet": 27899.0}}])

    row, _ = parse_tender(body)

    assert row.n_contracts == 1
    assert row.n_active_contracts == 0
    assert row.contract_amount_kop is None
    assert row.contract_amount_net_kop is None
    assert row.contract_statuses == ("cancelled",)
    assert row.n_contracts_with_amount_net == 1


def test_parse_tender_when_contract_cancelled_alongside_active_then_only_active_summed():
    body = _body(
        contracts=[
            {"status": "cancelled", "value": {"amount": 1000.0, "amountNet": 1000.0}},
            {"status": "active", "value": {"amount": 200.0, "amountNet": 200.0}},
        ]
    )

    row, _ = parse_tender(body)

    assert row.n_active_contracts == 1
    assert row.contract_amount_kop == 20000


# ── Підстава ────────────────────────────────────────────────────────────────


def test_parse_tender_when_cause_details_present_then_code_and_scheme_extracted():
    body = _body(
        causeDetails={
            "code": "technicalReasons",
            "title": "Абзац 4 підпункту 5 пункту 13",
            "scheme": "DECREE1178",
            "description": "Відсутність конкуренції з технічних причин",
            "uri": "https://zakon.rada.gov.ua/laws/show/1178-2022",
        }
    )

    row, _ = parse_tender(body)

    assert row.cause_code == "technicalReasons"
    assert row.cause_scheme == "DECREE1178"
    assert row.cause_title == "Абзац 4 підпункту 5 пункту 13"


def test_parse_tender_when_cause_details_has_only_code_then_parsed():
    body = _body(causeDetails={"code": "quick"})

    row, _ = parse_tender(body)

    assert row.cause_code == "quick"
    assert row.cause_scheme is None


def test_parse_tender_when_cause_details_absent_then_cause_is_none():
    body = _body()

    row, _ = parse_tender(body)

    assert row.cause_code is None


def test_parse_tender_when_deprecated_cause_fields_present_then_ignored():
    body = _body(cause="technicalReasons", causeDescription="Відсутність конкуренції")

    row, _ = parse_tender(body)

    assert row.cause_code is None
    assert row.cause_scheme is None


# ── Невідомі значення енумів ────────────────────────────────────────────────


def test_parse_tender_when_method_type_unknown_then_kept_verbatim():
    body = _body(procurementMethodType="aboveThreshold")

    row, _ = parse_tender(body)

    assert row.procurement_method_type == "aboveThreshold"


def test_parse_tender_when_entity_kind_unknown_then_kept_verbatim():
    body = _body(procuringEntity={"identifier": {"id": VALID_COMPANY_CODE_1}, "kind": "central"})

    row, _ = parse_tender(body)

    assert row.procuring_entity_kind == "central"


# ── Негативні випадки ───────────────────────────────────────────────────────


def test_parse_tender_when_id_missing_then_schema_error():
    body = _body()
    body.pop("id")

    with pytest.raises(SchemaError):
        parse_tender(body)


def test_parse_tender_when_body_is_not_mapping_then_schema_error():
    with pytest.raises(SchemaError):
        parse_tender(["not-a-tender"])  # type: ignore[arg-type]


def test_parse_tender_when_cause_details_without_code_then_schema_error():
    body = _body(causeDetails={"scheme": "DECREE1178"})

    with pytest.raises(SchemaError):
        parse_tender(body)


def test_parse_tender_when_date_is_naive_then_schema_error():
    body = _body(date="2022-02-08T13:16:32")

    with pytest.raises(SchemaError):
        parse_tender(body)


def test_parse_tender_when_amount_separator_is_ambiguous_then_schema_error():
    body = _body(value={"amount": "1,234", "currency": "UAH"})

    with pytest.raises(SchemaError):
        parse_tender(body)


def test_parse_tender_when_quantity_scale_exceeds_limit_then_schema_error():
    body = _body(items=[_item(quantity="0.1234567890123456")])

    with pytest.raises(SchemaError):
        parse_tender(body)


def test_parse_tender_when_quantity_has_gigacalorie_precision_then_kept():
    # CPV 09320000-8 (пара/гаряча вода), реальний випадок ярусу 2: лічильник дає 12 знаків після коми
    body = _body(items=[_item(quantity="52.080641771414", unit={"name": "гігакалорія", "code": "E11"})])

    _, items = parse_tender(body)

    assert items[0].quantity == Decimal("52.080641771414")


def test_parse_tender_when_value_absent_then_amount_is_none():
    body = _body()
    body.pop("value")

    row, _ = parse_tender(body)

    assert row.value_amount_kop is None
    assert row.value_currency is None


# ── Обхід сирого каталогу ───────────────────────────────────────────────────


def test_iter_raw_bodies_when_shards_and_flat_files_then_all_yielded(tmp_path: Path):
    shard = tmp_path / "00"
    shard.mkdir(parents=True)
    payload = json.dumps(_body(), ensure_ascii=False).encode("utf-8")
    (shard / f"{_ID}.json.zst").write_bytes(zstandard.ZstdCompressor().compress(payload))
    _write_flat(tmp_path, {"11111111111111111111111111111111": _body(id="1" * 32)})

    found = dict(iter_raw_bodies(tmp_path))

    assert set(found) == {_ID, "1" * 32}
    assert found[_ID]["procurementMethodType"] == "reporting"


def test_iter_raw_bodies_when_file_is_not_json_then_schema_error(tmp_path: Path):
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(SchemaError):
        list(iter_raw_bodies(tmp_path))


def test_iter_raw_bodies_when_root_missing_then_ingest_error(tmp_path: Path):
    with pytest.raises(IngestError):
        list(iter_raw_bodies(tmp_path / "absent"))


def test_iter_raw_bodies_when_archive_is_corrupt_then_schema_error(tmp_path: Path):
    (tmp_path / f"{_ID}.json.zst").write_bytes(b"not a zstd frame")

    with pytest.raises(SchemaError, match=_ID):
        list(iter_raw_bodies(tmp_path))


def test_iter_raw_bodies_when_json_is_not_an_object_then_schema_error(tmp_path: Path):
    (tmp_path / f"{_ID}.json").write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(SchemaError, match=_ID):
        list(iter_raw_bodies(tmp_path))


# ── Прогін парсера ──────────────────────────────────────────────────────────


def test_run_when_all_files_parse_then_row_count_matches_input(tmp_path: Path):
    raw = tmp_path / "raw"
    _write_flat(
        raw,
        {
            "1" * 32: _body(id="1" * 32, items=[_item()]),
            "2" * 32: _body(id="2" * 32, items=[_item(), _item()], procurementMethodType="aboveThreshold"),
        },
    )
    parser = TenderParser(raw)

    report = parser.run(tmp_path / "api_tenders.parquet", tmp_path / "api_items.parquet")

    assert report.files == 2
    assert report.tenders == 2
    assert report.items == 3
    assert report.method_types == {"aboveThreshold": 1, "reporting": 1}
    assert report.unknown_enums["procurementMethodType"] == {"aboveThreshold": 1}
    assert pl.read_parquet(tmp_path / "api_tenders.parquet").height == 2
    assert pl.read_parquet(tmp_path / "api_items.parquet").height == 3


def test_run_when_finished_then_parsed_rows_stay_available_for_reports(tmp_path: Path):
    raw = tmp_path / "raw"
    _write_flat(raw, {"1" * 32: _body(id="1" * 32, causeDetails={"code": "quick", "scheme": "LAW922"})})
    parser = TenderParser(raw)

    parser.run(tmp_path / "t.parquet", tmp_path / "i.parquet")

    assert [row.cause_code for row in parser.tender_rows] == ["quick"]


def test_run_when_money_columns_written_then_dtype_is_int64(tmp_path: Path):
    raw = tmp_path / "raw"
    _write_flat(raw, {"1" * 32: _body(id="1" * 32, items=[_item()])})
    parser = TenderParser(raw)

    parser.run(tmp_path / "t.parquet", tmp_path / "i.parquet")

    tenders = pl.read_parquet(tmp_path / "t.parquet")
    items = pl.read_parquet(tmp_path / "i.parquet")
    assert tenders.schema["value_amount_kop"] == pl.Int64
    assert tenders.schema["contract_amount_net_kop"] == pl.Int64
    assert items.schema["unit_value_amount_kop"] == pl.Int64


def test_run_when_one_file_is_broken_then_schema_error_names_it(tmp_path: Path):
    raw = tmp_path / "raw"
    _write_flat(raw, {"1" * 32: _body(id="1" * 32)})
    broken = _body(id="2" * 32)
    broken.pop("id")
    _write_flat(raw, {"2" * 32: broken})
    parser = TenderParser(raw)

    with pytest.raises(SchemaError, match="2" * 32):
        parser.run(tmp_path / "t.parquet", tmp_path / "i.parquet")


def test_run_when_same_id_as_json_and_zst_then_schema_error(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    body = _body(id="1" * 32)
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    (raw / f"{'1' * 32}.json").write_bytes(payload)
    (raw / f"{'1' * 32}.json.zst").write_bytes(zstandard.ZstdCompressor().compress(payload))
    parser = TenderParser(raw)

    with pytest.raises(SchemaError, match="дубльовані id"):
        parser.run(tmp_path / "t.parquet", tmp_path / "i.parquet")


def test_run_when_raw_root_is_empty_then_ingest_error(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    parser = TenderParser(raw)

    with pytest.raises(IngestError):
        parser.run(tmp_path / "t.parquet", tmp_path / "i.parquet")


def test_run_when_raw_root_missing_then_ingest_error(tmp_path: Path):
    parser = TenderParser(tmp_path / "absent")

    with pytest.raises(IngestError):
        parser.run(tmp_path / "t.parquet", tmp_path / "i.parquet")


def test_as_metrics_when_report_built_then_counters_and_shares_exported(tmp_path: Path):
    raw = tmp_path / "raw"
    _write_flat(
        raw,
        {
            "1" * 32: _body(id="1" * 32, items=[_item(), _item(unit={"code": "H87", "value": {"amount": 1.0}})]),
            "2" * 32: _body(id="2" * 32, items=[_item()], causeDetails={"code": "quick", "scheme": "LAW922"}),
        },
    )

    metrics = TenderParser(raw).run(tmp_path / "t.parquet", tmp_path / "i.parquet").as_metrics()

    assert metrics["tenders"] == 2
    assert metrics["items"] == 3
    assert metrics["currencies"] == {"UAH": 2}
    assert metrics["share_tenders_with_cause"] == 0.5
    assert metrics["share_items_with_unit_value"] == pytest.approx(1 / 3)
    assert metrics["share_contracts_with_amount_net"] == 0.0


def test_build_report_when_status_and_lot_statuses_present_then_distributions_exported(tmp_path: Path):
    raw = tmp_path / "raw"
    _write_flat(
        raw,
        {
            "1" * 32: _body(id="1" * 32, status="complete", lots=[{"id": "l1", "status": "cancelled"}]),
            "2" * 32: _body(id="2" * 32, status="active", lots=[{"id": "l2", "status": "complete"}]),
        },
    )

    metrics = TenderParser(raw).run(tmp_path / "t.parquet", tmp_path / "i.parquet").as_metrics()

    assert metrics["tender_statuses"] == {"complete": 1, "active": 1}
    assert metrics["lot_statuses"] == {"cancelled": 1, "complete": 1}


def test_build_report_when_scale_unknown_in_cancelled_award_then_still_flagged(tmp_path: Path):
    raw = tmp_path / "raw"
    body = _body(
        id="1" * 32,
        awards=[
            {"status": "active", "suppliers": [{"identifier": {"id": VALID_COMPANY_CODE_1}, "scale": "sme"}]},
            {"status": "cancelled", "suppliers": [{"identifier": {"id": "87654321"}, "scale": "colossal"}]},
        ],
    )
    _write_flat(raw, {"1" * 32: body})

    metrics = TenderParser(raw).run(tmp_path / "t.parquet", tmp_path / "i.parquet").as_metrics()

    # Розподіл - лише активні (sme), але сторож бачить недокументований scale і в скасованому award
    assert metrics["supplier_scales"] == {"sme": 1}
    assert metrics["unknown_enums"]["awards[].suppliers[].scale"] == {"colossal": 1}


def test_write_cause_details_when_rows_have_causes_then_frequencies_written(tmp_path: Path):
    rows = [
        parse_tender(_body(causeDetails={"code": "technicalReasons", "scheme": "DECREE1178"}))[0],
        parse_tender(_body(causeDetails={"code": "technicalReasons", "scheme": "LAW922"}))[0],
        parse_tender(_body())[0],
    ]
    path = tmp_path / "cause_details.json"

    write_cause_details(rows, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["tenders_total"] == 3
    assert payload["tenders_with_cause"] == 2
    assert payload["codes"] == {"technicalReasons": 2}
    assert payload["schemes"] == {"DECREE1178": 1, "LAW922": 1}

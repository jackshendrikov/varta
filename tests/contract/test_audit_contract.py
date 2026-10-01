import collections
import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest
import respx

from varta.core.config import ProzorroSettings
from varta.core.exceptions import SchemaError
from varta.services.prozorro.audit_client import (
    AuditClient,
    MonitoringIndex,
    MonitoringRow,
    _checkpoint_path,
    _monitorings_for_cohort,
    audit_coverage,
    parse_monitoring,
    plan_audit_history_collection,
)
from varta.services.prozorro.client import ProzorroClient

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "monitorings"
_MANIFEST = Path(__file__).resolve().parents[1] / "fixtures" / "MANIFEST.json"
_AUDIT_URL = "https://audit.test"
_FEED_URL = f"{_AUDIT_URL}/monitorings"
_HEX32 = r"^[0-9a-f]{32}$"


def _settings(**overrides: object) -> ProzorroSettings:
    values: dict[str, object] = {
        "base_url": "https://api.test",
        "audit_base_url": _AUDIT_URL,
        "user_agent": "varta/test",
        "rps": 500,
        "concurrency": 8,
        "timeout_s": 5,
        "connect_timeout_s": 5,
        "max_retries": 3,
    }
    values.update(overrides)
    return ProzorroSettings(**values)  # type: ignore[arg-type]


async def _noop_sleep(_seconds: float) -> None:
    return None


def _transport() -> ProzorroClient:
    return ProzorroClient(_settings(), base_url=_AUDIT_URL, sleep=_noop_sleep)


def _page(elements: list[dict[str, object]], *, offset: object) -> dict[str, object]:
    return {"data": elements, "next_page": {"offset": offset}}


def _el(monitoring_id: str, *, tender_id: str | None = None, status: str = "addressed") -> dict[str, object]:
    return {"id": monitoring_id, "tender_id": tender_id or ("a" * 32), "status": status}


def _raw_bodies() -> list[tuple[str, dict[str, object]]]:
    """Пари (stem файлу, тіло JSON) для всіх 10 фікстур моніторингів."""
    return [(p.stem, json.loads(p.read_text(encoding="utf-8"))) for p in sorted(_FIXTURES.glob("*.json"))]


@pytest.fixture(scope="module")
def parsed() -> list[MonitoringRow]:
    """Парсить усі 10 фікстур один раз на модуль."""
    return [parse_monitoring(body) for _stem, body in _raw_bodies()]


# ── Парсинг фікстур ────────────────────────────────────────────────────────


def test_parse_monitoring_when_all_fixtures_read_then_id_equals_file_stem(parsed: list[MonitoringRow]) -> None:
    by_id = {row.monitoring_id: row for row in parsed}

    assert len(parsed) == 10
    assert len(by_id) == 10
    for stem, body in _raw_bodies():
        expected = stem.split("_", 1)[1]
        assert body["id"] == expected
        assert by_id[expected].monitoring_id == expected


def test_parse_monitoring_when_fixtures_parsed_then_status_distribution_matches_manifest(
    parsed: list[MonitoringRow],
) -> None:
    distribution = collections.Counter(row.status for row in parsed)

    assert distribution == {"active": 2, "addressed": 2, "closed": 2, "completed": 2, "declined": 2}


def test_parse_monitoring_when_fixtures_parsed_then_tender_id_is_32_hex(parsed: list[MonitoringRow]) -> None:
    assert all(re.match(_HEX32, row.tender_id) for row in parsed)


def test_parse_monitoring_when_risk_indicators_in_raw_then_absent_from_dto_but_still_parsed() -> None:
    with_risk = [(stem, body) for stem, body in _raw_bodies() if "riskIndicators" in body]

    assert len(with_risk) == 3
    for _stem, body in with_risk:
        row = parse_monitoring(body)
        assert set(dataclasses.asdict(row)) == {"monitoring_id", "tender_id", "status"}
        assert not hasattr(row, "riskIndicators")
        assert row.monitoring_id == body["id"]
        assert row.status == body["status"]
        assert row.tender_id == body["tender_id"]


def test_parse_monitoring_when_body_not_object_then_raises_schema_error() -> None:
    with pytest.raises(SchemaError):
        parse_monitoring(["not", "an", "object"])  # type: ignore[arg-type]


def test_manifest_when_monitoring_census_read_then_matches_contract_verbatim() -> None:
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))

    assert manifest["monitoring_census"] == {
        "active": 640,
        "addressed": 54002,
        "declined": 15598,
        "closed": 7441,
        "completed": 4802,
        "stopped": 3,
    }


# ── Обхід стрічки /monitorings ─────────────────────────────────────────────


@respx.mock
async def test_monitoring_index_when_feed_walked_then_row_written_and_offset_forwarded_verbatim(tmp_path) -> None:
    route = respx.get(_FEED_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_el("m1", tender_id="a" * 32, status="addressed")], offset=1699999999.123)),
            httpx.Response(200, json=_page([], offset=1699999999.123)),
            httpx.Response(200, json=_page([], offset=1699999999.123)),
        ]
    )
    index_path = tmp_path / "monitoring_index.parquet"

    async with _transport() as client:
        await MonitoringIndex(AuditClient(client), index_path, sleep=_noop_sleep).run()

    frame = pl.read_parquet(index_path)
    assert frame.columns == ["monitoring_id", "tender_id", "status"]
    assert frame.row(0, named=True) == {"monitoring_id": "m1", "tender_id": "a" * 32, "status": "addressed"}
    assert route.calls[1].request.url.params["offset"] == "1699999999.123"


@respx.mock
async def test_monitoring_index_when_three_pages_then_all_rows_kept_in_order(tmp_path) -> None:
    respx.get(_FEED_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_el("m1"), _el("m2")], offset="OFF2")),
            httpx.Response(200, json=_page([_el("m3"), _el("m4")], offset="OFF3")),
            httpx.Response(200, json=_page([_el("m5"), _el("m6")], offset="OFF4")),
            httpx.Response(200, json=_page([], offset="OFF5")),
            httpx.Response(200, json=_page([], offset="OFF5")),
        ]
    )
    index_path = tmp_path / "monitoring_index.parquet"

    async with _transport() as client:
        await MonitoringIndex(AuditClient(client), index_path, sleep=_noop_sleep).run()

    frame = pl.read_parquet(index_path)
    assert frame["monitoring_id"].to_list() == ["m1", "m2", "m3", "m4", "m5", "m6"]


@respx.mock
async def test_monitoring_index_when_id_repeats_later_then_last_status_wins(tmp_path) -> None:
    respx.get(_FEED_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_el("m1", status="active"), _el("m2", status="declined")], offset="OFF2")),
            httpx.Response(200, json=_page([_el("m1", status="addressed")], offset="OFF3")),
            httpx.Response(200, json=_page([], offset="OFF4")),
            httpx.Response(200, json=_page([], offset="OFF4")),
        ]
    )
    index_path = tmp_path / "monitoring_index.parquet"

    async with _transport() as client:
        await MonitoringIndex(AuditClient(client), index_path, sleep=_noop_sleep).run()

    frame = pl.read_parquet(index_path).sort("monitoring_id")
    assert dict(zip(frame["monitoring_id"], frame["status"], strict=True)) == {"m1": "addressed", "m2": "declined"}


@respx.mock
async def test_monitoring_index_when_checkpoint_incomplete_then_resumes_from_stored_offset(tmp_path) -> None:
    index_path = tmp_path / "monitoring_index.parquet"
    ckpt = _checkpoint_path(index_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(
        json.dumps(
            {
                "next_offset": "RESUME",
                "pages_done": 1,
                "raw_elements": 2,
                "page_size": 2,
                "active_seconds": 1.0,
                "crawl_started_at": "2026-09-04T00:00:00+00:00",
                "crawl_finished_at": None,
                "done": False,
                "ts": 1.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    parts = tmp_path / "monitoring_index.parts"
    parts.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"monitoring_id": ["m1"], "tender_id": ["a" * 32], "status": ["addressed"]}).write_parquet(
        parts / "part_000001.parquet"
    )

    route = respx.get(_FEED_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_el("m2", status="declined")], offset="OFF3")),
            httpx.Response(200, json=_page([], offset="OFF4")),
            httpx.Response(200, json=_page([], offset="OFF4")),
        ]
    )

    async with _transport() as client:
        await MonitoringIndex(AuditClient(client), index_path, sleep=_noop_sleep).run()

    assert route.calls[0].request.url.params["offset"] == "RESUME"
    assert sorted(pl.read_parquet(index_path)["monitoring_id"].to_list()) == ["m1", "m2"]


@respx.mock
async def test_monitoring_index_when_already_done_then_rerun_makes_no_requests(tmp_path) -> None:
    route = respx.get(_FEED_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_el("m1")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    index_path = tmp_path / "monitoring_index.parquet"

    async with _transport() as client:
        await MonitoringIndex(AuditClient(client), index_path, sleep=_noop_sleep).run()
    calls_after_first = route.call_count

    async with _transport() as client:
        await MonitoringIndex(AuditClient(client), index_path, sleep=_noop_sleep).run()

    assert route.call_count == calls_after_first
    assert calls_after_first > 0


@respx.mock
async def test_monitoring_index_when_transient_empty_mid_walk_then_retry_recovers(tmp_path) -> None:
    respx.get(_FEED_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_el("m1")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF2")),  # транзієнтна порожня
            httpx.Response(200, json=_page([_el("m2")], offset="OFF3")),  # повтор того самого запиту
            httpx.Response(200, json=_page([], offset="OFF4")),
            httpx.Response(200, json=_page([], offset="OFF4")),  # повтор підтверджує кінець
        ]
    )
    index_path = tmp_path / "monitoring_index.parquet"

    async with _transport() as client:
        await MonitoringIndex(AuditClient(client), index_path, sleep=_noop_sleep).run()

    assert sorted(pl.read_parquet(index_path)["monitoring_id"].to_list()) == ["m1", "m2"]


@respx.mock
async def test_monitoring_index_when_first_page_empty_then_raises_schema_error(tmp_path) -> None:
    respx.get(_FEED_URL).mock(return_value=httpx.Response(200, json=_page([], offset=1699999999.0)))
    index_path = tmp_path / "monitoring_index.parquet"

    async with _transport() as client:
        with pytest.raises(SchemaError):
            await MonitoringIndex(AuditClient(client), index_path, sleep=_noop_sleep).run()
    assert not index_path.exists()


@respx.mock
async def test_monitoring_index_when_nonempty_page_without_offset_then_raises_schema_error(tmp_path) -> None:
    respx.get(_FEED_URL).mock(return_value=httpx.Response(200, json={"data": [_el("m1")], "next_page": {}}))
    index_path = tmp_path / "monitoring_index.parquet"

    async with _transport() as client:
        with pytest.raises(SchemaError):
            await MonitoringIndex(AuditClient(client), index_path, sleep=_noop_sleep).run()


@respx.mock
async def test_monitoring_index_when_data_not_a_list_then_raises_schema_error(tmp_path) -> None:
    respx.get(_FEED_URL).mock(return_value=httpx.Response(200, json={"data": {"id": "m1"}, "next_page": {"offset": 1}}))
    index_path = tmp_path / "monitoring_index.parquet"

    async with _transport() as client:
        with pytest.raises(SchemaError):
            await MonitoringIndex(AuditClient(client), index_path, sleep=_noop_sleep).run()


@respx.mock
async def test_audit_client_get_monitoring_when_data_not_object_then_raises_schema_error() -> None:
    respx.get(f"{_AUDIT_URL}/monitorings/x").mock(return_value=httpx.Response(200, json={"data": [1, 2]}))

    async with _transport() as client:
        with pytest.raises(SchemaError):
            await AuditClient(client).get_monitoring("x")


# ── Зведення покриття ──────────────────────────────────────────────────────


def _write_index(path: Path) -> None:
    pl.DataFrame(
        {
            "monitoring_id": ["m1", "m2", "m3", "m4", "m5"],
            "tender_id": ["T1", "T1", "T2", "T3", "T4"],
            "status": ["addressed", "declined", "declined", "closed", "completed"],
        }
    ).write_parquet(path)


def _write_census(path: Path) -> None:
    pl.DataFrame(
        {
            "id": ["T1", "T2", "T4"],
            "tender_code": ["UA-2023-01-01-000001", "UA-2024-05-05-000002", "UA-2023-09-09-000004"],
            "procurement_method_type": ["reporting", "negotiation", "reporting"],
        }
    ).write_parquet(path)


@pytest.fixture
def coverage(tmp_path: Path) -> dict[str, Any]:
    index_path = tmp_path / "monitoring_index.parquet"
    census_path = tmp_path / "feed_census.parquet"
    _write_index(index_path)
    _write_census(census_path)
    return audit_coverage(index_path, census_path)


def test_audit_coverage_when_procedure_has_two_monitorings_then_counted_once(coverage: dict[str, Any]) -> None:
    assert coverage["monitorings_total"] == 5
    assert coverage["procedures_total"] == 4
    assert coverage["matched"] == 3
    assert coverage["unmatched"] == 1
    assert coverage["status_distribution"] == {"addressed": 1, "declined": 2, "closed": 1, "completed": 1}


def test_audit_coverage_when_noncompetitive_segment_then_split_by_strictest_status(coverage: dict[str, Any]) -> None:
    # T1: reporting, addressed+declined -> addressed; T2: negotiation, declined; T4: reporting, completed
    assert coverage["noncompetitive"] == {
        "total": 3,
        "addressed": 1,
        "declined": 1,
        "completed": 1,
        "closed": 0,
        "other": 0,
    }
    assert coverage["binary_label_pairs"] == 2


def test_audit_coverage_when_joined_then_method_type_and_year_share_denominator(coverage: dict[str, Any]) -> None:
    assert coverage["by_method_type"] == {"reporting": 2, "negotiation": 1}
    assert coverage["by_year"] == {"2023": 2, "2024": 1}
    assert coverage["by_method_type_year"] == {"reporting": {"2023": 2}, "negotiation": {"2024": 1}}


def test_audit_coverage_when_built_then_carries_disclosure_note(coverage: dict[str, Any]) -> None:
    assert any("disclosure=deferred" in note for note in coverage["notes"])


def test_audit_coverage_when_census_empty_then_zero_matched_and_no_crash(tmp_path: Path) -> None:
    index_path = tmp_path / "monitoring_index.parquet"
    census_path = tmp_path / "feed_census.parquet"
    _write_index(index_path)
    pl.DataFrame(
        schema={"id": pl.String, "tender_code": pl.String, "procurement_method_type": pl.String}
    ).write_parquet(census_path)

    result = audit_coverage(index_path, census_path)

    assert result["matched"] == 0
    assert result["unmatched"] == 4
    assert result["noncompetitive"]["total"] == 0


def test_audit_coverage_when_census_missing_then_raises_schema_error(tmp_path: Path) -> None:
    index_path = tmp_path / "monitoring_index.parquet"
    _write_index(index_path)

    with pytest.raises(SchemaError):
        audit_coverage(index_path, tmp_path / "absent.parquet")


@pytest.mark.parametrize("missing", ["id", "tender_code", "procurement_method_type"])
def test_audit_coverage_when_census_lacks_required_column_then_raises_schema_error(
    tmp_path: Path, missing: str
) -> None:
    index_path = tmp_path / "monitoring_index.parquet"
    census_path = tmp_path / "feed_census.parquet"
    _write_index(index_path)
    columns = {"id": ["T1"], "tender_code": ["UA-2023-01-01-000001"], "procurement_method_type": ["reporting"]}
    del columns[missing]
    pl.DataFrame(columns).write_parquet(census_path)

    with pytest.raises(SchemaError, match=missing):
        audit_coverage(index_path, census_path)


# ── Сегменти адресного дозбору (фінальний bounded-експеримент скорингу) ─────────────────────────────────────


def _write_segmented_index_and_cohort(tmp_path: Path) -> tuple[Path, Path]:
    """Індекс і accepted cohort з рівно одним моніторингом на кожен із сегментів A/B/C/X."""
    index_path = tmp_path / "monitoring_index.parquet"
    cohort_path = tmp_path / "silver.parquet"
    pl.DataFrame(
        {
            "monitoring_id": ["mA", "mB", "mC", "mX"],
            "tender_id": ["tA", "tB", "tC", "tX"],
            "status": ["addressed", "declined", "closed", "completed"],
        }
    ).write_parquet(index_path)
    pl.DataFrame({"id": ["tA", "tB", "tC", "tX"], "segment": ["A", "B", "C", "X"]}).write_parquet(cohort_path)
    return index_path, cohort_path


def test_monitorings_for_cohort_when_segments_abc_requested_then_x_excluded(tmp_path: Path) -> None:
    index_path, cohort_path = _write_segmented_index_and_cohort(tmp_path)

    rows = _monitorings_for_cohort(index_path, cohort_path, segments=("A", "B", "C"))

    assert {monitoring_id for monitoring_id, _tender_id, _status in rows} == {"mA", "mB", "mC"}


def test_monitorings_for_cohort_when_segments_omitted_then_default_stays_segment_a_only(tmp_path: Path) -> None:
    # Регресія на незмінність шляху заморожених OOF-прогнозів і правила фіксації моменту й
    # результату процедури аудиту: дефолт не повинен розширитись мовчки.
    index_path, cohort_path = _write_segmented_index_and_cohort(tmp_path)

    rows = _monitorings_for_cohort(index_path, cohort_path)

    assert [(monitoring_id, tender_id) for monitoring_id, tender_id, _status in rows] == [("mA", "tA")]


def test_plan_audit_history_collection_when_within_cap_then_status_ready_with_exact_counts(tmp_path: Path) -> None:
    index_path, cohort_path = _write_segmented_index_and_cohort(tmp_path)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "mA.json").write_text("{}", encoding="utf-8")  # лише mA уже кешовано

    plan = plan_audit_history_collection(index_path, cohort_path, cache_dir, segments=("A", "B", "C"), cap=10)

    assert plan.total == 3
    assert plan.cached == 1
    assert plan.to_fetch == 2
    assert plan.cap == 10
    assert plan.status == "ready"
    assert plan.as_dict() == {
        "segments": ["A", "B", "C"],
        "total": 3,
        "cached": 1,
        "to_fetch": 2,
        "cap": 10,
        "status": "ready",
    }


def test_plan_audit_history_collection_when_to_fetch_exceeds_cap_then_collection_not_feasible(tmp_path: Path) -> None:
    index_path, cohort_path = _write_segmented_index_and_cohort(tmp_path)
    cache_dir = tmp_path / "cache"  # порожній кеш - усі 3 монiторинги лишаються to_fetch

    plan = plan_audit_history_collection(index_path, cohort_path, cache_dir, segments=("A", "B", "C"), cap=2)

    assert plan.total == 3
    assert plan.cached == 0
    assert plan.to_fetch == 3
    assert plan.cap == 2
    assert plan.status == "collection_not_feasible"

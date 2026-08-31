import json
from datetime import date

import httpx
import polars as pl
import pytest
import respx

from varta.core.config import ProzorroSettings
from varta.core.exceptions import ProzorroRequestError, SchemaError
from varta.services.prozorro import feed_census
from varta.services.prozorro.client import ProzorroClient

_BASE_URL = "https://api.test"
_START_URL = f"{_BASE_URL}/tenders"
_SINCE = date(2000, 1, 1)


def _settings(**overrides: object) -> ProzorroSettings:
    values: dict[str, object] = {
        "base_url": _BASE_URL,
        "audit_base_url": "https://audit.test",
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


def _client(*, fast_retry: bool = False, base_url: str = _BASE_URL) -> ProzorroClient:
    if fast_retry:
        return ProzorroClient(_settings(base_url=base_url), sleep=_noop_sleep)
    return ProzorroClient(_settings(base_url=base_url))


def _element(
    el_id: str,
    *,
    pmt: str = "belowThreshold",
    tender_id: str = "UA-2024-01-01-000001",
    status: str = "complete",
    date_modified: str = "2024-01-01T00:00:00+02:00",
) -> dict[str, str]:
    return {
        "id": el_id,
        "dateModified": date_modified,
        "tenderID": tender_id,
        "procurementMethodType": pmt,
        "status": status,
    }


def _page(elements: list[dict[str, str]], *, offset: str) -> dict[str, object]:
    return {
        "data": elements,
        "next_page": {"offset": offset, "path": f"/api/2.5/tenders?offset={offset}", "uri": "https://x"},
    }


# ── Happy path ─────────────────────────────────────────────────────────────


@respx.mock
async def test_census_when_three_pages_then_all_rows_written_to_parquet(tmp_path) -> None:
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a"), _element("b")], offset="OFF2")),
            httpx.Response(200, json=_page([_element("c")], offset="OFF3")),
            httpx.Response(200, json=_page([_element("d"), _element("e")], offset="OFF4")),
            httpx.Response(200, json=_page([], offset="OFF5")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    frame = pl.read_parquet(census_path)
    assert sorted(frame["id"].to_list()) == ["a", "b", "c", "d", "e"]
    assert frame.columns == ["id", "tender_code", "procurement_method_type", "status", "date_modified"]


@respx.mock
async def test_census_when_element_has_full_opt_fields_then_values_preserved(tmp_path) -> None:
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json=_page(
                    [_element("a", pmt="reporting", tender_id="UA-2023-09-09-000777")],
                    offset="OFF2",
                ),
            ),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    assert pl.read_parquet(census_path).row(0, named=True) == {
        "id": "a",
        "tender_code": "UA-2023-09-09-000777",
        "procurement_method_type": "reporting",
        "status": "complete",
        "date_modified": "2024-01-01T00:00:00+02:00",
    }


@respx.mock
async def test_census_when_id_repeats_on_later_page_then_freshest_kept(tmp_path) -> None:
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json=_page([_element("x", pmt="reporting", date_modified="2024-03-02T00:00:00+02:00")], offset="OFF2"),
            ),
            httpx.Response(
                200,
                json=_page(
                    [
                        _element("x", pmt="belowThreshold", date_modified="2024-03-01T00:00:00+02:00"),
                        _element("y"),
                    ],
                    offset="OFF3",
                ),
            ),
            httpx.Response(200, json=_page([], offset="OFF4")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    frame = pl.read_parquet(census_path).sort("id")
    assert frame["id"].to_list() == ["x", "y"]
    x = frame.filter(pl.col("id") == "x").row(0, named=True)
    assert x["date_modified"] == "2024-03-02T00:00:00+02:00"
    assert x["procurement_method_type"] == "reporting"


@respx.mock
async def test_census_when_offset_is_opaque_string_then_passed_verbatim(tmp_path) -> None:
    weird = "2025-03-14T10:22:31.123456|abc123"
    route = respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a")], offset=weird)),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    assert route.calls[1].request.url.params["offset"] == weird
    assert route.calls[1].request.url.path == "/tenders"


@respx.mock
async def test_census_when_year_differs_from_date_modified_then_year_from_tender_code(tmp_path) -> None:
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json=_page(
                    [_element("a", tender_id="UA-2022-05-05-000001", date_modified="2025-07-01T00:00:00+03:00")],
                    offset="OFF2",
                ),
            ),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    result = feed_census.summarise(census_path)
    assert "2022" in result["distribution_by_year"]
    assert "2025" not in result["distribution_by_year"]
    assert result["distribution_by_year"]["2022"] == {"belowThreshold": 1}


@respx.mock
async def test_census_when_api_caps_page_at_100_then_summary_reports_actual_page_size(tmp_path) -> None:
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element(f"e{i}") for i in range(100)], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    assert feed_census.summarise(census_path)["page_size"] == 100


@respx.mock
async def test_census_when_frame_path_given_then_summary_has_missing_share(tmp_path) -> None:
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a"), _element("b")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"
    frame_path = tmp_path / "frame.parquet"
    pl.DataFrame({"id": ["a", "b", "c", "d"]}).write_parquet(frame_path)

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    assert feed_census.summarise(census_path, frame_path)["frame_missing_share"] == pytest.approx(0.5)


@respx.mock
async def test_census_when_frame_path_absent_then_summary_omits_missing_share(tmp_path) -> None:
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    assert "frame_missing_share" not in feed_census.summarise(census_path)


@respx.mock
async def test_census_when_unknown_pmt_value_then_recorded_as_is_and_crawl_completes(tmp_path) -> None:
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json=_page(
                    [_element("a", pmt="aboveThreshold"), _element("b", pmt="somethingBrandNew")],
                    offset="OFF2",
                ),
            ),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    values = set(pl.read_parquet(census_path)["procurement_method_type"].to_list())
    assert values == {"aboveThreshold", "somethingBrandNew"}


# ── Робастність / відновлення ──────────────────────────────────────────────


@respx.mock
async def test_census_when_base_url_has_api_prefix_then_no_path_doubling(tmp_path) -> None:
    base = "https://public-api.prozorro.gov.ua/api/2.5"
    route = respx.get(f"{base}/tenders").mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client(base_url=base) as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    second = route.calls[1].request.url
    assert second.path == "/api/2.5/tenders"
    assert "/api/2.5/api/2.5/" not in str(second)
    assert second.params["offset"] == "OFF2"


@respx.mock
async def test_census_when_resumed_after_request_failure_then_done_pages_not_refetched(tmp_path) -> None:
    route = respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a")], offset="OFF2")),
            httpx.Response(500),
            httpx.Response(500),
            httpx.Response(500),
            httpx.Response(200, json=_page([_element("b"), _element("c")], offset="OFF3")),
            httpx.Response(200, json=_page([], offset="OFF4")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client(fast_retry=True) as client:
        with pytest.raises(ProzorroRequestError):
            await feed_census.FeedCensus(client, census_path, _SINCE).run()

    calls_after_first = route.call_count  # 1 (сторінка 1) + 3 (невдалі спроби сторінки 2)

    async with _client(fast_retry=True) as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    # Другий прогін почав із збереженого offset: сторінку 1 не перезапитано
    assert route.call_count == calls_after_first + 2
    frame = pl.read_parquet(census_path)
    assert sorted(frame["id"].to_list()) == ["a", "b", "c"]


@respx.mock
async def test_census_when_crash_between_flush_and_checkpoint_then_resume_is_exact(tmp_path, monkeypatch) -> None:
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a")], offset="OFF2")),
            httpx.Response(200, json=_page([_element("b")], offset="OFF3")),
            httpx.Response(200, json=_page([_element("b")], offset="OFF3")),
            httpx.Response(200, json=_page([_element("c")], offset="OFF4")),
            httpx.Response(200, json=_page([], offset="OFF5")),
        ]
    )
    real = feed_census.FeedCensus._append_checkpoint
    calls = {"n": 0}

    def flaky(self, **kwargs) -> None:  # noqa: ANN001
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("crash between flush and checkpoint")
        real(self, **kwargs)

    monkeypatch.setattr(feed_census.FeedCensus, "_append_checkpoint", flaky)
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        with pytest.raises(RuntimeError):
            await feed_census.FeedCensus(client, census_path, _SINCE).run()

    monkeypatch.undo()

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    frame = pl.read_parquet(census_path)
    assert sorted(frame["id"].to_list()) == ["a", "b", "c"]


@respx.mock
async def test_census_when_crash_after_consolidate_then_census_already_atomic_and_resume_finalizes(
    tmp_path, monkeypatch
) -> None:
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a"), _element("b")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    real = feed_census.FeedCensus._append_checkpoint

    def flaky(self, **kwargs) -> None:  # noqa: ANN001
        if kwargs.get("done"):
            raise RuntimeError("crash after atomic replace, before done marker")
        real(self, **kwargs)

    monkeypatch.setattr(feed_census.FeedCensus, "_append_checkpoint", flaky)
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        with pytest.raises(RuntimeError):
            await feed_census.FeedCensus(client, census_path, _SINCE).run()

    # Підсумковий файл уже цілий і повний ще до позначки done - злиття атомарне
    assert sorted(pl.read_parquet(census_path)["id"].to_list()) == ["a", "b"]
    assert not (tmp_path / "feed_census.tmp.parquet").exists()
    monkeypatch.undo()

    async with _client() as client:
        result = await feed_census.FeedCensus(client, census_path, _SINCE).run()

    assert sorted(pl.read_parquet(census_path)["id"].to_list()) == ["a", "b"]
    assert result["records"] == 2
    assert not (tmp_path / "feed_census.parts").exists()


@respx.mock
async def test_census_when_already_completed_then_rerun_makes_no_requests(tmp_path) -> None:
    route = respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()
    calls_after_first = route.call_count

    async with _client() as client:
        await feed_census.FeedCensus(client, census_path, _SINCE).run()

    assert route.call_count == calls_after_first


@respx.mock
async def test_census_when_resumed_after_pause_then_duration_is_sum_of_active_intervals(tmp_path, monkeypatch) -> None:
    # Детермінований monotonic: між прогонами - розрив 1000..2000 (пауза 1000 c),
    # який не має потрапити в duration_s. Активні інтервали: 5 c + 3 c = 8 c.
    ticks = iter([100.0, 105.0, 2000.0, 2002.0, 2003.0, 9e9, 9e9])
    monkeypatch.setattr(feed_census, "monotonic", lambda: next(ticks))
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a")], offset="OFF2")),
            httpx.Response(500),
            httpx.Response(500),
            httpx.Response(500),
            httpx.Response(200, json=_page([_element("b")], offset="OFF3")),
            httpx.Response(200, json=_page([], offset="OFF4")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client(fast_retry=True) as client:
        with pytest.raises(ProzorroRequestError):
            await feed_census.FeedCensus(client, census_path, _SINCE).run()

    async with _client(fast_retry=True) as client:
        result = await feed_census.FeedCensus(client, census_path, _SINCE).run()

    # 1000 c паузи (1005 -> 2000) виключено; лишається (105-100) + (2003-2000) = 8
    assert result["duration_s"] == pytest.approx(8.0)


# ── Негативні ──────────────────────────────────────────────────────────────


@respx.mock
async def test_census_when_response_without_data_key_then_raises_schema_error(tmp_path) -> None:
    respx.get(_START_URL).mock(return_value=httpx.Response(200, json={"foo": 1}))
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        with pytest.raises(SchemaError):
            await feed_census.FeedCensus(client, census_path, _SINCE).run()


@respx.mock
async def test_census_when_response_is_html_200_then_raises_schema_error(tmp_path) -> None:
    respx.get(_START_URL).mock(
        return_value=httpx.Response(200, text="<html>WAF blocked</html>", headers={"content-type": "text/html"})
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        with pytest.raises(SchemaError):
            await feed_census.FeedCensus(client, census_path, _SINCE).run()


@respx.mock
async def test_census_when_first_page_empty_then_raises_schema_error(tmp_path) -> None:
    # Транзієнтна порожня відповідь edge-кешу на першому запиті не є кінцем стрічки
    respx.get(_START_URL).mock(return_value=httpx.Response(200, json=_page([], offset="OFF2")))
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        with pytest.raises(SchemaError):
            await feed_census.FeedCensus(client, census_path, _SINCE).run()
    assert not census_path.exists()


@respx.mock
async def test_census_when_nonempty_page_without_next_page_offset_then_raises_schema_error(tmp_path) -> None:
    respx.get(_START_URL).mock(return_value=httpx.Response(200, json={"data": [_element("a")], "next_page": {}}))
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        with pytest.raises(SchemaError):
            await feed_census.FeedCensus(client, census_path, _SINCE).run()


# ── Межа обходу за датою  ──────────────────────────────────────────────────


@respx.mock
async def test_census_when_last_element_older_than_since_then_walk_stops_after_full_page(tmp_path) -> None:
    since = date(2022, 1, 1)
    # Одна сторінка: межу перетнуто на елементі 'b', другого запиту не буде.
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json=_page(
                    [
                        _element("a", date_modified="2022-03-01T00:00:00+02:00"),
                        _element("b", date_modified="2021-12-20T00:00:00+02:00"),
                    ],
                    offset="OFF2",
                ),
            ),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        result = await feed_census.FeedCensus(client, census_path, since).run()

    assert sorted(pl.read_parquet(census_path)["id"].to_list()) == ["a", "b"]
    assert result["records"] == 2
    assert result["since"] == "2022-01-01"
    assert not (tmp_path / "feed_census.parts").exists()


@respx.mock
async def test_census_when_empty_data_reached_before_since_then_still_stops(tmp_path) -> None:
    since = date(2022, 1, 1)
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a", date_modified="2024-05-01T00:00:00+02:00")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client() as client:
        result = await feed_census.FeedCensus(client, census_path, since).run()

    assert pl.read_parquet(census_path)["id"].to_list() == ["a"]
    assert result["since"] == "2022-01-01"


@respx.mock
async def test_census_when_resumed_with_same_since_then_continues(tmp_path) -> None:
    since = date(2022, 1, 1)
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a", date_modified="2023-05-01T00:00:00+02:00")], offset="OFF2")),
            httpx.Response(500),
            httpx.Response(500),
            httpx.Response(500),
            httpx.Response(200, json=_page([_element("b", date_modified="2021-11-01T00:00:00+02:00")], offset="OFF3")),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client(fast_retry=True) as client:
        with pytest.raises(ProzorroRequestError):
            await feed_census.FeedCensus(client, census_path, since).run()

    async with _client(fast_retry=True) as client:
        result = await feed_census.FeedCensus(client, census_path, since).run()

    assert sorted(pl.read_parquet(census_path)["id"].to_list()) == ["a", "b"]
    assert result["since"] == "2022-01-01"


@respx.mock
async def test_census_when_resumed_from_checkpoint_without_since_then_compatible(tmp_path) -> None:
    census_path = tmp_path / "feed_census.parquet"
    ckpt = feed_census._checkpoint_path(census_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(
        json.dumps(
            {
                "next_offset": "OFF2",
                "pages_done": 1,
                "raw_elements": 1,
                "page_size": 1,
                "active_seconds": 1.0,
                "last_tender_code": "UA-2023-01-01-000001",
                "last_date_modified": "2023-01-01T00:00:00+02:00",
                "done": False,
                "ts": 1.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    parts = feed_census._parts_dir(census_path)
    parts.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [
            {
                "id": "a",
                "tender_code": "UA-2023-01-01-000001",
                "procurement_method_type": "reporting",
                "status": "complete",
                "date_modified": "2023-01-01T00:00:00+02:00",
            }
        ],
        schema=feed_census._SCHEMA,
    ).write_parquet(parts / "part_000001.parquet", compression="zstd")

    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("b", date_modified="2021-12-01T00:00:00+02:00")], offset="OFF3")),
        ]
    )

    async with _client() as client:
        result = await feed_census.FeedCensus(client, census_path, date(2022, 1, 1)).run()

    assert sorted(pl.read_parquet(census_path)["id"].to_list()) == ["a", "b"]
    assert result["since"] == "2022-01-01"


@respx.mock
async def test_census_when_since_changes_between_sessions_then_raises_schema_error(tmp_path) -> None:
    respx.get(_START_URL).mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a", date_modified="2023-05-01T00:00:00+02:00")], offset="OFF2")),
            httpx.Response(500),
            httpx.Response(500),
            httpx.Response(500),
        ]
    )
    census_path = tmp_path / "feed_census.parquet"

    async with _client(fast_retry=True) as client:
        with pytest.raises(ProzorroRequestError):
            await feed_census.FeedCensus(client, census_path, date(2022, 1, 1)).run()

    async with _client(fast_retry=True) as client:
        with pytest.raises(SchemaError):
            await feed_census.FeedCensus(client, census_path, date(2021, 1, 1)).run()

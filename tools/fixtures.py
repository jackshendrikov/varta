"""Фікстури для контрактних тестів: сирі відповіді API за стратифікованим планом."""

import argparse
import csv
import json
import random
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import httpx
from tools.fixture_privacy import FixtureSanitizer

csv.field_size_limit(10_000_000)

TENDERS_URL: Final[str] = "https://public-api.prozorro.gov.ua/api/2.5"
AUDIT_URL: Final[str] = "https://audit-api.prozorro.gov.ua/api/2.5"

KAGGLE_DIR: Final[str] = "data/raw/kaggle"
TENDERS_DIR: Final[str] = "tests/fixtures/tenders"
MONITORINGS_DIR: Final[str] = "tests/fixtures/monitorings"
MANIFEST_FILE: Final[str] = "tests/fixtures/MANIFEST.json"
TENDER_GLOB: Final[str] = "tenders_*.csv"

USER_AGENT: Final[str] = "varta-fixtures/1.0"
REQUEST_TIMEOUT: Final[float] = 30.0
DELAY_SECONDS: Final[float] = 0.2
MAX_RETRIES: Final[int] = 4
RETRY_STATUSES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})

SEED: Final[int] = 42
PER_CELL: Final[int] = 3
FUEL_QUOTA: Final[int] = 12
FUEL_PREFIX: Final[str] = "0913"
MONITORINGS_PER_STATUS: Final[int] = 2
MONITORING_PAGES: Final[int] = 3
MONITORING_CENSUS_PAGES: Final[int] = 400
MONITORING_PAGE_SIZE: Final[int] = 1000

REGIMES: Final[tuple[tuple[str, str, str], ...]] = (
    ("prewar", "2022-01-01", "2022-02-23"),
    ("decree169", "2022-02-28", "2022-10-18"),
    ("decree1178", "2022-10-19", "2025-12-31"),
)
BANDS: Final[tuple[tuple[str, float, float], ...]] = (
    ("under_50k", 0.0, 50_000.0),
    ("band_50k_100k", 50_000.0, 100_000.0),
    ("band_100k_200k", 100_000.0, 200_000.0),
    ("over_200k", 200_000.0, float("inf")),
)
METHODS: Final[tuple[str, ...]] = ("limited", "open")
REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "tender_id",
    "published_date",
    "procurement_method",
    "main_cpv_code",
    "tender_value",
    "currency",
)


def _classify_regime(published_date: str) -> str | None:
    """Визначає режим регулювання за датою публікації."""
    day = published_date[:10]
    return next((name for name, start, end in REGIMES if start <= day <= end), None)


def _classify_band(value: float) -> str:
    """Визначає ціновий інтервал."""
    return next((name for name, low, high in BANDS if low <= value < high), BANDS[-1][0])


def _iter_rows(directory: Path) -> Iterator[dict[str, str]]:
    """Читає таблиці процедур потоково, по одному рядку."""
    for file_path in sorted(directory.glob(TENDER_GLOB)):
        print(f"\t{file_path.name}")
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or ()
            missing = set(REQUIRED_COLUMNS) - set(fieldnames)
            if missing:
                print(f"\tнемає колонок: {sorted(missing)}", file=sys.stderr)
                return
            yield from reader


def _build_plan(directory: Path) -> tuple[list[dict[str, str]], int]:
    """Один потоковий прохід по датасету з відбором у стратифіковані комірки."""
    rng = random.Random(SEED)
    cells: dict[str, list[dict[str, str]]] = {
        f"{regime}|{method}|{band}": [] for regime, _, _ in REGIMES for method in METHODS for band, _, _ in BANDS
    }
    cells["fuel"] = []
    seen: dict[str, int] = dict.fromkeys(cells, 0)
    scanned = 0
    methods_set = set(METHODS)

    for row in _iter_rows(directory):
        scanned += 1
        currency = row.get("currency", "")
        if currency and currency != "UAH":
            continue

        regime = _classify_regime(row.get("published_date", ""))
        if regime is None:
            continue

        try:
            value = float(row.get("tender_value") or 0.0)
        except ValueError:
            continue

        method = row.get("procurement_method", "")
        cpv = row.get("main_cpv_code", "")
        item = {
            "tender_id": row["tender_id"],
            "regime": regime,
            "dataset_method": method,
            "dataset_value": f"{value:.2f}",
            "dataset_cpv": cpv,
            "dataset_published": row.get("published_date", "")[:10],
        }

        if cpv.startswith(FUEL_PREFIX):
            bucket = cells["fuel"]
            count = seen["fuel"] + 1
            seen["fuel"] = count
            if len(bucket) < FUEL_QUOTA:
                bucket.append({**item, "cell": "fuel"})
            else:
                pos = rng.randrange(count)
                if pos < FUEL_QUOTA:
                    bucket[pos] = {**item, "cell": "fuel"}

        if method not in methods_set:
            continue

        key = f"{regime}|{method}|{_classify_band(value)}"
        bucket = cells[key]
        count = seen[key] + 1
        seen[key] = count
        if len(bucket) < PER_CELL:
            bucket.append({**item, "cell": key})
        else:
            pos = rng.randrange(count)
            if pos < PER_CELL:
                bucket[pos] = {**item, "cell": key}

    return [item for bucket in cells.values() for item in bucket], scanned


def _request_json(client: httpx.Client, url: str, params: dict[str, Any] | None = None) -> Any:
    """Виконує запит із повторами на 429 і 5xx. Повертає None для 404."""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.get(url, params=params)
        except httpx.HTTPError:
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(2**attempt)
            continue

        status = response.status_code
        if status == 200:
            return response.json()
        if status == 404:
            return None
        if status in RETRY_STATUSES and attempt < MAX_RETRIES - 1:
            time.sleep(2**attempt)
            continue
        response.raise_for_status()

    return None


def _fetch_tenders(
    client: httpx.Client, plan: list[dict[str, str]], out_dir: Path, sanitizer: FixtureSanitizer
) -> list[dict[str, Any]]:
    """Завантажує процедури з плану й зберігає відповіді API після знеособлення."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    total = len(plan)

    for index, item in enumerate(plan, start=1):
        tender_id = item["tender_id"]
        payload = _request_json(client, f"{TENDERS_URL}/tenders/{tender_id}")
        found = payload is not None

        if found:
            data = sanitizer.sanitize_document(payload["data"])
            (out_dir / f"{tender_id}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            item = {**item, "method_type": data.get("procurementMethodType")}  # noqa: PLW2901

        records.append({**item, "found": found})
        print(f"[{index:>3}/{total}] {item['cell']:<28} {tender_id} {'ok' if found else '404'}")
        time.sleep(DELAY_SECONDS)

    return records


def _census_monitorings(client: httpx.Client) -> dict[str, int]:
    """Рахує розподіл статусів по всій стрічці моніторингів для чисел у документах."""
    params: dict[str, Any] = {"limit": MONITORING_PAGE_SIZE, "descending": 1, "opt_fields": "status"}
    counts: dict[str, int] = {}
    total = 0

    for page in range(MONITORING_CENSUS_PAGES):
        payload = _request_json(client, f"{AUDIT_URL}/monitorings", params)
        batch = payload.get("data", []) if payload else []
        if not batch:
            break

        for entry in batch:
            status = entry.get("status", "unknown")
            counts[status] = counts.get(status, 0) + 1
        total += len(batch)
        if page % 20 == 0:
            print(f"\tперепис: {total:,}")

        next_page = payload.get("next_page", {})
        if "offset" not in next_page:
            break
        params = {**params, "offset": next_page["offset"]}

    print(f"\tперепис завершено: {total:,}")
    return counts


def _fetch_monitorings(client: httpx.Client, out_dir: Path, sanitizer: FixtureSanitizer) -> list[str]:
    """Зберігає по кілька моніторингів на кожен наявний статус."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.json"):  # склад стрічки змінюється між прогонами
        stale.unlink()
    params: dict[str, Any] = {"limit": MONITORING_PAGE_SIZE, "descending": 1, "opt_fields": "tender_id,status"}
    taken: dict[str, int] = {}
    saved: list[str] = []

    for _ in range(MONITORING_PAGES):
        payload = _request_json(client, f"{AUDIT_URL}/monitorings", params)
        batch = payload.get("data", []) if payload else []
        if not batch:
            break

        for entry in batch:
            status = entry.get("status", "unknown")
            if taken.get(status, 0) >= MONITORINGS_PER_STATUS:
                continue

            data = _request_json(client, f"{AUDIT_URL}/monitorings/{entry['id']}")
            if data is None:
                continue

            name = f"{status}_{entry['id']}.json"
            document = sanitizer.sanitize_document(data["data"])
            (out_dir / name).write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
            count = taken.get(status, 0) + 1
            taken[status] = count
            saved.append(name)
            print(f"\tмоніторинг {status:<12} {entry['id']}")
            time.sleep(DELAY_SECONDS)

        next_page = payload.get("next_page", {})
        if "offset" not in next_page:
            break
        params = {**params, "offset": next_page["offset"]}

    return saved


def main() -> int:
    """Будує план, завантажує фікстури й записує маніфест."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-monitorings", action="store_true")
    parser.add_argument("--skip-census", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    kaggle_dir = root / KAGGLE_DIR

    if not any(kaggle_dir.glob(TENDER_GLOB)):
        print(f"У {KAGGLE_DIR} немає файлів {TENDER_GLOB}.", file=sys.stderr)
        return 1

    print("Стратифікований добір із датасету:")
    plan, scanned = _build_plan(kaggle_dir)
    print(f"\tпереглянуто {scanned:,} рядків, відібрано {len(plan)} процедур\n")

    headers = {"User-Agent": USER_AGENT}
    sanitizer = FixtureSanitizer()

    with httpx.Client(timeout=REQUEST_TIMEOUT, headers=headers) as client:
        records = _fetch_tenders(client, plan, root / TENDERS_DIR, sanitizer)
        monitorings = [] if args.skip_monitorings else _fetch_monitorings(client, root / MONITORINGS_DIR, sanitizer)
        census: dict[str, int] = {} if args.skip_census else _census_monitorings(client)

    missing = sum(1 for record in records if not record["found"])
    (root / MANIFEST_FILE).write_text(
        json.dumps(
            {
                "seed": SEED,
                "rows_scanned": scanned,
                "tenders_requested": len(records),
                "tenders_missing": missing,
                "monitorings": monitorings,
                "monitoring_census": census,
                "items": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nПроцедур збережено: {len(records) - missing}, недоступних: {missing}")
    print(f"Моніторингів: {len(monitorings)}")
    if census:
        print(f"Перепис моніторингів: {sum(census.values()):,}")
    print(f"Маніфест: {MANIFEST_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

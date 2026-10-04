import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import polars as pl

from varta.db._copy_schema import FACT_TENDER
from varta.services.etl._product_models import ProductSources, SourceArtifact
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.dimensions import DIMENSION_INPUTS

_ROOT = Path(__file__).resolve().parents[1]


def product_sources(directory: Path) -> ProductSources:
    """Створює синтетичний accepted-комплект із точними сумами та часовими межами."""
    source = directory / "accepted"
    source.mkdir(parents=True)
    days = [date(2023, 11, 1), date(2023, 11, 10), date(2023, 11, 20), date(2023, 12, 1)]
    supplier_ids = ["12345678", "12345678", "87654321", "12345678"]
    values = [6000000, 6000000, 8000000, 99000000]
    explanation = json.dumps(
        {
            "model_id": "synthetic_model",
            "explanation_space": "log_odds",
            "base_value": 0.0,
            "raw_score": 0.0,
            "output_link": "sigmoid",
            "contributions": {"amount": {"value": 1.0, "contribution": 0.0, "observed": True}},
        }
    )
    rows = []
    for i, day in enumerate(days):
        row = dict.fromkeys(FACT_TENDER.columns)
        row.update(
            {
                "tender_id": f"{i + 1:032x}",
                "tender_code": f"SYNTHETIC-{i + 1}",
                "year": day.year,
                "regime_date": day,
                "procurement_method_type": "reporting",
                "segment": "A",
                "cpv2": "09",
                "cpv4": "0913",
                "cpv5": "09130",
                "category": "goods",
                "buyer_id": "11111111",
                "buyer_name": "Синтетичний замовник",
                "supplier_id_hash": supplier_ids[i],
                "tender_value": Decimal(values[i]) / 100,
                "award_value": Decimal(values[i]) / 100,
                "currency": "UAH",
                "disclosure": "mandatory",
                "enriched": True,
                "score_final": 0.5 if i < 3 else None,
                "indicators": explanation if i < 3 else "{}",
                "supplier_name_masked": False,
            }
        )
        rows.append(row)
    types = {
        "int2": pl.Int64,
        "bool": pl.Boolean,
        "numeric": pl.Decimal(18, 2),
        "date": pl.Date,
        "timestamptz": pl.Datetime("us", "UTC"),
    }
    schema = {name: types.get(FACT_TENDER.type_overrides.get(name, "text"), pl.String) for name in FACT_TENDER.columns}
    schema["score_final"] = pl.Float64
    schema["supplier_name_masked"] = pl.Boolean
    mart = pl.DataFrame(rows, schema=schema)
    mart.write_parquet(source / "mart.parquet")
    silver = pl.DataFrame(
        {
            "id": [r["tender_id"] for r in rows],
            "buyer_id": ["11111111"] * 4,
            "supplier_id": supplier_ids,
            "supplier_ids": [[s] for s in supplier_ids],
            "regime_date": days,
            "category": ["goods"] * 4,
            "cpv5": ["09130"] * 4,
            "currency": ["UAH"] * 4,
            "tender_value_kop": values,
            "award_value_kop": values,
            "disclosure": ["mandatory"] * 4,
            "contract_date_signed": pl.Series([None] * 4, dtype=pl.Date),
        }
    )
    silver.write_parquet(source / "silver.parquet")
    pl.DataFrame({"tender_id": [r["tender_id"] for r in rows], "amount": [1.0, 1.0, None, 1.0]}).write_parquet(
        source / "features.parquet"
    )
    pl.DataFrame(
        {
            "monitoring_id": ["monitoring-before", "monitoring-later"],
            "tender_id": [rows[0]["tender_id"]] * 2,
            "status": ["completed", "active"],
            "violation_occurred": [False, True],
            "violation_types": [[], ["synthetic"]],
            "conclusion_published_at": [datetime(2023, 10, 30, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC)],
            "api_date_modified": pl.Series([None] * 2, dtype=pl.Datetime("us", "UTC")),
            "api_observed_at": pl.Series([None] * 2, dtype=pl.Datetime("us", "UTC")),
            "exclusion_reason": pl.Series([None] * 2, dtype=pl.String),
        }
    ).write_parquet(source / "monitorings.parquet")
    (source / "model.json").write_text(
        json.dumps(
            {
                "model_id": "synthetic_model",
                "feature_names": ["amount"],
                "training_window": {"start": "2022-10-19", "end": "2024-12-31"},
            }
        )
    )
    (source / "vocabulary.json").write_text("{}")
    (source / "manifest.json").write_text("{}")
    (source / "snapshot.json").write_text("{}")
    paths = {name: source / f"{name}.parquet" for name in ("silver", "mart", "features", "monitorings")}
    paths.update(
        model=source / "model.json",
        vocabulary=source / "vocabulary.json",
        accepted_manifest=source / "manifest.json",
        snapshot_manifest=source / "snapshot.json",
    )
    for name, filename in {
        **DIMENSION_INPUTS,
        "thresholds": "thresholds.csv",
        "validation": "edrpou_validation.csv",
        "placeholders": "edrpou_placeholders.csv",
    }.items():
        paths[name] = _ROOT / "data/external" / filename
    return refresh_sources(
        ProductSources(
            artifacts={name: SourceArtifact(path=path, sha256=file_sha256(path)) for name, path in paths.items()}
        )
    )


def refresh_sources(sources: ProductSources) -> ProductSources:
    """Фіксує нове синтетичне приймання після зміни контрольних даних."""
    paths = {name: artifact.path for name, artifact in sources.artifacts.items()}
    model = json.loads(paths["model"].read_text(encoding="utf-8"))
    model["input_sha256"] = {
        key: file_sha256(paths[name])
        for name, key in (("silver", "silver"), ("features", "indicators"), ("monitorings", "audit_history_details"))
    }
    model["category_vocabulary_sha256"] = file_sha256(paths["vocabulary"])
    paths["model"].write_text(json.dumps(model), encoding="utf-8")
    mapping = {
        "silver": "silver_tenders",
        "mart": "mart_tender_parquet",
        "features": "indicators_v3_parquet",
        "monitorings": "audit_history_details",
        "model": "scorer_artifact",
        "vocabulary": "category_vocabulary_v3",
    }
    paths["accepted_manifest"].write_text(
        json.dumps(
            {
                "accepted": True,
                "offenders": [],
                "data_nodes": {
                    key: {"path": str(paths[name]), "sha256": file_sha256(paths[name])} for name, key in mapping.items()
                },
            }
        ),
        encoding="utf-8",
    )
    paths["snapshot_manifest"].write_text(
        json.dumps(
            {
                "identity": {
                    "inputs": {
                        "external/thresholds.csv": file_sha256(paths["thresholds"]),
                        "external/edrpou_validation.csv": file_sha256(paths["validation"]),
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return ProductSources(
        artifacts={name: SourceArtifact(path=path, sha256=file_sha256(path)) for name, path in paths.items()}
    )


def replace_source(sources: ProductSources, name: str, frame: pl.DataFrame) -> ProductSources:
    path = sources.artifacts[name].path
    frame.write_parquet(path)
    return refresh_sources(sources)

import hashlib
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from varta.cli.main import app

_N = 300
_LARGE = 2400
_COMMAND = ("analysis", "top-k-acceptance")
_DATASET_ID = "d" * 64
_STRATIFICATION = {"support_amount_min": "10000.00", "support_amount_max": "150000.00", "band_a_edge_bp": 100}
_MODEL = {"support": {"min_value_kop": 1_000_000, "max_value_kop": 15_000_000}}


def _ids(n: int) -> list[str]:
    return [f"UA-{i:06d}" for i in range(n)]


def _publish(bundle: Path) -> None:
    """Пише копію моделі й manifest набору так, як їх лишає продуктова збірка."""
    model = bundle / "model.json"
    model.write_text(json.dumps(_MODEL), encoding="utf-8")
    manifest = {
        "dataset_id": _DATASET_ID,
        "model_sha256": _sha(model),
        "stratification": _STRATIFICATION,
        "files": {"fact_tender": {"sha256": _sha(bundle / "fact_tender.parquet"), "rows": 1}},
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _bundle(root: Path, n: int = _N, *, neutral: bool = False) -> Path:
    """Готує продуктовий набір із балом у Decimal, як у вітрині.

    Нейтральний набір: суми, замовники й календар не пов'язані з порядком бала, тож усі критерії продуктового
    топу проходять; ненейтральний - сума зростає разом із номером рядка, і ранговий зв'язок бала з сумою провалюється.
    """
    bundle = root / "data" / "products" / "dataset-1"
    bundle.mkdir(parents=True)
    explanation = json.dumps({"raw_score": 0.5, "contributions": {"log_amount": {"contribution": 0.01}}})
    pl.DataFrame(
        {
            "tender_id": _ids(n),
            "score_final": [Decimal(n - i) / Decimal(10_000) for i in range(n)],
            "stratum": ["competitive:50k-200k"] * n,
            "stratum_percentile": [(n - 1 - i) / (n - 1) for i in range(n)],
            "regime_date": [date(2025, i % 12 + 1, 10) for i in range(n)],
            "tender_value": [Decimal(60_000 + ((i * 7919) % 50_000 if neutral else i)) for i in range(n)],
            "currency": ["UAH"] * n,
            "disclosure": ["mandatory"] * n,
            "buyer_id": [f"{i if neutral else i % 90:08d}" for i in range(n)],
            "enriched": [i % 3 == 0 for i in range(n)],
            "score_unavailable_reason": [None] * n,
            "buyer_rank": [1 if neutral else i // 90 + 1 for i in range(n)],
            "indicators": [explanation] * n,
        },
        schema_overrides={
            "score_final": pl.Decimal(10, 9),
            "tender_value": pl.Decimal(18, 2),
            "score_unavailable_reason": pl.String,
        },
    ).write_parquet(bundle / "fact_tender.parquet")
    _publish(bundle)
    return bundle


def _gold(root: Path) -> Path:
    return root / "data" / "gold" / "support_v2"


def _write_diagnostics(path: Path, n: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "tender_id": _ids(n),
            "audit_no_prior_audit": [i % 2 for i in range(n)],
            "audit_history_365d_censored": [i % 2 for i in range(n)],
        },
        schema={"tender_id": pl.String, "audit_no_prior_audit": pl.Int8, "audit_history_365d_censored": pl.Int8},
    ).write_parquet(path)
    return path


def _write_replicas(path: Path, n: int, *, replicates: int = 2, reversed_scores: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    scores = [float(i if reversed_scores else -i) for i in range(n)]
    pl.DataFrame(
        {
            "replicate_id": [replicate for replicate in range(1, replicates + 1) for _ in range(n)],
            "tender_id": _ids(n) * replicates,
            "score": scores * replicates,
        },
        schema={"replicate_id": pl.Int32, "tender_id": pl.String, "score": pl.Float64},
    ).write_parquet(path)
    return path


def _support_gold(root: Path, n: int, *, replicates: int = 2, reversed_scores: bool = False) -> tuple[Path, Path]:
    """Входи приймання там, куди їх пише score-support."""
    gold = _gold(root)
    diagnostics = _write_diagnostics(gold / "support_diagnostics.parquet", n)
    replicas = _write_replicas(
        gold / "support_replicas.parquet", n, replicates=replicates, reversed_scores=reversed_scores
    )
    return diagnostics, replicas


def _payload(root: Path) -> dict[str, object]:
    path = root / "reports" / "metrics" / "top_k_acceptance.json"
    loaded: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_top_k_acceptance_when_defaults_then_inputs_read_from_support_gold_and_hashed(cli_home: Path) -> None:
    # Arrange
    bundle = _bundle(cli_home, _LARGE, neutral=True)
    diagnostics, replicas = _support_gold(cli_home, _LARGE)

    # Act
    result = CliRunner().invoke(app, [*_COMMAND, str(bundle), "--support-amount-max", "200000.00"])

    # Assert
    assert result.exit_code == 0, result.output
    payload = _payload(cli_home)
    params, inputs, summary = payload["params"], payload["inputs"], payload["summary"]
    assert isinstance(params, dict) and isinstance(inputs, dict) and isinstance(summary, dict)
    assert summary["status"] == "pass"
    assert summary["primary_list"] == "product"
    assert summary["percentile_basis"] == "product_column"
    assert inputs["fact_tender"] == _sha(bundle / "fact_tender.parquet")
    assert inputs["audit_flags"] == _sha(diagnostics)
    assert inputs["replicas"] == _sha(replicas)
    assert params["replicas"] == str(replicas)
    assert params["audit_flags_source"] == "audit_flags"
    assert params["dataset_id"] == _DATASET_ID
    assert params["stratification"] == _STRATIFICATION
    assert params["per_buyer"] == 3
    assert params["support_max_kop"] == 20_000_000
    assert params["amount_features_found"] == ["log_amount"]
    assert params["model_artifact_sha256"] is None
    assert payload["input_rows"] == _LARGE


@pytest.mark.parametrize(
    ("n", "neutral", "status", "exit_code"),
    [(_LARGE, True, "pass", 0), (_N, False, "fail", 1), (_N, True, "incomplete", 2)],
)
def test_top_k_acceptance_when_summary_status_then_exit_code_follows_it_and_json_written(
    cli_home: Path, n: int, neutral: bool, status: str, exit_code: int
) -> None:
    # Arrange: сума, що росте з номером рядка, провалює ранговий зв'язок; топ-1000 із 300 лишає збагачення необчисленим
    bundle = _bundle(cli_home, n, neutral=neutral)
    _support_gold(cli_home, n)

    # Act
    result = CliRunner().invoke(app, [*_COMMAND, str(bundle)])

    # Assert
    assert result.exit_code == exit_code, result.output
    summary = _payload(cli_home)["summary"]
    assert isinstance(summary, dict)
    assert summary["status"] == status


_STRATUM_SCOPE = "stratum=competitive:50k-200k"


@pytest.mark.parametrize(
    ("replicates", "reversed_scores", "disclosed_list", "paths", "printed", "status", "exit_code"),
    [
        (
            2,
            True,
            "failed",
            [f"{scope}/top1000/product/bootstrap_jaccard" for scope in ("overall", _STRATUM_SCOPE)],
            "розкриті обмеження: pass 16, fail 2, not_computed 0, reported 2",
            "pass",
            0,
        ),
        (
            0,
            False,
            "not_computed",
            [f"{scope}/top{k}/product/bootstrap_jaccard" for scope in ("overall", _STRATUM_SCOPE) for k in (100, 1000)],
            "розкриті обмеження: pass 16, fail 0, not_computed 4, reported 0; неповно через необчислені розкриті",
            "incomplete",
            2,
        ),
    ],
)
def test_top_k_acceptance_when_only_disclosed_stability_fails_or_missing_then_status_follows_and_disclosed_reported(
    cli_home: Path,
    replicates: int,
    reversed_scores: bool,
    disclosed_list: str,
    paths: list[str],
    printed: str,
    status: str,
    exit_code: int,
) -> None:
    # Arrange: обернені репліки провалюють стійкість топ-1000, без реплік вона не обчислюється для жодного K
    bundle = _bundle(cli_home, _LARGE, neutral=True)
    _support_gold(cli_home, _LARGE, replicates=replicates, reversed_scores=reversed_scores)

    # Act
    result = CliRunner().invoke(app, [*_COMMAND, str(bundle)])

    # Assert: розкритий провал підсумку не змінює, а необчислене розкрите обмеження дає неповний підсумок і код 2
    assert result.exit_code == exit_code, result.output
    assert printed in result.output
    summary = _payload(cli_home)["summary"]
    assert isinstance(summary, dict)
    assert summary["status"] == status
    assert summary["disclosed"][disclosed_list] == paths


def test_top_k_acceptance_when_model_artifact_and_flags_given_then_options_win_and_model_hash_recorded(
    cli_home: Path,
) -> None:
    # Arrange: сума зростає з номером рядка, тож ранговий зв'язок бала із сумою провалює приймання
    bundle = _bundle(cli_home)
    _support_gold(cli_home, _N)
    # Та сама модель, що опублікована в наборі, але окремим файлом із models/
    artifact = cli_home / "model.json"
    artifact.write_bytes((bundle / "model.json").read_bytes())
    flags = _write_diagnostics(cli_home / "flags.parquet", _N)
    command = [*_COMMAND, str(bundle), "--model-artifact", str(artifact), "--audit-flags", str(flags)]

    # Act
    result = CliRunner().invoke(app, [*command, "--support-amount-min", "60000"])

    # Assert
    assert result.exit_code == 1, result.output
    payload = _payload(cli_home)
    params, inputs, summary = payload["params"], payload["inputs"], payload["summary"]
    assert isinstance(params, dict) and isinstance(inputs, dict) and isinstance(summary, dict)
    assert summary["status"] == "fail"
    assert "overall/population/spearman_abs_score_log_amount" in summary["failed"]
    assert params["support_min_kop"] == 6_000_000
    assert params["support_max_kop"] == 15_000_000
    assert params["audit_flags_source"] == "audit_flags"
    assert params["model_artifact_sha256"] == _sha(artifact)
    assert inputs["model_artifact"] == _sha(artifact)
    assert inputs["audit_flags"] == _sha(flags)


def _tamper(bundle: Path, target: str) -> Path | None:
    """Порушує зв'язок із публікацією: інша модель, змінений fact_tender або відсутній manifest."""
    if target == "model":
        other = bundle.parent / "other_model.json"
        other.write_text(json.dumps({"support": {"min_value_kop": 1, "max_value_kop": 2}}), encoding="utf-8")
        return other
    if target == "fact_tender":
        frame = pl.read_parquet(bundle / "fact_tender.parquet")
        frame.with_columns(pl.col("enriched").not_()).write_parquet(bundle / "fact_tender.parquet")
    else:
        (bundle / "manifest.json").unlink()
    return bundle / "model.json"


@pytest.mark.parametrize(
    ("target", "message"), [("model", "model-artifact"), ("fact_tender", "fact_tender"), ("manifest", "manifest.json")]
)
def test_top_k_acceptance_when_not_bound_to_published_set_then_exit_1_without_json(
    cli_home: Path, target: str, message: str
) -> None:
    # Arrange
    bundle = _bundle(cli_home)
    _support_gold(cli_home, _N)
    artifact = _tamper(bundle, target)

    # Act
    result = CliRunner().invoke(app, [*_COMMAND, str(bundle), "--model-artifact", str(artifact)])

    # Assert
    assert result.exit_code == 1
    assert message in result.output
    assert not (cli_home / "reports" / "metrics" / "top_k_acceptance.json").exists()


@pytest.mark.parametrize("absent", ["support_diagnostics.parquet", "support_replicas.parquet"])
def test_top_k_acceptance_when_default_input_absent_then_exit_1_naming_score_support_and_nothing_written(
    cli_home: Path, absent: str
) -> None:
    # Arrange
    bundle = _bundle(cli_home)
    _support_gold(cli_home, _N)
    (_gold(cli_home) / absent).unlink()

    # Act
    result = CliRunner().invoke(app, [*_COMMAND, str(bundle)])

    # Assert
    assert result.exit_code == 1
    assert absent in result.output
    assert "score-support" in result.output
    assert not (cli_home / "reports" / "metrics" / "top_k_acceptance.json").exists()


def test_top_k_acceptance_when_per_buyer_and_rank_column_given_then_product_list_uses_them(cli_home: Path) -> None:
    # Arrange
    bundle = _bundle(cli_home)
    _support_gold(cli_home, _N)

    # Act
    result = CliRunner().invoke(app, [*_COMMAND, str(bundle), "--per-buyer", "1", "--buyer-rank-column", "buyer_rank"])
    missing = CliRunner().invoke(app, [*_COMMAND, str(bundle), "--buyer-rank-column", "absent_rank"])

    # Assert
    payload = _payload(cli_home)
    params, scopes = payload["params"], payload["scopes"]
    assert isinstance(params, dict) and isinstance(scopes, list)
    assert result.exit_code == 1, result.output
    assert params["buyer_display_cap"] == 1
    assert params["per_buyer"] == 1
    assert params["buyer_rank_column"] == "buyer_rank"
    product = next(top for top in scopes[0]["tops"] if top["list"] == "product" and top["k"] == 100)
    assert product["deduplication"] == "product_buyer_rank"
    assert product["gating"] is True
    assert product["size"] == 90
    assert missing.exit_code == 1
    assert "absent_rank" in missing.output


def test_top_k_acceptance_when_support_bound_finer_than_kopiyka_then_exits_without_writing(cli_home: Path) -> None:
    # Arrange
    bundle = _bundle(cli_home)
    _support_gold(cli_home, _N)

    # Act
    result = CliRunner().invoke(app, [*_COMMAND, str(bundle), "--support-amount-min", "1.001"])

    # Assert
    assert result.exit_code != 0
    assert not (cli_home / "reports" / "metrics" / "top_k_acceptance.json").exists()

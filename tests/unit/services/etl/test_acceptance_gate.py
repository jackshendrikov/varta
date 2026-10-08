import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from varta.core.exceptions import PipelineError
from varta.services.etl._product_strata import Stratification
from varta.services.etl.acceptance_gate import AcceptanceExpectation, check_acceptance, decide_refresh_gate

_MODEL = "a" * 64
_DATASET = "b" * 64
_STRATA = Stratification(support_amount_min=Decimal("50000"), support_amount_max=Decimal("1000000"))
_EXPECTED = AcceptanceExpectation(model_sha256=_MODEL, dataset_id=_DATASET, stratification=_STRATA, per_buyer=3)


def _params(**overrides: Any) -> dict[str, Any]:
    base = {
        "model_artifact_sha256": _MODEL,
        "dataset_id": _DATASET,
        "stratification": _STRATA.model_dump(mode="json"),
        "per_buyer": 3,
    }
    return {**base, **overrides}


def _write(path: Path, *, status: object = "pass", drop: tuple[str, ...] = (), **overrides: Any) -> Path:
    params = {key: value for key, value in _params(**overrides).items() if key not in drop}
    path.write_text(json.dumps({"summary": {"status": status}, "params": params}))
    return path


def test_check_when_report_matches_every_bound_field_then_accepted(tmp_path: Path) -> None:
    result = check_acceptance(_write(tmp_path / "r.json"), _EXPECTED)

    assert result.accepted and result.reason is None
    assert (result.report_status, result.report_model_sha256, result.report_dataset_id) == ("pass", _MODEL, _DATASET)


def test_check_when_stratification_written_with_other_decimal_scale_then_still_accepted(tmp_path: Path) -> None:
    strata = {**_STRATA.model_dump(mode="json"), "support_amount_min": "50000.00", "support_amount_max": "1000000.0"}

    assert check_acceptance(_write(tmp_path / "r.json", stratification=strata), _EXPECTED).accepted


def test_check_when_report_missing_then_not_accepted_with_reason(tmp_path: Path) -> None:
    result = check_acceptance(tmp_path / "absent.json", _EXPECTED)

    assert not result.accepted and result.report_status is None
    assert "не знайдено" in (result.reason or "")


@pytest.mark.parametrize("status", ["fail", "incomplete", "PASS", "", None, 1])
def test_check_when_status_is_not_exactly_pass_then_not_accepted(tmp_path: Path, status: object) -> None:
    result = check_acceptance(_write(tmp_path / "r.json", status=status), _EXPECTED)

    assert not result.accepted
    assert "pass" in (result.reason or "")


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"model_artifact_sha256": "c" * 64}, "params.model_artifact_sha256"),
        ({"dataset_id": "other_population"}, "params.dataset_id"),
        ({"per_buyer": 10}, "params.per_buyer"),
        (
            {"stratification": {**_STRATA.model_dump(mode="json"), "support_amount_min": "60000"}},
            "params.stratification",
        ),
    ],
)
def test_check_when_one_bound_field_differs_then_not_accepted_naming_it(
    tmp_path: Path, overrides: dict[str, Any], field: str
) -> None:
    result = check_acceptance(_write(tmp_path / "r.json", **overrides), _EXPECTED)

    assert not result.accepted
    assert field in (result.reason or "")


def test_check_when_report_is_for_other_population_and_parameters_then_all_mismatches_named(tmp_path: Path) -> None:
    path = _write(tmp_path / "r.json", dataset_id="other_population", per_buyer=10)

    result = check_acceptance(path, _EXPECTED)

    assert not result.accepted
    assert "params.dataset_id" in (result.reason or "") and "params.per_buyer" in (result.reason or "")


@pytest.mark.parametrize("field", ["model_artifact_sha256", "dataset_id", "stratification", "per_buyer"])
def test_check_when_bound_field_absent_then_not_accepted_naming_the_missing_field(tmp_path: Path, field: str) -> None:
    result = check_acceptance(_write(tmp_path / "r.json", drop=(field,)), _EXPECTED)

    assert not result.accepted
    assert f"params.{field}" in (result.reason or "") and "немає" in (result.reason or "")


@pytest.mark.parametrize(
    "overrides",
    [{"per_buyer": True}, {"per_buyer": "3"}, {"dataset_id": 7}, {"stratification": "x"}, {"stratification": {"a": 1}}],
)
def test_check_when_bound_field_has_wrong_type_then_not_accepted(tmp_path: Path, overrides: dict[str, Any]) -> None:
    assert not check_acceptance(_write(tmp_path / "r.json", **overrides), _EXPECTED).accepted


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", "{}", '{"summary": [], "params": {}}', '{"summary": {"status": "pass"}, "params": {}}'],
)
def test_check_when_report_malformed_then_not_accepted_not_crashed(tmp_path: Path, content: str) -> None:
    path = tmp_path / "r.json"
    path.write_text(content)

    result = check_acceptance(path, _EXPECTED)

    assert not result.accepted and result.reason


def test_gate_when_accepted_then_record_not_bypassed_and_no_warning(tmp_path: Path) -> None:
    check = check_acceptance(_write(tmp_path / "r.json"), _EXPECTED)

    record, lines = decide_refresh_gate(check, allow_unaccepted=False, dry_run=False)

    assert record is not None and record["bypassed"] is False and record["report_status"] == "pass"
    assert record["report_dataset_id"] == _DATASET
    assert not any("УВАГА" in line for line in lines)


def test_gate_when_not_accepted_and_no_override_then_refused(tmp_path: Path) -> None:
    check = check_acceptance(_write(tmp_path / "r.json", status="fail"), _EXPECTED)

    with pytest.raises(PipelineError, match="--allow-unaccepted"):
        decide_refresh_gate(check, allow_unaccepted=False, dry_run=False)


def test_gate_when_other_population_report_and_no_override_then_refused(tmp_path: Path) -> None:
    check = check_acceptance(_write(tmp_path / "r.json", dataset_id="other_population"), _EXPECTED)

    with pytest.raises(PipelineError, match="params.dataset_id"):
        decide_refresh_gate(check, allow_unaccepted=False, dry_run=False)


def test_gate_when_override_then_prominent_warning_and_bypass_recorded(tmp_path: Path) -> None:
    check = check_acceptance(tmp_path / "absent.json", _EXPECTED)

    record, lines = decide_refresh_gate(check, allow_unaccepted=True, dry_run=False)

    assert record is not None and record["bypassed"] is True and record["reason"]
    assert any("ОБХІД" in line for line in lines)


def test_gate_when_dry_run_and_not_accepted_then_only_reports(tmp_path: Path) -> None:
    check = check_acceptance(_write(tmp_path / "r.json", status="incomplete"), _EXPECTED)

    record, lines = decide_refresh_gate(check, allow_unaccepted=False, dry_run=True)

    assert record is None
    assert any("УВАГА" in line for line in lines)

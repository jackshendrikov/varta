from collections.abc import Iterable, Mapping, Sequence
from statistics import median, quantiles
from typing import Any, Final

from varta.core.exceptions import SchemaError

from ._models import RobustScalerParams

__all__ = ["apply_robust_scaler", "fit_robust_scaler", "robust_scaler_from_dict", "robust_scaler_to_dict"]

_SCALER_KEYS: Final[frozenset[str]] = frozenset(
    {"centers", "feature_names", "n_fit_rows", "n_observed", "scales", "version"}
)
_MIN_QUANTILE_POINTS: Final[int] = 2


def _center_scale(values: list[float]) -> tuple[float, float]:
    """Обчислює медіану (центр) та міжквартильний розмах IQR (масштаб) ознаки.

    У разі виродженого або нульового розмаху повертає масштаб 1.0 (лише центрування).
    Для порожнього списку значень повертає нейтральні параметри (0.0, 1.0).
    """
    if not values:
        return 0.0, 1.0

    center = float(median(values))
    if len(values) < _MIN_QUANTILE_POINTS:
        return center, 1.0

    q25, _, q75 = quantiles(values, n=4, method="inclusive")
    scale = q75 - q25
    return center, scale if scale > 0.0 else 1.0


def fit_robust_scaler(
    rows: Iterable[Mapping[str, float | None]], feature_names: Sequence[str], *, version: str
) -> RobustScalerParams:
    """Підбирає параметри робастного масштабування (медіана та IQR) для вказаних ознак.

    Ігнорує значення None при оцінці розподілу кожної окремої ознаки та фіксує
    фактичну кількість валідних спостережень у `n_observed`.
    """
    names = tuple(feature_names)
    collected: dict[str, list[float]] = {name: [] for name in names}
    n_fit_rows = 0

    for row in rows:
        n_fit_rows += 1
        for name in names:
            value = row.get(name)
            if value is not None:
                collected[name].append(float(value))

    centers: dict[str, float] = {}
    scales: dict[str, float] = {}
    n_observed: dict[str, int] = {}

    for name in names:
        centers[name], scales[name] = _center_scale(collected[name])
        n_observed[name] = len(collected[name])

    return RobustScalerParams(
        version=version,
        feature_names=names,
        centers=centers,
        scales=scales,
        n_observed=n_observed,
        n_fit_rows=n_fit_rows,
    )


def apply_robust_scaler(row: Mapping[str, float | None], params: RobustScalerParams) -> dict[str, float | None]:
    """Застосовує параметри скейлера до рядка: повертає нормалізовані значення або None для пропусків."""
    scaled: dict[str, float | None] = {}
    for name in params.feature_names:
        value = row.get(name)
        scaled[name] = None if value is None else (float(value) - params.centers[name]) / params.scales[name]
    return scaled


def robust_scaler_to_dict(params: RobustScalerParams) -> dict[str, Any]:
    """Серіалізує параметри скейлера у відсортований словник, безпечний для збереження в JSON."""
    return {
        "centers": {name: params.centers[name] for name in sorted(params.centers)},
        "feature_names": list(params.feature_names),
        "n_fit_rows": params.n_fit_rows,
        "n_observed": {name: params.n_observed[name] for name in sorted(params.n_observed)},
        "scales": {name: params.scales[name] for name in sorted(params.scales)},
        "version": params.version,
    }


def robust_scaler_from_dict(data: Mapping[str, Any]) -> RobustScalerParams:
    """Десеріалізує параметри скейлера зі словника з валідацією наявності всіх обов'язкових полів."""
    missing_keys = sorted(_SCALER_KEYS - data.keys())
    if missing_keys:
        raise SchemaError(f"features: у параметрах скейлера бракує ключів: {', '.join(missing_keys)}")

    names = tuple(str(name) for name in data["feature_names"])
    centers = {str(name): float(val) for name, val in data["centers"].items()}
    scales = {str(name): float(val) for name, val in data["scales"].items()}
    n_observed = {str(name): int(val) for name, val in data["n_observed"].items()}

    valid_names = centers.keys() & scales.keys() & n_observed.keys()
    incomplete = [name for name in names if name not in valid_names]
    if incomplete:
        raise SchemaError(f"features: ознаки без центру, масштабу або лічильника: {', '.join(incomplete)}")

    return RobustScalerParams(
        version=str(data["version"]),
        feature_names=names,
        centers=centers,
        scales=scales,
        n_observed=n_observed,
        n_fit_rows=int(data["n_fit_rows"]),
    )

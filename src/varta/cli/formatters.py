from varta.domain.indicators.bunching import BunchingReport, DensityCell
from varta.services.analysis.external_validity import ExternalValidityReport
from varta.services.analysis.injection import InjectionArtifact
from varta.services.analysis.manual_review import ManualReviewReport


def bunching_exclusion_summary(report: BunchingReport) -> str:
    """Формує рядок виключень із виміряними частками для підсумку."""
    return ", ".join(f"{item.reason} {item.n_rows} ({item.share * 100:.2f} %)" for item in report.exclusions)


def bunching_density_ratio(cell: DensityCell) -> str | None:
    """Обчислює відношення щільностей із довірчим інтервалом або повертає None, якщо смуга порожня."""
    interval = cell.confidence_interval
    if cell.density_ratio is None or interval is None:
        return None
    return f"{cell.density_ratio:.3f} [{interval[0]:.3f}; {interval[1]:.3f}]"


def bunching_headline(report: BunchingReport) -> str:
    """Генерує підсумок для найнаповненішої клітинки та максимального відношення серед пулованих контролів."""
    ratios = [item.density_ratio for item in report.controls if item.year is None and item.density_ratio is not None]
    control = f"{max(ratios):.2f}" if ratios else "—"

    scored = [(cell, text) for cell in report.salient if (text := bunching_density_ratio(cell)) is not None]
    if not scored:
        return f"жодна смуга не має спостережень з обох боків порога; максимум на контрольних значеннях {control}."

    cell, text = max(scored, key=lambda item: item[0].n_below + item[0].n_above)
    bound_suffix = " (нижня оцінка)" if cell.lower_bound_estimate else ""
    return (
        f"поріг {cell.threshold_kop // 100} грн, {cell.year}: нижче {cell.n_below}, вище {cell.n_above}, "
        f"відношення {text}{bound_suffix}; максимум на контрольних значеннях {control}."
    )


def external_validity_lift_summary(report: ExternalValidityReport) -> str:
    """Повертає ліфт верхнього біна з бутстреп-інтервалом або позначку 'н/д'."""
    if report.top_bin_lift is None:
        return "н/д (у міченій підмножині немає addressed або верхній бін без мічених рядків)"
    interval = report.top_bin_lift_ci
    if interval is None:
        return f"{report.top_bin_lift:.2f} (без інтервалу)"
    return f"{report.top_bin_lift:.2f} [{interval['low']:.2f}; {interval['high']:.2f}]"


def manual_review_lift_summary(report: ManualReviewReport) -> str:
    """Форматує діапазон меж ліфта ручної розмітки."""
    lower = "н/д" if report.lift_lower is None else f"{report.lift_lower:.2f}"
    upper = "н/д" if report.lift_upper is None else f"{report.lift_upper:.2f}"
    return f"{lower}-{upper}"


def manual_review_reliability_summary(report: ManualReviewReport) -> str:
    """Перевіряє надійність оцінок на основі частки недостатньої інформації в обох групах."""
    unreliable = [
        name for name, reliable in (("топ", report.reliable), ("контроль", report.control_reliable)) if not reliable
    ]
    if not unreliable:
        return "надійно в обох групах"
    return f"ненадійно ({', '.join(unreliable)}: insufficient_info > поріг)"


def injection_summary(artifact: InjectionArtifact) -> str:
    """Формує підсумок крайніх точок повноти для кожної кривої синтетичних ін'єкцій."""
    return "; ".join(
        f"{curve.pattern} {curve.points[0].recall_mean:.2f} -> {curve.points[-1].recall_mean:.2f} "
        f"({curve.points[0].intensity:g} -> {curve.points[-1].intensity:g} {curve.intensity_unit})"
        for curve in artifact.curves
        if curve.points
    )

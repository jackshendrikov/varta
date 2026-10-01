from collections.abc import Sequence

from varta.services.analysis.population._types import UNIT_ITEM, Estimate, PopulationReport


def render_markdown(report: PopulationReport) -> str:
    """Генерує Markdown-звіт популяційних оцінок на верифікаційній вибірці."""
    design = report.design
    lines = [
        "# Популяційні оцінки на верифікаційній вибірці",
        "",
        f"- Каркас: {design.frame_population} процедур, {design.strata} страт, "
        f"мінімум {design.min_stratum_n} спостережень на страту",
        f"- Вибірка: {design.sample_procedures} процедур, {design.sample_items} позицій",
        f"- Оцінка: p̂ = Σ Wₕ·pₕ за вагами каркаса; інтервал Вілсона на ефективному обсязі "
        f"n_eff = p̂(1−p̂)/Var(p̂), z = {design.z:.4f}",
        "- Дисперсія лінеаризована, без поправки на скінченність сукупності: інтервал консервативний",
        "- Ефективний обсяг обмежено кількістю інформативних спостережень: у стратах, де у вибірці немає "
        "жодного успіху або жодної невдачі, плагін-оцінка `pₕ(1−pₕ)` вироджується й занижує дисперсію. "
        "Рядки з `deff = 1.00` - саме такі: виграш стратифікації в них не зараховано",
        "",
        "## Розподіл `procurementMethodType` - перехресна перевірка перепису",
        "",
        "Розподіл типів є **переписом** стрічки (правило суцільного перепису типів процедур). "
        "Вибіркові частки наведено лише для звірки. "
        f"Перепис охоплює {report.census_total} процедур 2022–2025 років, каркас - {design.frame_population} "
        "завершених процедур у гривні, тому вихід перепису за межі інтервалу означає різницю сукупностей, "
        "а не помилку вибірки.",
        "",
    ]
    lines.extend(_render_method_type_table(report))
    lines.extend(
        [
            "",
            "## Сегменти A / B / C за режимами розкриття",
            "",
            "Сегмент визначено за `procurementMethodType` з первинного джерела. Сегмент `X` "
            "(`complexAsset.arma`) виключено зі знаменника часток A/B/C і показано окремим рядком. "
            f"Режим розкриття резолвиться за `dateCreated` і сумою: у {report.regime_disagreement} процедур "
            "вибірки він відрізняється від режиму за `published_date` каркаса, "
            f"а {report.outside_reference} процедур створено до початку довідника порогів.",
            "",
        ]
    )
    lines.extend(_render_domains_table(report))
    lines.append("")
    lines.extend(f"- **{domain.domain}** - {domain.note}" for domain in report.domains)
    lines.extend(
        [
            "",
            "## Заповненість полів первинного джерела",
            "",
            "Одиниця спостереження вказана в кожному рядку. Для позицій оцінка кластерна: "
            "кластером є процедура-власник, тому всередині процедури позиції не вважаються незалежними.",
            "",
        ]
    )
    lines.extend(_render_completeness_table(report))
    lines.append("")

    return "\n".join(lines)


def _render_method_type_table(report: PopulationReport) -> list[str]:
    """Формує Markdown-таблицю перевірки розподілу типів закупівель."""
    headers = ["Тип", "Сегмент", "Оцінка, %", "95 % ДІ, %", "n (типу в вибірці)", "Перепис, %", "Перепис у ДІ"]
    rows = [
        [
            f"`{check.method_type}`",
            str(check.segment),
            f"{check.estimate.point * 100:.3f}",
            _interval(check.estimate),
            str(check.estimate.sample_numerator),
            f"{check.census_share * 100:.3f}",
            "так" if check.census_in_ci else "ні",
        ]
        for check in report.method_types
    ]
    return _markdown_table(headers, rows)


def _render_domains_table(report: PopulationReport) -> list[str]:
    """Формує Markdown-таблицю розподілу часток сегментів за доменами розкриття."""
    headers = ["Домен", "Режим", "Міра", "Сегмент", "Оцінка, %", "95 % ДІ, %", "n", "n_eff", "deff"]
    rows = [
        [
            domain.domain,
            domain.disclosure,
            measure,
            estimate.label.rsplit("·", 1)[-1].strip(),
            f"{estimate.point * 100:.2f}",
            _interval(estimate),
            str(estimate.n),
            f"{estimate.n_eff:.0f}",
            f"{estimate.design_effect:.2f}",
        ]
        for domain in report.domains
        for measure, group in (
            ("процедури", domain.by_count),
            ("кошти", domain.by_value),
            ("процедури", (domain.share_x,)),
        )
        for estimate in group
    ]
    return _markdown_table(headers, rows)


def _render_completeness_table(report: PopulationReport) -> list[str]:
    """Формує Markdown-таблицю оцінок заповненості полів первинного джерела."""
    headers = ["Поле", "Одиниця", "Оцінка, %", "95 % ДІ, %", "Спостережень", "Кластерів", "n_eff", "deff"]
    rows = [
        [
            estimate.label,
            "позиція" if estimate.unit == UNIT_ITEM else "процедура",
            f"{estimate.point * 100:.2f}",
            _interval(estimate),
            str(estimate.sample_denominator),
            str(estimate.n),
            f"{estimate.n_eff:.0f}",
            f"{estimate.design_effect:.2f}",
        ]
        for estimate in report.completeness
    ]
    return _markdown_table(headers, rows)


def _interval(estimate: Estimate) -> str:
    """Форматує межі довірчого інтервалу у відсотках із трьома знаками після коми."""
    return f"{estimate.ci_low * 100:.3f} – {estimate.ci_high * 100:.3f}"


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Формує розмітку Markdown-таблиці з переданих заголовків та рядків."""
    dividers = ["---"] * len(headers)
    return [f"| {' | '.join(headers)} |", f"| {' | '.join(dividers)} |", *(f"| {' | '.join(row)} |" for row in rows)]

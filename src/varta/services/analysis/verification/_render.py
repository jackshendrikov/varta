from typing import Any

import polars as pl


def render_markdown(table: pl.DataFrame) -> str:
    """Форматує таблицю Polars у розмітку Markdown."""
    header = f"| {' | '.join(table.columns)} |"
    divider = f"| {' | '.join('---' for _ in table.columns)} |"
    body = [f"| {' | '.join(_cell(value) for value in row)} |" for row in table.iter_rows()]
    return f"{header}\n{divider}\n" + "\n".join(body) + ("\n" if body else "")


def render_latex(table: pl.DataFrame) -> str:
    """Генерує таблицю відповідності у форматі оточення LaTeX tabular."""
    alignment = "".join("r" if table.schema[name].is_numeric() else "l" for name in table.columns)
    header = " & ".join(_latex(name) for name in table.columns) + " \\\\"
    body = [" & ".join(_latex(_cell(value)) for value in row) + " \\\\" for row in table.iter_rows()]
    lines = [f"\\begin{{tabular}}{{{alignment}}}", "\\hline", header, "\\hline", *body, "\\hline", "\\end{{tabular}}"]
    return "\n".join(lines) + "\n"


def _cell(value: Any) -> str:
    """Перетворює довільне значення клітинки у текстове представлення з фіксованою точністю дійсних чисел."""
    if isinstance(value, float):
        return f"{value:.4f}"
    return "" if value is None else str(value)


def _latex(value: str) -> str:
    """Екранує службові символи підкреслення для сумісності з LaTeX."""
    return value.replace("_", r"\_")

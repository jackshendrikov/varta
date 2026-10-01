def share(part: int, total: int) -> float:
    """Частка від загальної кількості; порожній вхід дає 0.0, а не ділення на нуль."""
    return part / total if total else 0.0

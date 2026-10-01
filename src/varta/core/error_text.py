def brief_exception(exc: Exception) -> str:
    """Повертає перший рядок тексту винятку.

    Порожній текст спричиняє IndexError, як і прямий доступ до першого рядка.
    """
    return str(exc).strip().splitlines()[0]


def brief_exception_or_type(exc: Exception) -> str:
    """Повертає перший рядок винятку або назву його класу за порожнього тексту."""
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__

def safe_share(part: int | float, whole: int | float) -> float:
    """Обчислює частку part/whole, повертаючи 0.0 при нульовому або хибному знаменнику."""
    return part / whole if whole else 0.0

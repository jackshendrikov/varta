import hashlib
import hmac


def hash_code(code: str, pepper: str) -> str:
    """Обчислює HMAC-SHA256 хеш коду із секретним ключем (pepper) для захисту від перебору."""
    return hmac.new(pepper.encode(), code.encode(), hashlib.sha256).hexdigest()

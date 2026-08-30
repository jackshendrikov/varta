class VartaError(Exception):
    """Базовий клас усіх доменних помилок."""


class ConfigError(VartaError):
    """Помилка завантаження або валідації конфігурації."""


class IngestError(VartaError):
    """Помилка на етапі завантаження/збору даних."""


class SchemaError(VartaError):
    """Помилка валідації структури або типів даних."""


class PipelineError(VartaError):
    """Помилка виконання кроку пайплайну."""

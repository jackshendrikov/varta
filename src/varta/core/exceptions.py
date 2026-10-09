class VartaError(Exception):
    """Базовий клас усіх доменних помилок."""


class ConfigError(VartaError):
    """Помилка завантаження або валідації конфігурації."""


class ApiError(VartaError):
    """Передає безпечний публічний код і повідомлення HTTP-помилки."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class ExportInterruptedError(VartaError):
    """Потокове вивантаження перервано після початку відповіді; клієнт отримує обірване з'єднання."""


class IngestError(VartaError):
    """Помилка на етапі завантаження/збору даних."""


class ProzorroRequestError(IngestError):
    """Запит до Prozorro API не вдався після вичерпання спроб."""


class SchemaError(VartaError):
    """Помилка валідації структури або типів даних."""


class PipelineError(VartaError):
    """Помилка виконання кроку пайплайну."""


class ScoringError(VartaError):
    """Скоринг неможливий: витік ознак-джерел мітки, порушення out-of-time вікна або невалідні ваги CRI."""


class RegimeBreakError(VartaError):
    """Аналіз розриву в регулюванні неможливий: у діапазон потрапив період із disclosure != mandatory."""


class ManualReviewError(VartaError):
    """Ручна перевірка непридатна для підрахунку точності: замало заповнених рядків або пропуски."""

from enum import StrEnum


class DisclosureRegime(StrEnum):
    """Визначає режим розкриття закупівлі відносно застосовного вартісного порога."""

    MANDATORY = "mandatory"
    VOLUNTARY = "voluntary"
    DEFERRED = "deferred"


class PlaceholderAction(StrEnum):
    """Визначає дію профілювання щодо ідентифікатора-плейсхолдера контрагента."""

    CANDIDATE = "candidate"
    EXCLUDE = "exclude"

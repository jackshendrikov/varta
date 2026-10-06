from typing import Final, Literal

# JavaScript Number точно представляє лише цілі в межах 53 значущих бітів.
JSON_SAFE_INTEGER_MAX: Final = 2**53 - 1

DEFAULT_PAGE_SIZE: Final = 50
MAX_PAGE_SIZE: Final = 100
IDENTIFIER_MAX_LENGTH: Final = 256
CURSOR_MAX_LENGTH: Final = 4096
QUERY_TEXT_MAX_LENGTH: Final = 200
GLOBAL_SEARCH_MIN_LENGTH: Final = 2
GLOBAL_SEARCH_MAX_LENGTH: Final = 120
MONEY_PRECISION: Final = 18
MONEY_SCALE: Final = 2
SCORE_SCALE: Final = 9

MAX_BUYER_CHART_MONTHS: Final = 48
BUYER_ACTIVITY_DISCLOSURE_PARTITIONS: Final = 4
MAX_BUYER_ACTIVITY_ROWS: Final = MAX_BUYER_CHART_MONTHS * BUYER_ACTIVITY_DISCLOSURE_PARTITIONS
MAX_UNATTRIBUTED_EXAMPLES: Final = 5

type ConcentrationWindowDays = Literal[365]
type SeriesWindowDays = Literal[30]
type SeriesViewDays = Literal[30, 90, 365]

CONCENTRATION_WINDOW_DAYS: Final[ConcentrationWindowDays] = 365
SERIES_WINDOW_DAYS: Final[SeriesWindowDays] = 30
DEFAULT_SERIES_VIEW_DAYS: Final[SeriesViewDays] = 365

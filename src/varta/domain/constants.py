from typing import Final

KOPIYKAS_PER_UAH: Final = 100

# Округлений z-квантиль для узгодженості з евристиками bunching і sampling
Z_95_ROUNDED: Final = 1.96

# Точний z-квантиль scipy.stats.norm.ppf(0.975); не уніфіковано з Z_95_ROUNDED для уникнення зсуву меж CI
Z_95_PRECISE: Final = 1.959963984540054

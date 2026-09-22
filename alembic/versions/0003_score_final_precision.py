"""score_final precision

Revision ID: 0003
Revises: 0002
Create Date: 2026-09-22

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    # NUMERIC(6,3) дає лише ~1000 рівнів на весь діапазон [0;1] - на мільйонах рядків тисячі
    # тендерів зливаються в однаковий бал, і keyset-пагінація впорядковує їх фактично за
    # tender_id усередині зв'язки, а не за ризиком (ADR-029). Ширший масштаб таблицю перепише,
    # але на цьому етапі розробки fact_tender порожня - прийнятно.
    op.alter_column("fact_tender", "score_final", type_=sa.Numeric(10, 9))


def downgrade() -> None:
    op.alter_column("fact_tender", "score_final", type_=sa.Numeric(6, 3))

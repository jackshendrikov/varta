"""Додає особисті запити, перевірки та незмінні експертні висновки."""

from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    op.execute("""CREATE TABLE saved_search (
        id uuid PRIMARY KEY, owner_id uuid NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
        content jsonb NOT NULL, revision integer NOT NULL DEFAULT 0,
        updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT ck_saved_search_revision CHECK (revision >= 0))""")
    op.execute("CREATE INDEX ix_saved_search_owner_keyset ON saved_search (owner_id,updated_at DESC,id DESC)")
    op.execute("""CREATE TABLE review_case (
        id uuid PRIMARY KEY, owner_id uuid NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
        tender_id text NOT NULL, dataset_id text NOT NULL, status text NOT NULL DEFAULT 'saved',
        note text NOT NULL DEFAULT '', evidence_snapshot jsonb NOT NULL,
        revision integer NOT NULL DEFAULT 0, updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT uq_review_case_owner_tender_dataset UNIQUE (owner_id,tender_id,dataset_id),
        CONSTRAINT ck_review_case_revision CHECK (revision >= 0),
        CONSTRAINT ck_review_case_status CHECK (status IN ('saved','in_progress','completed')))""")
    op.execute("CREATE INDEX ix_review_case_owner_keyset ON review_case (owner_id,updated_at DESC,id DESC)")
    op.execute("""CREATE INDEX ix_review_case_owner_status_keyset
        ON review_case (owner_id,status,updated_at DESC,id DESC)""")
    op.execute("""CREATE TABLE review_revision (
        id uuid PRIMARY KEY, case_id uuid NOT NULL REFERENCES review_case(id) ON DELETE CASCADE,
        author_id uuid NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
        supersedes_id uuid REFERENCES review_revision(id), content jsonb NOT NULL,
        created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT uq_review_revision_supersedes UNIQUE (supersedes_id))""")
    op.execute("""CREATE INDEX ix_review_revision_case_author_keyset
        ON review_revision (case_id,author_id,created_at DESC,id DESC)""")
    op.execute("""CREATE TABLE workspace_idempotency (
        owner_id uuid NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
        operation text NOT NULL, key text NOT NULL, payload_hash text NOT NULL, response jsonb,
        PRIMARY KEY (owner_id,operation,key))""")


def downgrade() -> None:
    for table in ("workspace_idempotency", "review_revision", "review_case", "saved_search"):
        op.drop_table(table)

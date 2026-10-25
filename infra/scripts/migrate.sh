#!/bin/bash
# infra/scripts/migrate.sh â€” one-shot schema bootstrap used by the
# `db-migrate` docker-compose service (also runnable ad hoc inside the
# backend image). Idempotent: CREATE EXTENSION IF NOT EXISTS + create_all
# with checkfirst. Real schema evolution belongs to Alembic migrations.

set -euo pipefail

echo "[migrate.sh] applying schema to ${DATABASE_URL##*@}"

python - <<'PY'
import asyncio

from sqlalchemy import text

from app.core.db import dispose_engine, get_engine
from app.database.models import Base


async def migrate() -> None:
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)

        # â”€â”€ V3 upgrade path for databases created before the L11/L13 schema â”€â”€
        # Every statement is idempotent; fresh databases are already aligned
        # by create_all above.
        await conn.execute(
            text(
                "ALTER TABLE wiki_pages "
                "ADD COLUMN IF NOT EXISTS namespace TEXT NOT NULL DEFAULT 'summaries'"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE wiki_pages "
                "DROP CONSTRAINT IF EXISTS uq_wiki_pages_user_project_title"
            )
        )
        await conn.execute(
            text(
                """
                DO $$ BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'uq_wiki_pages_user_project_ns_title'
                    ) THEN
                        ALTER TABLE wiki_pages ADD CONSTRAINT
                            uq_wiki_pages_user_project_ns_title
                            UNIQUE (user_id, project, namespace, title);
                    END IF;
                END $$;
                """
            )
        )

        # â”€â”€ L13 chargeback materialised view (not expressible in create_all) â”€â”€
        await conn.execute(
            text(
                """
                DO $$ BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_matviews
                        WHERE matviewname = 'chargeback_summary'
                    ) THEN
                        CREATE MATERIALIZED VIEW chargeback_summary AS
                        SELECT
                            date_trunc('month', a.created_at) AS billing_period,
                            u.email                           AS email,
                            a.model_used                      AS model_used,
                            COUNT(*)                          AS request_count,
                            COALESCE(SUM(a.tokens_used), 0)   AS total_tokens,
                            COALESCE(AVG(a.latency_ms), 0)    AS avg_latency_ms
                        FROM activity_logs a
                        JOIN users u ON u.user_id = a.user_id
                        GROUP BY 1, 2, 3;
                    END IF;
                END $$;
                """
            )
        )
        # Unique index enables REFRESH MATERIALIZED VIEW CONCURRENTLY.
        await conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS chargeback_summary_idx "
                "ON chargeback_summary (billing_period, email, model_used)"
            )
        )

    await dispose_engine()


asyncio.run(migrate())
PY

echo "[migrate.sh] schema ready"

#!/bin/bash
# infra/scripts/migrate.sh — one-shot schema bootstrap used by the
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
    await dispose_engine()


asyncio.run(migrate())
PY

echo "[migrate.sh] schema ready"

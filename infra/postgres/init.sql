-- infra/postgres/init.sql — runs once on first database initialisation
-- (mounted into /docker-entrypoint-initdb.d/ by docker-compose).
-- Owner: ACCT-02 (DevOps). Task 9.
--
-- pgvector is required for the chunks.embedding VECTOR(768) column and the
-- HNSW index (02_SHARED_CONTRACTS.md Part D). gen_random_uuid() is a core
-- function from PostgreSQL 13 onward — no pgcrypto needed.
--
-- NOTE (V3): tables are created by infra/scripts/migrate.sh via SQLAlchemy
-- create_all (source of truth: back/app/database/models.py). This first-boot
-- hook only creates extensions; the chargeback_summary materialised view is
-- also applied by migrate.sh because create_all cannot express it.

CREATE EXTENSION IF NOT EXISTS vector;

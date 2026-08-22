"""SQLAlchemy 2.0 async data layer — ACCT-01. ORM models in
:mod:`app.database.models`, all data access in
:mod:`app.database.repository`."""

from __future__ import annotations

# Compatibility shim: ``models.py`` declares columns with the DDL type name
# ``TIMESTAMPTZ`` (contract Part D). SQLAlchemy 2.0.x's postgres dialect does
# not export that alias, so register it as TIMESTAMP(timezone=True) before
# any submodule import — the generated DDL is identical.
import sqlalchemy.dialects.postgresql as _pg_dialect

if not hasattr(_pg_dialect, "TIMESTAMPTZ"):
    _pg_dialect.TIMESTAMPTZ = _pg_dialect.TIMESTAMP(timezone=True)

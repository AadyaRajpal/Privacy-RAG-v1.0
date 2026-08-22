"""``llm-wiki`` operator CLI — V3 Layer 1 ingest entry point.

Thin HTTP client around ``POST /api/v1/ingest``:

* **Upload mode** (default): collects local files (directories are walked
  recursively, filtered to the parser-supported extension set) and sends
  them as a multipart form, mirroring the router's ``form.multi_items()``
  handling (fields ``project``/``force`` + any-named file parts).
* **Remote mode** (``--remote``): sends a JSON body with server-side paths
  resolved against the backend's ``INGEST_BASE_DIR/<project>``.

Auth follows the service-token path validated in ``app/auth``:
``CF-Access-Client-Id``/``CF-Access-Client-Secret`` headers (env
``CF_ACCESS_CLIENT_ID``/``CF_ACCESS_CLIENT_SECRET``), or a bearer JWT via
``--jwt``/``RAG_JWT``.

Import-light by design: only click/httpx/pathlib — safe to run on an
operator laptop without the app's runtime dependencies installed::

    python -m app.cli.ingest ingest my-project ./docs --force
"""

from __future__ import annotations

import sys
from pathlib import Path

import click
import httpx

#: Mirror of the union of ``Parser.supported_extensions()`` in
#: ``app/ingestion/parsers.py`` — keep in sync when parsers are added.
SUPPORTED_EXTENSIONS = frozenset(
    {
        ".md", ".mdx", ".txt", ".text", ".log", ".pdf", ".html", ".htm",
        ".json", ".jsonl", ".csv", ".tsv", ".docx",
        ".py", ".ts", ".js", ".tsx", ".jsx", ".go",
    }
)

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_TIMEOUT_S = 600.0


def collect_files(paths: tuple[str, ...]) -> list[Path]:
    """Expand files/directories into a sorted list of ingestible files.

    Directories are walked recursively; hidden files/dirs (``.`` prefix)
    and unsupported extensions are skipped. Raises ``click.ClickException``
    for paths that do not exist.
    """
    collected: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise click.ClickException(f"path does not exist: {raw}")
        if path.is_file():
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                collected.append(path)
            else:
                click.echo(f"skipping unsupported file: {path}", err=True)
            continue
        for child in sorted(path.rglob("*")):
            if not child.is_file():
                continue
            if any(part.startswith(".") for part in child.parts):
                continue
            if child.suffix.lower() in SUPPORTED_EXTENSIONS:
                collected.append(child)
            else:
                click.echo(f"skipping unsupported file: {child}", err=True)
    seen: set[Path] = set()
    unique = [p for p in collected if not (p in seen or seen.add(p))]
    return sorted(unique)


def build_headers(
    client_id: str | None, client_secret: str | None, jwt: str | None
) -> dict[str, str]:
    """Assemble auth headers; exits with an error if no credentials given."""
    headers: dict[str, str] = {}
    if jwt:
        headers["Authorization"] = f"Bearer {jwt}"
        return headers
    if client_id and client_secret:
        headers["CF-Access-Client-Id"] = client_id
        headers["CF-Access-Client-Secret"] = client_secret
        return headers
    raise click.ClickException(
        "no credentials: set CF_ACCESS_CLIENT_ID + CF_ACCESS_CLIENT_SECRET "
        "(or --client-id/--client-secret), or pass --jwt/RAG_JWT"
    )


def report_result(response: httpx.Response) -> int:
    """Print an IngestBatchResponse summary; return the process exit code."""
    if response.status_code != 200:
        click.echo(f"ingest failed: HTTP {response.status_code}", err=True)
        click.echo(response.text[:500], err=True)
        return 1
    body = response.json()
    for item in body.get("results", []):
        dedup = " (deduplicated)" if item.get("deduplicated") else ""
        click.echo(
            f"  {item.get('document_id', '?')}: "
            f"{item.get('chunk_count', 0)} chunks{dedup}"
        )
    errors = body.get("errors") or []
    click.echo(
        f"total: {body.get('total_chunks', 0)} chunks "
        f"in {body.get('total_duration_ms', 0)} ms "
        f"({len(body.get('results', []))} documents, {len(errors)} errors)"
    )
    for error in errors:
        click.echo(f"error: {error}", err=True)
    return 1 if errors else 0


@click.group(name="llm-wiki")
def cli() -> None:
    """Operator CLI for the Privacy RAG backend (V3 Layer 1)."""


@cli.command()
@click.argument("project")
@click.argument("paths", nargs=-1, required=True)
@click.option(
    "--base-url",
    envvar="RAG_API_URL",
    default=DEFAULT_BASE_URL,
    show_default=True,
    help="Backend API base URL.",
)
@click.option(
    "--client-id",
    envvar="CF_ACCESS_CLIENT_ID",
    default=None,
    help="Cloudflare Access service-token client id.",
)
@click.option(
    "--client-secret",
    envvar="CF_ACCESS_CLIENT_SECRET",
    default=None,
    help="Cloudflare Access service-token client secret.",
)
@click.option(
    "--jwt",
    envvar="RAG_JWT",
    default=None,
    help="Bearer JWT alternative to the service token.",
)
@click.option("--force", is_flag=True, help="Re-ingest even if unchanged.")
@click.option(
    "--remote",
    is_flag=True,
    help="Treat PATHS as server-side paths (JSON mode, no upload).",
)
@click.option(
    "--timeout",
    type=float,
    default=DEFAULT_TIMEOUT_S,
    show_default=True,
    help="HTTP timeout in seconds (embedding can be slow).",
)
def ingest(
    project: str,
    paths: tuple[str, ...],
    base_url: str,
    client_id: str | None,
    client_secret: str | None,
    jwt: str | None,
    force: bool,
    remote: bool,
    timeout: float,
) -> None:
    """Ingest local files/directories into PROJECT via the backend API."""
    headers = build_headers(client_id, client_secret, jwt)

    if remote:
        payload = {"project": project, "paths": list(paths), "force": force}
        click.echo(f"ingesting {len(paths)} remote path(s) into '{project}'")
        with httpx.Client(base_url=base_url, timeout=timeout) as client:
            response = client.post("/api/v1/ingest", json=payload, headers=headers)
        sys.exit(report_result(response))

    files = collect_files(paths)
    if not files:
        raise click.ClickException("no ingestible files found under the given paths")
    click.echo(f"uploading {len(files)} file(s) into '{project}'")

    form_files = [("files", (f.name, f.read_bytes())) for f in files]
    data = {"project": project, "force": "true" if force else "false"}
    with httpx.Client(base_url=base_url, timeout=timeout) as client:
        response = client.post(
            "/api/v1/ingest", data=data, files=form_files, headers=headers
        )
    sys.exit(report_result(response))


if __name__ == "__main__":
    cli()

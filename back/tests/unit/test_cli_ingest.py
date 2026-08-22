"""Unit tests for the llm-wiki CLI ingest command (V3 Layer 1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from app.cli import ingest as cli_module
from app.cli.ingest import cli


class FakeResponse:
    def __init__(self, status_code: int = 200, body: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._body = body if body is not None else {}
        self.text = text

    def json(self) -> dict:
        return self._body


class FakeClient:
    """Captures post kwargs; returns a canned IngestBatchResponse."""

    def __init__(self, response: FakeResponse | None = None):
        self.response = response or FakeResponse(
            body={
                "results": [
                    {
                        "document_id": "doc-1",
                        "chunk_count": 4,
                        "embedding_duration_ms": 12,
                        "deduplicated": False,
                    }
                ],
                "total_chunks": 4,
                "total_duration_ms": 40,
                "errors": [],
            }
        )
        self.posts: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, **kwargs):
        self.posts.append({"url": url, **kwargs})
        return self.response


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def fake_client(monkeypatch) -> FakeClient:
    client = FakeClient()
    monkeypatch.setattr(cli_module.httpx, "Client", lambda **kw: client)
    return client


AUTH = ["--client-id", "cid", "--client-secret", "sec"]


def _write_corpus(root: Path) -> None:
    (root / "docs").mkdir()
    (root / "docs" / "a.md").write_text("# A", encoding="utf-8")
    (root / "docs" / "b.txt").write_text("plain", encoding="utf-8")
    (root / "docs" / "skip.bin").write_text("binary-ish", encoding="utf-8")
    hidden = root / "docs" / ".hidden"
    hidden.mkdir()
    (hidden / "c.md").write_text("# hidden", encoding="utf-8")


def test_collect_files_filters_extensions_and_hidden(tmp_path: Path) -> None:
    _write_corpus(tmp_path)
    files = cli_module.collect_files((str(tmp_path / "docs"),))
    names = [f.name for f in files]
    assert names == ["a.md", "b.txt"]


def test_collect_files_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="does not exist"):
        cli_module.collect_files((str(tmp_path / "nope"),))


def test_upload_mode_sends_multipart(runner, fake_client, tmp_path) -> None:
    _write_corpus(tmp_path)
    result = runner.invoke(
        cli, ["ingest", "proj", str(tmp_path / "docs"), "--force", *AUTH]
    )
    assert result.exit_code == 0, result.output
    post = fake_client.posts[0]
    assert post["url"] == "/api/v1/ingest"
    assert post["data"] == {"project": "proj", "force": "true"}
    assert post["headers"]["CF-Access-Client-Id"] == "cid"
    assert post["headers"]["CF-Access-Client-Secret"] == "sec"
    upload_names = sorted(name for _, (name, _) in post["files"])
    assert upload_names == ["a.md", "b.txt"]
    assert "total: 4 chunks" in result.output


def test_remote_mode_sends_json(runner, fake_client) -> None:
    result = runner.invoke(
        cli, ["ingest", "proj", "corpus/x.md", "corpus/y.md", "--remote", *AUTH]
    )
    assert result.exit_code == 0, result.output
    post = fake_client.posts[0]
    assert post["json"] == {
        "project": "proj",
        "paths": ["corpus/x.md", "corpus/y.md"],
        "force": False,
    }
    assert "files" not in post


def test_jwt_auth_header(runner, fake_client, tmp_path) -> None:
    (tmp_path / "a.md").write_text("# A", encoding="utf-8")
    result = runner.invoke(
        cli, ["ingest", "proj", str(tmp_path / "a.md"), "--jwt", "tok"]
    )
    assert result.exit_code == 0, result.output
    assert fake_client.posts[0]["headers"] == {"Authorization": "Bearer tok"}


def test_missing_credentials_fails(runner, fake_client, tmp_path) -> None:
    (tmp_path / "a.md").write_text("# A", encoding="utf-8")
    result = runner.invoke(cli, ["ingest", "proj", str(tmp_path / "a.md")])
    assert result.exit_code == 1
    assert "no credentials" in result.output
    assert fake_client.posts == []


def test_empty_fileset_fails(runner, fake_client, tmp_path) -> None:
    (tmp_path / "skip.bin").write_text("x", encoding="utf-8")
    result = runner.invoke(cli, ["ingest", "proj", str(tmp_path), *AUTH])
    assert result.exit_code == 1
    assert "no ingestible files" in result.output


def test_http_error_exits_nonzero(runner, monkeypatch) -> None:
    client = FakeClient(response=FakeResponse(status_code=403, text="forbidden"))
    monkeypatch.setattr(cli_module.httpx, "Client", lambda **kw: client)
    result = runner.invoke(cli, ["ingest", "proj", "p.md", "--remote", *AUTH])
    assert result.exit_code == 1
    assert "HTTP 403" in result.output


def test_batch_errors_exit_nonzero(runner, monkeypatch) -> None:
    response = FakeResponse(
        body={
            "results": [],
            "total_chunks": 0,
            "total_duration_ms": 0,
            "errors": [{"path": "p.md", "error": "parse failed"}],
        }
    )
    monkeypatch.setattr(cli_module.httpx, "Client", lambda **kw: FakeClient(response))
    result = runner.invoke(cli, ["ingest", "proj", "p.md", "--remote", *AUTH])
    assert result.exit_code == 1
    assert "1 errors" in result.output

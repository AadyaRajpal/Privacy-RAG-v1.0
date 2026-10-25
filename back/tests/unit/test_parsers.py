"""Parser + chunking unit tests — ACCT-04 contract (Task 7).

Covers every registered parser family: heading-aware markdown, sentence
splitting, JSON flattening, CSV batching, AST code splitting, plus the
never-raises rule and the SHA-256 content-hash invariant.
"""

from __future__ import annotations

import hashlib

import pytest

from app.ingestion.parsers import (
    SUPPORTED_EXTENSIONS,
    CodeParser,
    CsvParser,
    HtmlParser,
    JsonParser,
    MarkdownParser,
    Parser,
    PdfParser,
    PlainTextParser,
    get_parser,
)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ── Markdown ─────────────────────────────────────────────────────────────────

def test_markdown_splits_by_heading(tmp_path):
    md = tmp_path / "doc.md"
    md.write_text(
        "# Alpha\n\nFirst section body.\n\n## Beta\n\nSecond section body.\n",
        encoding="utf-8",
    )
    chunks = MarkdownParser().parse(str(md))
    assert len(chunks) == 2
    assert chunks[0].content.startswith("Alpha")
    assert "First section body." in chunks[0].content
    assert chunks[1].content.startswith("Beta")
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert chunks[0].metadata["heading"] == "Alpha"


def test_markdown_without_headings_uses_default_introduction_section(tmp_path):
    """No headings → one chunk under the default ``Introduction`` heading
    (the sentence fallback only fires for oversized sections)."""
    md = tmp_path / "flat.md"
    md.write_text("One sentence here. Another sentence there. " * 80, encoding="utf-8")
    chunks = MarkdownParser().parse(str(md))
    assert len(chunks) == 1
    assert chunks[0].metadata["heading"] == "Introduction"
    assert chunks[0].content.startswith("Introduction")
    assert "One sentence here." in chunks[0].content


def test_all_chunks_carry_sha256_content_hash(tmp_path):
    md = tmp_path / "hash.md"
    md.write_text("# T\n\nSome content for hashing.\n", encoding="utf-8")
    for chunk in MarkdownParser().parse(str(md)):
        assert chunk.content_hash == sha256(chunk.content)
        assert len(chunk.content_hash) == 64


# ── Plain text ───────────────────────────────────────────────────────────────

def test_plaintext_targets_200_word_chunks(tmp_path):
    txt = tmp_path / "notes.txt"
    txt.write_text(" ".join(f"word{i}." for i in range(600)), encoding="utf-8")
    chunks = PlainTextParser().parse(str(txt))
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk.content.split()) <= Parser.MAX_CHUNK_WORDS


def test_plaintext_empty_file_returns_empty_list(tmp_path):
    txt = tmp_path / "empty.txt"
    txt.write_text("   \n", encoding="utf-8")
    assert PlainTextParser().parse(str(txt)) == []


# ── JSON ─────────────────────────────────────────────────────────────────────

def test_json_flattens_nested_keys(tmp_path):
    doc = tmp_path / "data.json"
    doc.write_text(
        '[{"name": "hnsw", "config": {"m": 16, "ef": 64}, "tags": ["ann", "pg"]}]',
        encoding="utf-8",
    )
    chunks = JsonParser().parse(str(doc))
    assert len(chunks) == 1
    assert "name: hnsw" in chunks[0].content
    assert "config.m: 16" in chunks[0].content
    assert "tags: ann; pg" in chunks[0].content


def test_json_invalid_content_returns_empty_list(tmp_path):
    doc = tmp_path / "broken.json"
    doc.write_text("{not valid json", encoding="utf-8")
    assert JsonParser().parse(str(doc)) == []


# ── CSV ──────────────────────────────────────────────────────────────────────

def test_csv_batches_50_rows_per_chunk(tmp_path):
    doc = tmp_path / "rows.csv"
    lines = ["id,name"] + [f"{i},item-{i}" for i in range(55)]
    doc.write_text("\n".join(lines), encoding="utf-8")
    chunks = CsvParser().parse(str(doc))
    assert len(chunks) == 2
    assert "rows 1-50" in chunks[0].content
    assert "rows 51-55" in chunks[1].content
    assert "id: 3 | name: item-3" in chunks[0].content


# ── PDF ──────────────────────────────────────────────────────────────────────

def test_pdf_parser_strips_nul_bytes_from_page_text(monkeypatch, tmp_path):
    """Regression: PyMuPDF can emit NUL (0x00) glyphs from figures/equations;
    PostgreSQL rejects 0x00 in UTF-8 text on INSERT, so the parser must strip
    them at extraction while preserving all other text and the hash invariant."""
    import sys
    import types

    dirty_paragraph = (
        "Figure 1\x00 shows orbi\x0000tal arcs across the BeiDou "
        "constellation and inter-satellite link measurements."
    )
    clean_paragraph = dirty_paragraph.replace("\x00", "")

    class _FakePage:
        def get_text(self, kind):
            assert kind == "text"
            return f"{dirty_paragraph}\n\nSecond paragraph also long enough to chunk.\n"

    class _FakeDocument(list):
        def close(self):
            return None

    fake_fitz = types.ModuleType("fitz")
    fake_fitz.open = lambda path: _FakeDocument([_FakePage()])
    monkeypatch.setitem(sys.modules, "fitz", fake_fitz)

    pdf = tmp_path / "nul.pdf"
    pdf.write_bytes(b"%PDF-fake")  # never read — fitz.open is mocked

    chunks = PdfParser().parse(str(pdf))
    assert chunks  # both paragraphs exceed the 20-char minimum
    joined = "".join(c.content for c in chunks)
    assert "\x00" not in joined
    assert clean_paragraph in joined  # non-NUL text survives verbatim
    assert "Second paragraph also long enough to chunk." in joined
    for chunk in chunks:
        assert chunk.content_hash == sha256(chunk.content)


# ── Code ─────────────────────────────────────────────────────────────────────

def test_code_parser_splits_python_by_ast_boundaries(tmp_path):
    src = tmp_path / "module.py"
    src.write_text(
        'def first():\n    """First doc."""\n    return 1\n\n'
        "class Second:\n    def inner(self):\n        return 2\n",
        encoding="utf-8",
    )
    chunks = CodeParser().parse(str(src))
    names = {c.metadata.get("name") for c in chunks}
    assert {"first", "Second", "inner"} <= names
    first = next(c for c in chunks if c.metadata.get("name") == "first")
    assert "First doc." in first.content
    assert first.metadata["type"] == "FunctionDef"


def test_code_parser_typescript_declaration_boundaries(tmp_path):
    src = tmp_path / "app.ts"
    src.write_text(
        "export function alpha() { return 1; }\n"
        "export class Beta { value = 2; }\n",
        encoding="utf-8",
    )
    chunks = CodeParser().parse(str(src))
    assert len(chunks) == 2
    assert "alpha" in chunks[0].content
    assert chunks[0].metadata["language"] == "ts"


# ── Never-raises rule + factory ─────────────────────────────────────────────

@pytest.mark.parametrize(
    "parser_cls",
    [MarkdownParser, PlainTextParser, JsonParser, CsvParser, CodeParser, HtmlParser],
)
def test_parsers_return_empty_list_for_missing_file(parser_cls, tmp_path):
    assert parser_cls().parse(str(tmp_path / "does-not-exist")) == []


def test_get_parser_factory_covers_contract_extensions():
    for ext in (".md", ".txt", ".pdf", ".html", ".json", ".csv", ".docx", ".py", ".ts"):
        assert get_parser(ext) is not None, f"no parser registered for {ext}"
    assert set(SUPPORTED_EXTENSIONS) >= {".md", ".txt", ".pdf", ".json", ".csv", ".py"}


def test_get_parser_returns_none_for_unsupported_extension():
    assert get_parser(".xyz") is None
    assert get_parser("") is None


@pytest.mark.parametrize(
    "extension,parser_cls",
    [
        (".md", MarkdownParser),
        (".txt", PlainTextParser),
        (".json", JsonParser),
        (".csv", CsvParser),
        (".py", CodeParser),
        (".html", HtmlParser),
    ],
)
def test_parser_hash_matches_sha256_of_content(extension, parser_cls, tmp_path):
    """Every parser that produces chunks must stamp SHA-256 content hashes."""
    if extension == ".html":
        pytest.importorskip("bs4", reason="beautifulsoup4 optional dependency")
    file_path = tmp_path / f"sample{extension}"
    payloads = {
        ".md": "# H\n\nBody text for hashing.\n",
        ".txt": "Body text for hashing. And a second sentence here.\n",
        ".json": '{"key": "body text long enough to pass the trivial threshold"}',
        ".csv": "col\n" + "value\n" * 3,
        ".py": "def f():\n    return 'body text for hashing in code'\n",
        ".html": "<html><body><p>%s</p></body></html>" % ("Body text " * 12),
    }
    file_path.write_text(payloads[extension], encoding="utf-8")
    chunks = parser_cls().parse(str(file_path))
    assert chunks, f"{extension} parser produced no chunks"
    for chunk in chunks:
        assert chunk.content_hash == sha256(chunk.content)

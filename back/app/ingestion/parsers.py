"""Document parsers and chunking strategies — ACCT-04 (VS-2).

Implements the parser interface fixed by the ACCT-04 contract
(``Phase 2/promptsACCT01–09/ACCT_04_INGESTION.md``) and the chunking
strategy table:

    ============  =====================================================
    Format        Strategy
    ============  =====================================================
    .md/.mdx      Heading-aware: split on ``#``/``##``/``###`` boundaries
    .txt          Sentence splitter (target ~200 words per chunk)
    .pdf          pdfminer: page-level, then paragraph by blank line
    .html/.htm    BeautifulSoup4: tag-aware, skip nav/script/style noise
    .json/.jsonl  Key-value flattener, one chunk per top-level object
    .csv          Row batching (default 50 rows per chunk)
    .docx         python-docx: heading-aware paragraph splitter
    .py/.ts/.js/.go  AST / declaration-boundary splitter
    ============  =====================================================

Design rules (skill card + account prompt):
    * ``parse()`` NEVER raises — every parser returns ``[]`` on failure
      (unreadable file, missing optional dependency, corrupt content).
    * Every chunk carries a SHA-256 ``content_hash`` for deduplication.
    * Optional heavy dependencies (pdfminer, bs4, pandas, python-docx)
      are imported lazily so the module loads even without them.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("app.ingestion.parsers")


# ── Chunk contract ───────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """One semantically coherent slice of a source document."""

    content: str
    chunk_index: int                      # position within document (0-based)
    metadata: dict = field(default_factory=dict)
    content_hash: str = ""                # SHA-256 hex of content — dedup key


# ── Base class ───────────────────────────────────────────────────────────────

class Parser(ABC):
    """Abstract parser. Subclasses implement ``parse`` and
    ``supported_extensions``; the shared helpers below implement the
    generic chunking strategies."""

    #: Soft ceiling per chunk (~400 words) — comfortably inside the
    #: nomic-embed-text context window.
    MAX_CHUNK_WORDS = 512

    @abstractmethod
    def parse(self, file_path: str) -> list[Chunk]:
        """Parse a file into semantically coherent chunks. Never raises."""
        ...

    @property
    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """File extensions this parser handles (lower-case, dotted)."""
        ...

    # ── Shared helpers ───────────────────────────────────────────────────

    @staticmethod
    def _hash(text: str) -> str:
        """SHA-256 hex digest of chunk content — deduplication key."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _read_text(file_path: str) -> str | None:
        """Read a UTF-8 text file; None when unreadable."""
        try:
            return Path(file_path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def _split_by_size(self, text: str, target_words: int = 200) -> list[str]:
        """Fallback splitter for oversized sections. Splits on sentence
        boundaries (``'. '``) targeting ~``target_words`` words per chunk;
        never cuts a sentence in half."""
        sentences = [s for s in text.split(". ") if s.strip()]
        chunks: list[str] = []
        current: list[str] = []
        word_count = 0
        for sentence in sentences:
            words = len(sentence.split())
            if word_count + words > target_words and current:
                chunks.append(". ".join(current) + ".")
                current = [sentence]
                word_count = words
            else:
                current.append(sentence)
                word_count += words
        if current:
            chunks.append(". ".join(current))
        # A single run-on sentence longer than the target still gets through
        # — hard-split it by whitespace so no chunk exceeds the soft ceiling.
        final: list[str] = []
        for chunk in chunks:
            if len(chunk.split()) <= self.MAX_CHUNK_WORDS:
                final.append(chunk)
            else:
                tokens = chunk.split()
                for i in range(0, len(tokens), self.MAX_CHUNK_WORDS):
                    final.append(" ".join(tokens[i : i + self.MAX_CHUNK_WORDS]))
        return [c.strip() for c in final if c.strip()]

    def _make_chunks(
        self, texts: list[str], metadata_per_text: list[dict] | None = None
    ) -> list[Chunk]:
        """Assign sequential indices and content hashes to raw text slices."""
        return [
            Chunk(
                content=text,
                chunk_index=i,
                metadata=(metadata_per_text[i] if metadata_per_text else {}),
                content_hash=self._hash(text),
            )
            for i, text in enumerate(texts)
        ]


# ── 1. Markdown — heading-aware ──────────────────────────────────────────────

class MarkdownParser(Parser):
    """Split on ``#``/``##``/``###`` boundaries; each chunk is prefixed with
    its heading so embeddings carry section context."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".md", ".mdx"]

    def parse(self, file_path: str) -> list[Chunk]:
        text = self._read_text(file_path)
        if text is None:
            return []
        texts: list[str] = []
        metas: list[dict] = []
        current_heading = "Introduction"
        current_content: list[str] = []

        def flush() -> None:
            content = "\n".join(current_content).strip()
            if content:
                texts.append(f"{current_heading}\n\n{content}")
                metas.append({"heading": current_heading})

        for line in text.split("\n"):
            if line.lstrip().startswith("#") and line.strip().startswith("#"):
                flush()
                current_heading = line.lstrip("#").strip() or "Untitled"
                current_content = []
            else:
                current_content.append(line)
        flush()

        if not texts:  # no headings at all → fall back to sentence splitter
            texts = self._split_by_size(text)
            metas = [{} for _ in texts]
        return self._make_chunks(texts, metas)


# ── 2. Plain text — sentence splitter ────────────────────────────────────────

class PlainTextParser(Parser):
    """Target ~200 words per chunk on sentence boundaries."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".txt", ".text", ".log"]

    def parse(self, file_path: str) -> list[Chunk]:
        text = self._read_text(file_path)
        if text is None or not text.strip():
            return []
        texts = self._split_by_size(text, target_words=200)
        return self._make_chunks(texts, [{} for _ in texts])


# ── 3. PDF — page-level, then paragraph by blank line ───────────────────────
class PdfParser(Parser):
    """PyMuPDF PDF text extraction with page-level chunk metadata."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".pdf"]

    def parse(self, file_path: str) -> list[Chunk]:
        try:
            import fitz
        except ImportError:
            logger.warning("PyMuPDF not installed — skipping %s", file_path)
            return []

        chunks: list[Chunk] = []

        try:
            document = fitz.open(file_path)

            for page_num, page in enumerate(document):
                # PyMuPDF can emit NUL (0x00) from figure/equation glyphs;
                # PostgreSQL rejects 0x00 in UTF-8 text, so strip at extraction
                # to keep content_hash aligned with the stored content.
                page_text = page.get_text("text").replace("\x00", "")

                if not page_text or not page_text.strip():
                    continue

                paragraphs = [
                    p.strip()
                    for p in re.split(r"\n\s*\n", page_text)
                    if p.strip()
                ]

                # Some PDFs do not preserve paragraph breaks.
                # Fall back to the complete page text in that case.
                if not paragraphs:
                    paragraphs = [page_text.strip()]

                meta = {"page": page_num + 1}

                for para in paragraphs:
                    if len(para) < 20:
                        continue

                    if len(para.split()) > 300:
                        for sub in self._split_by_size(
                            para,
                            target_words=200,
                        ):
                            chunks.append(
                                Chunk(
                                    content=sub,
                                    chunk_index=len(chunks),
                                    metadata=meta.copy(),
                                    content_hash=self._hash(sub),
                                )
                            )
                    else:
                        chunks.append(
                            Chunk(
                                content=para,
                                chunk_index=len(chunks),
                                metadata=meta.copy(),
                                content_hash=self._hash(para),
                            )
                        )

            document.close()

        except Exception as exc:
            logger.warning(
                "pdf_parse_failed file=%s error=%s",
                file_path,
                str(exc)[:100],
            )
            return []

        return chunks        
# ── 4. HTML — tag-aware, noise removed ───────────────────────────────────────

class HtmlParser(Parser):
    """BeautifulSoup4; strips nav/script/style/header/footer, then harvests
    semantic content tags. Nested tags produce duplicate text, so chunks are
    deduplicated by content hash."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".html", ".htm"]

    def parse(self, file_path: str) -> list[Chunk]:
        html = self._read_text(file_path)
        if html is None:
            return []
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            logger.warning("beautifulsoup4 not installed — skipping %s", file_path)
            return []

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup.find_all(["nav", "script", "style", "header", "footer"]):
            tag.decompose()

        seen: set[str] = set()
        texts: list[str] = []
        metas: list[dict] = []
        for tag in soup.find_all(["article", "section", "main", "div", "p", "h1", "h2", "h3"]):
            text = tag.get_text(separator=" ", strip=True)
            if len(text) < 50:
                continue  # trivial content
            digest = self._hash(text)
            if digest in seen:  # nested tags repeat parent text
                continue
            seen.add(digest)
            texts.append(text)
            metas.append({"tag": tag.name, "id": tag.get("id", "") or ""})
        return self._make_chunks(texts, metas)


# ── 5. JSON / JSONL — key-value flattener ────────────────────────────────────

class JsonParser(Parser):
    """Flatten each top-level object into ``key: value`` lines; nested keys
    are dot-joined, list values joined with ``'; '``."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".json", ".jsonl"]

    def parse(self, file_path: str) -> list[Chunk]:
        text = self._read_text(file_path)
        if text is None:
            return []
        try:
            if Path(file_path).suffix.lower() == ".jsonl":
                objects = [json.loads(line) for line in text.splitlines() if line.strip()]
            else:
                data = json.loads(text)
                objects = data if isinstance(data, list) else [data]
        except json.JSONDecodeError as exc:
            logger.warning("json_parse_failed file=%s error=%s", file_path, str(exc)[:100])
            return []

        texts: list[str] = []
        metas: list[dict] = []
        for obj in objects:
            if not isinstance(obj, dict):
                obj = {"value": obj}
            flat = self._flatten(obj)
            content = "\n".join(f"{k}: {v}" for k, v in flat.items() if v)
            if len(content) > 50:  # skip trivially empty objects
                texts.append(content)
                metas.append({"source": "json"})
        return self._make_chunks(texts, metas)

    @classmethod
    def _flatten(cls, d: dict, parent_key: str = "", sep: str = ".") -> dict:
        """Recursively flatten a nested dict: ``{"a": {"b": 1}} -> {"a.b": "1"}``."""
        items: dict[str, str] = {}
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
            if isinstance(v, dict):
                items.update(cls._flatten(v, new_key, sep))
            elif isinstance(v, list):
                items[new_key] = "; ".join(
                    json.dumps(i) if isinstance(i, (dict, list)) else str(i) for i in v
                )
            else:
                items[new_key] = "" if v is None else str(v)
        return items


# ── 6. CSV — row batching ────────────────────────────────────────────────────

class CsvParser(Parser):
    """Batch ``ROWS_PER_CHUNK`` rows per chunk, rendered as readable
    ``col: value`` lines. Uses the stdlib csv reader (pandas optional)."""

    ROWS_PER_CHUNK = 50

    @property
    def supported_extensions(self) -> list[str]:
        return [".csv", ".tsv"]

    def parse(self, file_path: str) -> list[Chunk]:
        try:
            with open(file_path, newline="", encoding="utf-8", errors="replace") as f:
                delimiter = "\t" if file_path.lower().endswith(".tsv") else ","
                reader = csv.reader(f, delimiter=delimiter)
                rows = [row for row in reader if any(cell.strip() for cell in row)]
        except OSError:
            return []
        if not rows:
            return []

        headers = rows[0]
        data_rows = rows[1:]
        chunks: list[Chunk] = []
        for batch_start in range(0, len(data_rows), self.ROWS_PER_CHUNK):
            batch = data_rows[batch_start : batch_start + self.ROWS_PER_CHUNK]
            lines: list[str] = []
            for row in batch:
                pairs = [
                    f"{headers[i].strip()}: {row[i].strip()}"
                    for i in range(min(len(headers), len(row)))
                    if row[i].strip()
                ]
                if pairs:
                    lines.append(" | ".join(pairs))
            if not lines:
                continue
            content = (
                f"CSV Data (rows {batch_start + 1}-{batch_start + len(batch)}):\n"
                + "\n".join(lines)
            )
            chunks.append(
                Chunk(
                    content=content,
                    chunk_index=len(chunks),
                    metadata={"row_start": batch_start, "row_end": batch_start + len(batch)},
                    content_hash=self._hash(content),
                )
            )
        return chunks


# ── 7. DOCX — heading-aware paragraph splitter ───────────────────────────────

class DocxParser(Parser):
    """python-docx paragraphs; ``Heading *`` styles open new sections."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".docx"]

    def parse(self, file_path: str) -> list[Chunk]:
        try:
            from docx import Document as DocxDocument
        except ImportError:
            logger.warning("python-docx not installed — skipping %s", file_path)
            return []
        try:
            doc = DocxDocument(file_path)
        except Exception as exc:
            logger.warning("docx_parse_failed file=%s error=%s", file_path, str(exc)[:100])
            return []

        texts: list[str] = []
        metas: list[dict] = []
        current_heading = "Document"
        current_section: list[str] = []

        def flush() -> None:
            if current_section:
                texts.append(f"{current_heading}\n\n" + "\n".join(current_section))
                metas.append({"heading": current_heading})

        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            style = (paragraph.style.name or "") if paragraph.style else ""
            if "Heading" in style:
                flush()
                current_heading = text
                current_section = []
            else:
                current_section.append(text)
        flush()
        return self._make_chunks(texts, metas)


# ── 8. Code — AST / declaration-boundary splitter ───────────────────────────

class CodeParser(Parser):
    """``.py`` uses the real AST (function/class boundaries, docstrings
    included for searchability). ``.ts``/``.js``/``.go`` fall back to
    declaration-boundary regex splitting. Script files with no declarations
    fall back to size-based splitting."""

    #: Regexes that locate top-level declaration starts per language.
    _DECL_RES = {
        ".ts": re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|enum)\s+\w+", re.MULTILINE),
        ".js": re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class)\s+\w+", re.MULTILINE),
        ".go": re.compile(r"^(?:func|type)\s+", re.MULTILINE),
    }

    @property
    def supported_extensions(self) -> list[str]:
        return [".py", ".ts", ".js", ".tsx", ".jsx", ".go"]

    def parse(self, file_path: str) -> list[Chunk]:
        source = self._read_text(file_path)
        if source is None:
            return []
        extension = Path(file_path).suffix.lower()
        if extension == ".py":
            chunks = self._parse_python(source)
        else:
            chunks = self._parse_by_declarations(source, extension)
        if not chunks:  # script with no declarations → size-based fallback
            texts = self._split_by_size(source, target_words=100)
            chunks = self._make_chunks(texts, [{"type": "script"} for _ in texts])
        return chunks

    def _parse_python(self, source: str) -> list[Chunk]:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []
        lines = source.split("\n")
        chunks: list[Chunk] = []
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            start = node.lineno - 1
            end = node.end_lineno or node.lineno
            code = "\n".join(lines[start:end])
            if len(code.split()) > self.MAX_CHUNK_WORDS:
                code_parts = self._split_by_size(code, target_words=200)
            else:
                code_parts = [code]
            docstring = ast.get_docstring(node) or ""
            for i, part in enumerate(code_parts):
                content = (
                    f"{type(node).__name__}: {node.name}\n\n{docstring}\n\n{part}".strip()
                )
                chunks.append(
                    Chunk(
                        content=content,
                        chunk_index=len(chunks),
                        metadata={
                            "type": type(node).__name__,
                            "name": node.name,
                            "start_line": node.lineno,
                            "part": i,
                        },
                        content_hash=self._hash(content),
                    )
                )
        return chunks

    def _parse_by_declarations(self, source: str, extension: str) -> list[Chunk]:
        decl_re = self._DECL_RES.get(extension)
        if decl_re is None:
            return []
        matches = list(decl_re.finditer(source))
        if not matches:
            return []
        chunks: list[Chunk] = []
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(source)
            code = source[match.start() : end].strip()
            if not code:
                continue
            if len(code.split()) > self.MAX_CHUNK_WORDS:
                code = "\n".join(self._split_by_size(code, target_words=200))
            name = match.group(0).strip()
            chunks.append(
                Chunk(
                    content=code,
                    chunk_index=len(chunks),
                    metadata={"declaration": name[:120], "language": extension.lstrip(".")},
                    content_hash=self._hash(code),
                )
            )
        return chunks


# ── Factory ──────────────────────────────────────────────────────────────────

_REGISTRY: dict[str, type[Parser]] = {}


def register_parser(*extensions: str):
    """Class decorator: register a Parser subclass for its extensions."""

    def decorator(cls: type[Parser]) -> type[Parser]:
        for ext in extensions:
            _REGISTRY[ext.lower()] = cls
        return cls

    return decorator


register_parser(".md", ".mdx")(MarkdownParser)
register_parser(".txt", ".text", ".log")(PlainTextParser)
register_parser(".pdf")(PdfParser)
register_parser(".html", ".htm")(HtmlParser)
register_parser(".json", ".jsonl")(JsonParser)
register_parser(".csv", ".tsv")(CsvParser)
register_parser(".docx")(DocxParser)
register_parser(".py", ".ts", ".js", ".tsx", ".jsx", ".go")(CodeParser)


#: Extensions the pipeline accepts when discovering project files.
SUPPORTED_EXTENSIONS = frozenset(_REGISTRY)


def get_parser(file_extension: str) -> Parser | None:
    """Factory: return the parser for ``file_extension`` (e.g. ``".md"``),
    or None for unsupported formats. Never raises."""
    cls = _REGISTRY.get(file_extension.lower())
    return cls() if cls else None

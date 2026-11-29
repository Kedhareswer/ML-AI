"""PubText: the public-text corpus for the tinylm size ladder (see TINYLM_PLAN.md).

This module only reads files that are already on disk. It never downloads: every source is
fetched separately, after the user approves that exact file, and its path, size, checksum and
licence are recorded in the corpus manifest.

Documents are whole Python docs pages or whole books. They are split once, by document, into
train / validation / test (90 / 5 / 5 by characters). Training documents are kept in a fixed
shuffled order, so each rung of the ladder trains on a prefix of the same text and every rung
is scored on the same held-out sets.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import zipfile
from pathlib import Path

from .data import split_documents

SOURCES = {
    "python-docs": {"licence": "PSF-2.0 (code examples also 0BSD)", "unit": "documentation page",
                    "url": "https://docs.python.org/3.12/archives/python-3.12-docs-text.zip"},
    "gutenberg": {"licence": "Public domain in the USA (Project Gutenberg); Gutenberg header, footer and trademark removed",
                  "unit": "book", "url": "Hugging Face parquet shard(s), recorded per file in the manifest"},
}
START = re.compile(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.I | re.M)
END = re.compile(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.I | re.M)


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def strip_gutenberg(text: str) -> str | None:
    """Keep only the book between the START and END markers; None when the markers are missing."""
    start, end = START.search(text), END.search(text)
    if not start or not end or end.start() <= start.end():
        return None
    body = text[start.end():end.start()]
    if "project gutenberg" in body[:2000].lower() or "project gutenberg" in body[-2000:].lower():
        # some books repeat licence text inside the markers; drop the offending edge paragraphs
        paragraphs = [p for p in body.split("\n\n") if "project gutenberg" not in p.lower()]
        body = "\n\n".join(paragraphs)
    return body


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_python_docs(zip_path) -> dict[str, str]:
    docs = {}
    with zipfile.ZipFile(zip_path) as archive:
        for name in sorted(archive.namelist()):
            if name.endswith(".txt"):
                text = normalise(archive.read(name).decode("utf-8", errors="replace"))
                if len(text) >= 200:
                    docs[f"python-docs:{name.split('/', 1)[-1]}"] = text
    return docs


def read_gutenberg_parquet(paths, min_chars: int = 20_000) -> tuple[dict[str, str], dict]:
    """Books from parquet shards with a text column and an id column (manu/project_gutenberg layout:
    `id`, `text`) or sedthh/gutenberg_english layout (`TEXT`, `METADATA`)."""
    import pyarrow.parquet as pq
    docs, skipped = {}, {"no_markers": 0, "too_short": 0, "duplicate": 0}
    seen = set()
    for path in paths:
        table = pq.read_table(path)
        columns = {c.lower(): c for c in table.column_names}
        text_col = columns.get("text")
        if text_col is None:
            raise ValueError(f"{path} has no text column: {table.column_names}")
        ids = table.column(columns["id"]).to_pylist() if "id" in columns else [
            json.loads(m).get("text_id", i) if m else i for i, m in enumerate(table.column(columns["metadata"]).to_pylist())]
        for book_id, raw in zip(ids, table.column(text_col).to_pylist()):
            body = strip_gutenberg(raw) if START.search(raw or "") else (None if "metadata" not in columns else raw)
            if body is None:
                skipped["no_markers"] += 1
                continue
            body = normalise(body)
            if len(body) < min_chars:
                skipped["too_short"] += 1
                continue
            key = hashlib.sha256(body[:5000].encode()).hexdigest()
            if key in seen:
                skipped["duplicate"] += 1
                continue
            seen.add(key)
            name, copy = f"gutenberg:{book_id}", 1
            while name in docs:  # the same id with different text (e.g. another edition) is kept, not overwritten
                copy += 1
                name = f"gutenberg:{book_id}#{copy}"
            docs[name] = body
    return docs, skipped


def build(out_dir, python_docs_zip=None, gutenberg_parquet=(), seed: int = 0, val: float = 0.05, test: float = 0.05) -> dict:
    """Write train.txt / val.txt / test.txt (UTF-8, documents separated by a blank line) and manifest.json."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Use a fresh corpus directory: {out}")
    docs, files, skipped = {}, [], {}
    if python_docs_zip:
        docs.update(read_python_docs(python_docs_zip))
        files.append({"source": "python-docs", "path": str(python_docs_zip), "bytes": Path(python_docs_zip).stat().st_size,
                      "sha256": file_sha256(Path(python_docs_zip)), **SOURCES["python-docs"]})
    if gutenberg_parquet:
        books, skipped = read_gutenberg_parquet(gutenberg_parquet)
        docs.update(books)
        for path in gutenberg_parquet:
            files.append({"source": "gutenberg", "path": str(path), "bytes": Path(path).stat().st_size,
                          "sha256": file_sha256(Path(path)), **SOURCES["gutenberg"]})
    if not docs:
        raise ValueError("No documents: pass at least one local source file")
    splits = split_documents(docs, seed, val, test)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "split": {"val": val, "test": test, "unit": "whole document"}, "files": files,
                "skipped_books": skipped, "documents": {}, "characters": {}, "bytes": {}, "sha256": {}}
    for part, names in splits.items():
        text = "\n\n".join(docs[n] for n in names)
        data = text.encode("utf-8")
        (out / f"{part}.txt").write_bytes(data)
        manifest["documents"][part] = names  # train order is the shuffled order rungs take prefixes of
        manifest["characters"][part], manifest["bytes"][part] = len(text), len(data)
        manifest["sha256"][part] = hashlib.sha256(data).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def byte_ids(text: str) -> list[int]:
    """Byte-level tokens (vocabulary 256): keeps case, digits, punctuation and any script."""
    return list(text.encode("utf-8"))

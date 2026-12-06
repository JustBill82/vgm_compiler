#!/usr/bin/env python3
"""Step 1 — Primary Text Acquisition & SQLite FTS5 Provenance Store.

Downloads Project Gutenberg eBook #932 ("The Fall of the House of Usher" by
Edgar Allan Poe) to `raw/pg932.txt` (if not already present), deterministically
strips Project Gutenberg header/footer boilerplate while preserving exact
character offsets into the raw UTF-8 text, and builds `usher_corpus.sqlite`
with `documents`, `paragraphs`, `paragraphs_fts` (FTS5), `sentences`, and the
`source_atoms` provenance table.

Every `(char_start, char_end)` slice in `paragraphs` and `sentences` matches
`raw/pg932.txt` decoded as UTF-8 byte-for-byte (`raw_text[s:e] == text`).
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
RAW_TXT = RAW_DIR / "pg932.txt"
CORPUS_DB = BASE_DIR / "usher_corpus.sqlite"

PRIMARY_URL = "https://www.gutenberg.org/cache/epub/932/pg932.txt"
FALLBACK_URL = "https://www.gutenberg.org/ebooks/932.txt.utf-8"

VALID_CATEGORIES = (
    "TOPOGRAPHY",
    "MASSING",
    "ROOM_TOPOLOGY",
    "APERTURE",
    "MATERIAL_DECAY",
    "ACOUSTIC_OPTICAL",
    "STRUCTURAL_FAILURE",
)

START_MARKER_RE = re.compile(
    r"^\*\*\*\s*START OF THE PROJECT GUTENBERG EBOOK[^\r\n]*\*\*\*[ \t]*\r?\n",
    re.MULTILINE,
)
END_MARKER_RE = re.compile(
    r"^\*\*\*\s*END OF THE PROJECT GUTENBERG EBOOK[^\r\n]*\*\*\*",
    re.MULTILINE,
)

# Abbreviations that should NOT trigger sentence splitting when followed by a space.
ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|St|Sr|Jr|Prof|Rev|Hon|Capt|Col|Gen|Lt|Maj|Vol|No|Fig|pp|etc|viz|vs)\.$",
    re.IGNORECASE,
)


def acquire_raw_text(force_download: bool = False) -> tuple[bytes, str]:
    """Ensure `raw/pg932.txt` exists and return `(raw_bytes, source_url)`."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_TXT.is_file() and not force_download:
        return RAW_TXT.read_bytes(), PRIMARY_URL

    last_err: Exception | None = None
    for url in (PRIMARY_URL, FALLBACK_URL):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "StopMoStudio-UsherFootprint/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            RAW_TXT.write_bytes(data)
            return data, url
        except Exception as exc:  # pragma: no cover - network fallback path
            last_err = exc
    raise RuntimeError(f"Failed to download Project Gutenberg #932: {last_err}")


def locate_story_body(raw_text: str) -> tuple[int, int]:
    """Deterministically find exact `[body_start, body_end)` offsets into `raw_text`."""
    m_start = START_MARKER_RE.search(raw_text)
    if not m_start:
        raise ValueError("Project Gutenberg START marker not found in raw/pg932.txt")
    m_end = END_MARKER_RE.search(raw_text, m_start.end())
    if not m_end:
        raise ValueError("Project Gutenberg END marker not found in raw/pg932.txt")

    body_start = m_start.end()
    body_end = m_end.start()

    # Trim leading/trailing blank whitespace strictly by advancing/retreating offsets.
    while body_start < body_end and raw_text[body_start] in " \t\r\n":
        body_start += 1
    while body_end > body_start and raw_text[body_end - 1] in " \t\r\n":
        body_end -= 1

    return body_start, body_end


def split_paragraphs(raw_text: str, body_start: int, body_end: int) -> list[tuple[int, int, str]]:
    """Split `[body_start, body_end)` on blank lines while preserving exact raw offsets."""
    body = raw_text[body_start:body_end]
    sep_re = re.compile(r"(?:\r?\n[ \t]*){2,}")

    paragraphs: list[tuple[int, int, str]] = []
    cursor = 0
    for m in sep_re.finditer(body):
        seg_start = cursor
        seg_end = m.start()
        while seg_start < seg_end and body[seg_start] in " \t\r\n":
            seg_start += 1
        while seg_end > seg_start and body[seg_end - 1] in " \t\r\n":
            seg_end -= 1
        if seg_end > seg_start:
            abs_s = body_start + seg_start
            abs_e = body_start + seg_end
            paragraphs.append((abs_s, abs_e, raw_text[abs_s:abs_e]))
        cursor = m.end()

    # Final paragraph
    seg_start = cursor
    seg_end = len(body)
    while seg_start < seg_end and body[seg_start] in " \t\r\n":
        seg_start += 1
    while seg_end > seg_start and body[seg_end - 1] in " \t\r\n":
        seg_end -= 1
    if seg_end > seg_start:
        abs_s = body_start + seg_start
        abs_e = body_start + seg_end
        paragraphs.append((abs_s, abs_e, raw_text[abs_s:abs_e]))

    return paragraphs


def split_sentences(raw_text: str, p_start: int, p_end: int) -> list[tuple[int, int, str]]:
    """Split a paragraph into sentence spans preserving exact raw offsets into `raw_text`."""
    para = raw_text[p_start:p_end]
    # Look for sentence-ending punctuation (optionally followed by closing quotes/parens/brackets)
    # followed by whitespace and a likely sentence starter (capital letter, opening quote, digit, etc.)
    boundary_re = re.compile(r'([.!?]+(?:["\'\)\]\*]+)?)(?=\s+)')

    cut_points: list[int] = [0]
    for m in boundary_re.finditer(para):
        end_idx = m.end(1)
        token_before = para[max(0, m.start(1) - 12) : end_idx]
        if ABBREV_RE.search(token_before):
            continue
        # Peek past whitespace to see next non-whitespace character
        j = end_idx
        while j < len(para) and para[j] in " \t\r\n":
            j += 1
        if j >= len(para):
            continue
        # Handle initialism/footnote markers or lowercase continuation after exclamation inside dialogue
        nxt = para[j]
        # Allow next sentence if it starts with uppercase, quote, paren, bracket, or digit
        if nxt.isupper() or nxt in '"\'([0123456789':
            cut_points.append(j)

    cut_points.append(len(para))

    sentences: list[tuple[int, int, str]] = []
    for idx in range(len(cut_points) - 1):
        s_rel = cut_points[idx]
        e_rel = cut_points[idx + 1]
        while s_rel < e_rel and para[s_rel] in " \t\r\n":
            s_rel += 1
        while e_rel > s_rel and para[e_rel - 1] in " \t\r\n":
            e_rel -= 1
        if e_rel > s_rel:
            abs_s = p_start + s_rel
            abs_e = p_start + e_rel
            sentences.append((abs_s, abs_e, raw_text[abs_s:abs_e]))
    return sentences


def build_sqlite(
    raw_bytes: bytes,
    source_url: str,
    body_start: int,
    body_end: int,
    paragraphs: list[tuple[int, int, str]],
    raw_text: str,
) -> dict[str, int | str]:
    """Create `usher_corpus.sqlite` from scratch deterministically."""
    if CORPUS_DB.exists():
        CORPUS_DB.unlink()

    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    clean_text = raw_text[body_start:body_end]
    clean_sha256 = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()

    cat_sql = ", ".join(f"'{c}'" for c in VALID_CATEGORIES)

    conn = sqlite3.connect(str(CORPUS_DB))
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(
            f"""
            CREATE TABLE documents (
                doc_id TEXT PRIMARY KEY,
                source_url TEXT NOT NULL,
                raw_sha256 TEXT NOT NULL,
                clean_sha256 TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                body_char_start INTEGER NOT NULL,
                body_char_end INTEGER NOT NULL
            );

            CREATE TABLE paragraphs (
                para_id INTEGER PRIMARY KEY,
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                text TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE paragraphs_fts USING fts5(
                text,
                content='paragraphs',
                content_rowid='para_id',
                tokenize='porter unicode61'
            );

            CREATE TABLE sentences (
                sent_id INTEGER PRIMARY KEY,
                para_id INTEGER NOT NULL REFERENCES paragraphs(para_id),
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                text TEXT NOT NULL
            );

            CREATE TABLE source_atoms (
                atom_id INTEGER PRIMARY KEY,
                para_id INTEGER NOT NULL REFERENCES paragraphs(para_id),
                sent_id INTEGER NOT NULL REFERENCES sentences(sent_id),
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                verbatim_quote TEXT NOT NULL,
                category TEXT NOT NULL CHECK(category IN ({cat_sql})),
                epistemic_confidence REAL NOT NULL CHECK(epistemic_confidence >= 0.0 AND epistemic_confidence <= 1.0)
            );

            CREATE INDEX idx_sentences_para ON sentences(para_id);
            CREATE INDEX idx_atoms_category ON source_atoms(category);
            CREATE INDEX idx_atoms_span ON source_atoms(char_start, char_end);
            """
        )

        conn.execute(
            """
            INSERT INTO documents(
                doc_id, source_url, raw_sha256, clean_sha256, char_count,
                body_char_start, body_char_end
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "pg932_house_of_usher",
                source_url,
                raw_sha256,
                clean_sha256,
                len(clean_text),
                body_start,
                body_end,
            ),
        )

        sent_counter = 0
        for para_id, (p_start, p_end, p_text) in enumerate(paragraphs, start=1):
            assert raw_text[p_start:p_end] == p_text, f"Paragraph {para_id} offset mismatch"
            conn.execute(
                "INSERT INTO paragraphs(para_id, char_start, char_end, text) VALUES (?, ?, ?, ?)",
                (para_id, p_start, p_end, p_text),
            )
            sents = split_sentences(raw_text, p_start, p_end)
            for s_start, s_end, s_text in sents:
                sent_counter += 1
                assert raw_text[s_start:s_end] == s_text, f"Sentence {sent_counter} offset mismatch"
                assert p_start <= s_start and s_end <= p_end
                conn.execute(
                    "INSERT INTO sentences(sent_id, para_id, char_start, char_end, text) VALUES (?, ?, ?, ?, ?)",
                    (sent_counter, para_id, s_start, s_end, s_text),
                )

        # Populate FTS5 index from content table
        conn.execute("INSERT INTO paragraphs_fts(paragraphs_fts) VALUES('rebuild');")
        conn.commit()
    finally:
        conn.close()

    return {
        "raw_bytes": len(raw_bytes),
        "raw_sha256": raw_sha256,
        "clean_sha256": clean_sha256,
        "body_char_start": body_start,
        "body_char_end": body_end,
        "char_count": len(clean_text),
        "paragraphs": len(paragraphs),
        "sentences": sent_counter,
    }


def main() -> None:
    raw_bytes, source_url = acquire_raw_text(force_download=False)
    raw_text = raw_bytes.decode("utf-8")
    body_start, body_end = locate_story_body(raw_text)
    paragraphs = split_paragraphs(raw_text, body_start, body_end)
    stats = build_sqlite(raw_bytes, source_url, body_start, body_end, paragraphs, raw_text)
    print(f"[01_ingest_gutenberg] Built {CORPUS_DB}")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

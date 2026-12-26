"""Structure-aware chunking.

Strategy
1. Split the document into sections at markdown headings.
2. Keep a section whole if it fits in CHUNK_MAX_CHARS (most of ours do).
3. Otherwise pack paragraphs/tables into chunks. A table is never cut in the middle of a row; if a table is too big
   it is split by rows and the header row is repeated in every piece.
4. Prefix every chunk with a context header ("Document title > section"). This is cheap "contextual retrieval":
   a chunk that only says "30 days" still carries the words "Returns and Refunds Policy > Return window".
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_MAX_CHARS, CHUNK_OVERLAP

HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass
class Chunk:
    doc_id: str
    index: int
    section: str  # e.g. "Return window"
    text: str  # context header + body (this is what gets embedded and shown to the LLM)


def split_sections(md: str) -> list[tuple[str, str]]:
    """Return [(section_trail, body)]. The H1 is the document title, so it is left out of the trail."""
    path: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            trail = " > ".join(t for lvl, t in path if lvl > 1)
            sections.append((trail, body))
        buf.clear()

    for line in md.splitlines():
        m = HEADING.match(line)
        if m:
            flush()
            level, text = len(m.group(1)), m.group(2)
            path[:] = [(l, t) for l, t in path if l < level] + [(level, text)]
        else:
            buf.append(line)
    flush()
    return sections


def _is_table(block: str) -> bool:
    lines = [l for l in block.splitlines() if l.strip()]
    return len(lines) >= 2 and all(l.lstrip().startswith("|") for l in lines)


def _split_table(block: str, max_chars: int) -> list[str]:
    lines = block.splitlines()
    header, rows = lines[:2], lines[2:]
    pieces, cur = [], list(header)
    for row in rows:
        if len("\n".join(cur + [row])) > max_chars and len(cur) > 2:
            pieces.append("\n".join(cur))
            cur = list(header)
        cur.append(row)
    pieces.append("\n".join(cur))
    return pieces


def _pack(body: str, max_chars: int, overlap: int) -> list[str]:
    if len(body) <= max_chars:
        return [body]
    fallback = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=overlap)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", body) if b.strip()]
    out: list[str] = []
    cur = ""

    def flush():
        nonlocal cur
        if cur:
            out.append(cur)
            cur = ""

    for b in blocks:
        if _is_table(b) and len(b) > max_chars:
            flush()
            out.extend(_split_table(b, max_chars))
        elif len(b) > max_chars:
            flush()
            out.extend(fallback.split_text(b))
        elif cur and len(cur) + 2 + len(b) > max_chars:
            flush()
            cur = b
        else:
            cur = f"{cur}\n\n{b}" if cur else b
    flush()
    return out


def chunk_document(md: str, doc_id: str, title: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for trail, body in split_sections(md):
        header = f"{title} > {trail}" if trail else title
        for piece in _pack(body, CHUNK_MAX_CHARS, CHUNK_OVERLAP):
            chunks.append(Chunk(doc_id=doc_id, index=len(chunks), section=trail, text=f"{header}\n\n{piece}"))
    return chunks

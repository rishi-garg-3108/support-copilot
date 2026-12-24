"""Turn each source file into clean markdown-like text.

The main goal is to keep TABLE STRUCTURE: every table becomes a markdown table so a row such as
`| Tide G1 | $229 | Black, White |` stays together and the model can tell which value belongs to which column.
"""
from __future__ import annotations

import re
from pathlib import Path

import pdfplumber
from bs4 import BeautifulSoup
from markdownify import markdownify

from .config import CORPUS_DIR


def load_markdown(path: Path) -> str:
    # Kept raw on purpose (including HTML comments). See README: stripping comments is a possible hardening step.
    return path.read_text(encoding="utf-8")


def load_html(path: Path) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    body = soup.body or soup
    md = markdownify(str(body), heading_style="ATX")
    return re.sub(r"\n{3,}", "\n\n", md).strip()


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if any(r)]
    if not rows:
        return ""
    header, *body = rows
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def load_pdf(path: Path) -> str:
    """Extract text outside tables as plain text, and each table as a markdown table."""
    parts: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            tables = page.find_tables()
            boxes = [t.bbox for t in tables]

            def outside(obj, boxes=boxes):
                x0, top, x1, bottom = obj["x0"], obj["top"], obj["x1"], obj["bottom"]
                return not any(
                    x0 >= b[0] - 1 and x1 <= b[2] + 1 and top >= b[1] - 1 and bottom <= b[3] + 1 for b in boxes
                )

            text = (page.filter(outside).extract_text() or "").strip()
            if text:
                parts.append(text)
            for t in tables:
                md = _table_to_markdown(t.extract())
                if md:
                    parts.append(md)
    return "\n\n".join(parts)


LOADERS = {"md": load_markdown, "html": load_html, "pdf": load_pdf}


def load_document(entry: dict) -> str:
    return LOADERS[entry["format"]](CORPUS_DIR / entry["path"])

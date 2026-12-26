"""Sanity-check the corpus, manifest, mock orders, and golden set.

Checks:
  1. every manifest entry points to a real file, and every file is in the manifest
  2. every doc_id used in the golden set exists
  3. every `must_contain` fact appears in the text of the question's source docs
  4. tool questions refer to real orders, and the email match flag is correct

Run from the repo root:  python scripts/validate_corpus.py
Requires: pip install pypdf
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"


def load_text(path: Path) -> str:
    if path.suffix == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".html":
        raw = re.sub(r"<[^>]+>", " ", raw)
    return raw


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).lower()


def main() -> int:
    errors = []
    manifest = json.loads((CORPUS / "manifest.json").read_text())["documents"]
    docs = {d["doc_id"]: d for d in manifest}
    texts = {}

    for d in manifest:
        p = CORPUS / d["path"]
        if not p.exists():
            errors.append(f"manifest: missing file {d['path']}")
            continue
        texts[d["doc_id"]] = norm(load_text(p))

    on_disk = {str(p.relative_to(CORPUS)) for p in CORPUS.rglob("*") if p.suffix in {".md", ".html", ".pdf"}}
    in_manifest = {d["path"] for d in manifest}
    for extra in sorted(on_disk - in_manifest):
        errors.append(f"file not in manifest: {extra}")

    orders = {o["order_id"]: o for o in json.loads((ROOT / "data" / "orders.json").read_text())["orders"]}
    golden = json.loads((ROOT / "eval" / "golden_set.json").read_text())["questions"]

    ids = [q["id"] for q in golden]
    if len(ids) != len(set(ids)):
        errors.append("duplicate golden ids")

    for q in golden:
        qid = q["id"]
        for key in ("source_docs", "distractor_docs"):
            for doc_id in q.get(key, []):
                if doc_id not in docs:
                    errors.append(f"{qid}: unknown doc_id '{doc_id}' in {key}")
        if q["source_docs"]:
            blob = " ".join(texts.get(d, "") for d in q["source_docs"])
            for fact in q.get("must_contain", []):
                if norm(fact) not in blob:
                    errors.append(f"{qid}: fact '{fact}' not found in source docs {q['source_docs']}")
        args = q.get("expected_tool_args", {})
        if "order_id" in args:
            order = orders.get(args["order_id"])
            if not order:
                errors.append(f"{qid}: unknown order {args['order_id']}")
            else:
                matches = order["customer_email"].lower() == args["email"].lower()
                if matches != args["email_matches"]:
                    errors.append(f"{qid}: email_matches flag is wrong for {args['order_id']}")

    print(f"documents: {len(manifest)}  |  golden questions: {len(golden)}")
    by_cat = Counter(q["category"] for q in golden)
    print("by category:", dict(by_cat))
    by_fmt = Counter(d["format"] for d in manifest)
    print("by format:  ", dict(by_fmt))

    if errors:
        print(f"\n{len(errors)} problem(s):")
        for e in errors:
            print(" -", e)
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

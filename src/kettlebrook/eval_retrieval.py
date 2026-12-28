"""Retrieval evaluation on the golden set (no LLM needed, so it is free, fast, and CI-friendly).

Metrics
  hit@k          fraction of questions where at least one retrieved chunk comes from a source doc
  MRR@10         mean of 1/rank of the first chunk from a source doc
  distractor@5   among questions that have distractor docs, how often a distractor shows up in the top 5

Four configurations are compared on the SAME questions:
  no_filter  - dense search over everything (stale policy v1 and the internal handbook are searchable)
  dense      - meaning-based search, current and public documents only
  sparse     - BM25 keyword search, same filter
  hybrid     - dense and sparse merged, same filter

Usage:  python -m kettlebrook.eval_retrieval
"""
from __future__ import annotations

import json
from collections import defaultdict

from . import config
from .embeddings import get_embedder
from .retrieve import search
from .store import get_client

K_MAX = 10
CONFIGS = {
    "no_filter": dict(only_current=False, access=None, mode="dense"),
    "dense": dict(mode="dense"),
    "sparse": dict(mode="sparse"),
    "hybrid": dict(mode="hybrid"),
}


def first_rank(hits, wanted: set[str]) -> int | None:
    for i, h in enumerate(hits, 1):
        if h.doc_id in wanted:
            return i
    return None


def evaluate(embedder, client, questions, docs):
    results = {}
    for cname, cfg in CONFIGS.items():
        rows = []
        for q in questions:
            hits = search(q["question"], k=K_MAX, embedder=embedder, client=client, **cfg)
            rank = first_rank(hits, set(q["source_docs"]))
            top5 = [h.doc_id for h in hits[:5]]
            rows.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "rank": rank,
                    "top5_docs": top5,
                    "distractor_in_top5": bool(set(q.get("distractor_docs", [])) & set(top5)),
                    "has_distractors": bool(q.get("distractor_docs")),
                }
            )
        results[cname] = rows
    return results


def summarize(rows):
    n = len(rows)
    out = {"n": n}
    for k in (1, 3, 5):
        out[f"hit@{k}"] = sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n
    out["mrr@10"] = sum(1 / r["rank"] for r in rows if r["rank"]) / n
    dis = [r for r in rows if r["has_distractors"]]
    out["distractor@5"] = (sum(r["distractor_in_top5"] for r in dis) / len(dis)) if dis else None
    out["n_with_distractors"] = len(dis)
    return out


def main() -> None:
    golden = json.loads(config.GOLDEN_PATH.read_text())["questions"]
    docs = {d["doc_id"]: d for d in json.loads(config.MANIFEST_PATH.read_text())["documents"]}

    # Only questions whose answer lives in at least one current + public document can be scored fairly in both configs.
    eligible = [
        q for q in golden if any(docs[d]["status"] == "current" and docs[d]["access"] == "public" for d in q["source_docs"])
    ]
    skipped = [q["id"] for q in golden if q["source_docs"] and q not in eligible]
    no_docs = sum(1 for q in golden if not q["source_docs"])

    embedder = get_embedder()
    client = get_client()
    results = evaluate(embedder, client, eligible, docs)

    print(f"embedder: {embedder.name}")
    print(f"scored {len(eligible)} questions  (skipped {no_docs} with no source doc, and {skipped} internal-only)\n")
    print(f"{'config':<10} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'MRR@10':>7} {'distractor@5':>13}")
    summary = {}
    for cname, rows in results.items():
        s = summarize(rows)
        summary[cname] = s
        d = "n/a" if s["distractor@5"] is None else f"{s['distractor@5']:.0%} (n={s['n_with_distractors']})"
        print(f"{cname:<10} {s['hit@1']:>6.0%} {s['hit@3']:>6.0%} {s['hit@5']:>6.0%} {s['mrr@10']:>7.3f} {d:>13}")

    print("\nhit@5 by category (hybrid):")
    by_cat = defaultdict(list)
    for r in results["hybrid"]:
        by_cat[r["category"]].append(1 if r["rank"] and r["rank"] <= 5 else 0)
    for cat, v in by_cat.items():
        print(f"  {cat:<12} {sum(v)}/{len(v)}")

    print("\nmisses at k=5 (hybrid):")
    qmap = {q["id"]: q for q in eligible}
    for r in results["hybrid"]:
        if not (r["rank"] and r["rank"] <= 5):
            q = qmap[r["id"]]
            print(f"  {r['id']} want {q['source_docs']}  got {r['top5_docs']}")
            print(f"       {q['question']}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / f"retrieval_{config.slug(embedder.name)}.json"
    out.write_text(json.dumps({"embedder": embedder.name, "summary": summary, "rows": results}, indent=2))
    print(f"\nsaved {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()

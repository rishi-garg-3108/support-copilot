from qdrant_client import QdrantClient

from kettlebrook.retrieve import Hit, expand_policy_docs
from kettlebrook.store import ensure_collection, upsert


def chunk(doc_id: str, index: int, category: str) -> dict:
    return {"doc_id": doc_id, "chunk_index": index, "category": category, "title": doc_id,
            "section": f"part {index}", "text": f"{doc_id} part {index}"}


def as_hit(data: dict) -> Hit:
    return Hit(data["doc_id"], data["title"], data["section"], data["text"], 1.0, data)


def test_a_matched_policy_is_returned_whole_and_in_order():
    stored = [chunk("returns", i, "policy") for i in range(3)] + [chunk("guide", i, "product") for i in range(2)]
    client = QdrantClient(":memory:")
    ensure_collection(client, "test", dim=2)
    upsert(client, "test", stored, [[1.0, 0.0]] * len(stored))

    # search found only the last part of the policy (twice) and one part of the guide
    found = [as_hit(stored[2]), as_hit(stored[3]), as_hit(stored[2])]
    texts = [h.text for h in expand_policy_docs(found, client, "test")]

    assert texts == ["returns part 0", "returns part 1", "returns part 2", "guide part 0"]
    client.close()

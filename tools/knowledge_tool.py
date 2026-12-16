"""
TOOL 5 - Tiny local knowledge retrieval (no internet).

data/knowledge_base.json holds a few conditions with typical symptoms.
We score each condition by how many of its keywords appear in the
patient text (simple keyword retrieval, like a mini search engine).
"""
import json
from pathlib import Path

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"


def retrieve_conditions(text: str, top_k: int = 3) -> list[dict]:
    kb = json.loads(KB_PATH.read_text(encoding="utf-8"))
    text = (text or "").lower()
    scored = []
    for item in kb:
        hits = [k for k in item["keywords"] if k in text]
        if hits:
            scored.append({**item, "matched_keywords": hits, "score": len(hits)})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]

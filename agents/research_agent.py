"""
AGENT 4 - Research: retrieve relevant published evidence from PubMed.

1. Build search queries from the other agents' results.
2. Call the PubMed tool (cached).
3. The LLM picks which articles are relevant - it may ONLY cite PMIDs
   that the tool returned (the verifier checks this later).
"""
import json
import time

from agents.common import error, step
from llm import METRICS, call_llm
from tools.pubmed_tool import search_pubmed

SYSTEM = """You are the RESEARCH agent of an educational medical assistant.
You get a list of PubMed articles (title + PMID). Select the ones relevant to the case.
You may ONLY cite PMIDs from the list. Never invent a reference.
Answer ONLY with JSON:
{"evidence": [{"pmid": "...", "supports": "which finding/hypothesis it relates to"}],
 "evidence_strength": "none|weak|moderate|strong"}"""


def build_queries(state: dict, extra_query: str = "") -> list[str]:
    queries = []
    if extra_query:
        queries.append(extra_query)
    clinical = state.get("clinical_result") or {}
    if clinical.get("search_terms"):
        queries.append(clinical["search_terms"])
    image = state.get("image_result") or {}
    if image.get("finding_label") not in (None, "normal", "unclear"):
        queries.append(f"{image['finding_label']} {image.get('modality', '')} imaging diagnosis".strip())
    abnormal = (state.get("lab_result") or {}).get("abnormal", [])
    if abnormal and not queries:
        queries.append(" ".join(f"{a['test']} {a['status'].lower()}" for a in abnormal[:3]))
    return list(dict.fromkeys(q for q in queries if q))[:2]      # unique, max 2 queries


def gather_evidence(state: dict, extra_query: str = "") -> tuple[dict, list]:
    errors, articles = [], []
    queries = build_queries(state, extra_query)
    for q in queries:
        try:
            articles += search_pubmed(q, max_results=3)
            METRICS.tool(True)
        except Exception as exc:  # noqa: BLE001  -> retry once with a shorter query
            METRICS.tool(False)
            errors += error("research/pubmed", exc)
            try:
                articles += search_pubmed(" ".join(q.split()[:3]), max_results=3)
                METRICS.tool(True)
            except Exception as exc2:  # noqa: BLE001
                METRICS.tool(False)
                errors += error("research/pubmed-retry", exc2)

    unique = {a["pmid"]: a for a in articles}            # remove duplicates
    articles = list(unique.values())
    result = {"queries": queries, "articles": articles, "evidence": [], "evidence_strength": "none"}
    if not articles:
        return result, errors

    listing = [{"pmid": a["pmid"], "title": a["title"], "year": a["year"]} for a in articles]
    case = {"clinical": (state.get("clinical_result") or {}).get("possible_conditions"),
            "image": (state.get("image_result") or {}).get("finding_label"),
            "abnormal_labs": (state.get("lab_result") or {}).get("abnormal")}
    try:
        llm = call_llm("research", SYSTEM, f"CASE:\n{json.dumps(case, default=str)}\n\nARTICLES:\n{json.dumps(listing)}")
        valid_ids = set(unique)
        result["evidence"] = [e for e in llm.get("evidence", []) if str(e.get("pmid")) in valid_ids]
        result["evidence_strength"] = llm.get("evidence_strength", "weak")
    except Exception as exc:  # noqa: BLE001  -> fallback: list articles without LLM selection
        errors += error("research", exc)
        result["evidence"] = [{"pmid": a["pmid"], "supports": "search match"} for a in articles[:3]]
        result["evidence_strength"] = "weak"
    return result, errors


def run(state: dict) -> dict:
    started = time.time()
    result, errors = gather_evidence(state)
    return {"research_result": result, "errors": errors,
            "trace": step("research", f"{len(result['articles'])} articles, "
                                      f"{len(result['evidence'])} cited, strength={result['evidence_strength']}",
                          started, ok=not errors or bool(result["articles"]))}

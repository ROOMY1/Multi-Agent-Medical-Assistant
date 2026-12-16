"""
AGENT 1 - Clinical analysis: extract symptoms and relevant history.
Tool used: local knowledge retrieval (tools/knowledge_tool.py).
"""
import json
import time

from agents.common import error, step
from llm import METRICS, call_llm
from tools.knowledge_tool import retrieve_conditions

SYSTEM = """You are the CLINICAL ANALYSIS agent of an educational medical assistant.
Extract structured information from the patient text. Use the retrieved knowledge only as hints.
Never claim a diagnosis; list POSSIBLE conditions for teaching purposes.
Answer ONLY with JSON:
{"symptoms": ["..."], "duration": "...", "history": ["relevant past history / risk factors"],
 "red_flags": ["urgent warning signs if any"],
 "possible_conditions": [{"name": "...", "likelihood": "low|medium|high", "why": "..."}],
 "expects_abnormal_image": true/false,
 "search_terms": "3-6 English keywords for a PubMed search"}"""


def run(state: dict) -> dict:
    started = time.time()
    text = (state.get("symptoms") or "") + ("\n\nPDF REPORT:\n" + state["pdf_text"] if state.get("pdf_text") else "")

    try:
        knowledge = retrieve_conditions(text)
        METRICS.tool(True)
    except Exception as exc:  # noqa: BLE001
        METRICS.tool(False)
        knowledge = []
        return {"clinical_result": {}, "errors": error("clinical/knowledge", exc),
                "trace": step("clinical", "knowledge retrieval failed", started, ok=False)}

    hints = [{k: c[k] for k in ("condition", "matched_keywords", "typical_labs", "typical_image")} for c in knowledge]
    prompt = f"PATIENT TEXT:\n{text}\n\nRETRIEVED KNOWLEDGE (hints):\n{json.dumps(hints, indent=1)}"
    try:
        result = call_llm("clinical", SYSTEM, prompt)
    except Exception as exc:  # noqa: BLE001  -> fallback: knowledge retrieval only
        result = {
            "symptoms": [], "red_flags": [],
            "possible_conditions": [{"name": c["condition"], "likelihood": "medium", "why": "keyword match"}
                                    for c in knowledge],
            "search_terms": knowledge[0]["search_terms"] if knowledge else "",
            "fallback": "LLM unavailable - keyword retrieval only",
        }
        err = error("clinical", exc)
        return {"clinical_result": {**result, "retrieved": hints}, "errors": err,
                "trace": step("clinical", "fallback: keyword retrieval only", started, ok=False)}

    result["retrieved"] = hints
    names = [c.get("name") for c in result.get("possible_conditions", [])][:3]
    return {"clinical_result": result,
            "trace": step("clinical", f"possible: {names}; red flags: {len(result.get('red_flags', []))}", started)}

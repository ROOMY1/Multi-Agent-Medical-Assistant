"""
AGENT 0 - Orchestrator: plans the work and decides which agents run.

1. Python checks WHICH inputs exist (image? symptoms? labs? PDF?).
2. The LLM writes a short plan (what to focus on).
3. The plan can never ask for an agent whose input is missing
   (an LLM can't "invent" an image) - this is our guard rail.
"""
import time

from agents.common import error, step
from llm import METRICS, call_llm
from tools.pdf_tool import extract_labs_from_text, read_pdf_text

SYSTEM = """You are the ORCHESTRATOR of a multi-agent medical education assistant.
Available specialist agents: image (medical image), clinical (symptom text), lab (lab values).
Given which inputs exist, decide which agents to run and what each should focus on.
Answer ONLY with JSON:
{"run_image": true/false, "run_clinical": true/false, "run_lab": true/false,
 "focus": "one sentence: what question are we trying to answer", "notes": "short plan"}"""


def run(state: dict) -> dict:
    started = time.time()
    updates, errors = {}, []

    # --- PDF report (tool): read text + pull lab values out of it ---
    labs = list(state.get("labs") or [])
    pdf_text = ""
    if state.get("pdf_path"):
        try:
            pdf_text = read_pdf_text(state["pdf_path"])
            existing = {str(l.get("test", "")).lower() for l in labs}
            labs += [l for l in extract_labs_from_text(pdf_text) if l["test"].lower() not in existing]
            METRICS.tool(True)
        except Exception as exc:  # noqa: BLE001
            METRICS.tool(False)
            errors += error("orchestrator/pdf", exc)
    updates["labs"] = labs
    updates["pdf_text"] = pdf_text

    available = {
        "image": bool(state.get("image_path")),
        "clinical": len((state.get("symptoms") or "") + pdf_text) > 10,
        "lab": any(str(l.get("test", "")).strip() for l in labs),
    }

    try:
        llm_plan = call_llm("orchestrator", SYSTEM, f"Inputs available: {available}\n"
                            f"Symptoms (first 300 chars): {(state.get('symptoms') or '')[:300]}")
    except Exception as exc:  # noqa: BLE001
        errors += error("orchestrator", exc)
        llm_plan = {}

    plan = {
        # guard rail: LLM may switch an agent OFF, but never ON without its input
        "run_image": available["image"] and llm_plan.get("run_image", True),
        "run_clinical": available["clinical"] and llm_plan.get("run_clinical", True),
        "run_lab": available["lab"] and llm_plan.get("run_lab", True),
        "focus": llm_plan.get("focus", "Preliminary educational assessment"),
        "notes": llm_plan.get("notes", "Deterministic plan (LLM unavailable)"),
        "available_inputs": available,
    }
    updates["plan"] = plan
    updates["verify_rounds"] = 0
    updates["second_look_done"] = False
    chosen = [k for k in ("image", "clinical", "lab") if plan[f"run_{k}"]]
    updates["trace"] = step("orchestrator", f"Plan: run {chosen or 'nothing'} | {plan['focus']}", started)
    updates["errors"] = errors
    return updates


def route_after_plan(state: dict) -> list[str]:
    """CONDITIONAL ROUTING: returns the list of agents to run in parallel."""
    plan = state["plan"]
    targets = [name for name in ("image", "clinical", "lab") if plan.get(f"run_{name}")]
    return targets or ["report"]          # nothing to analyse -> straight to report (abstain)

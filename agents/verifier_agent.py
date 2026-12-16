"""
AGENT 5 - Verification: resolve conflicting evidence and flag uncertainty.

Dynamic behaviour required by the brief:
  * If IMAGE findings conflict with SYMPTOMS -> request a SECOND image
    analysis + a TARGETED literature search (node "second_look"), then verify again.
  * If evidence is still insufficient -> the report ABSTAINS.

Validation functions (plain Python, no LLM) do the hard checks;
the LLM only explains the uncertainty in words.
"""
import json
import time

from agents.common import error, step
from agents.image_agent import analyse
from agents.research_agent import gather_evidence
from llm import call_llm
from tools.lab_tool import flag_labs

MAX_SECOND_LOOKS = 1      # retry budget: at most one extra image analysis

SYSTEM = """You are the VERIFICATION agent of an educational medical assistant.
You get the outputs of the image, clinical, lab and research agents plus automatic checks.
Explain agreements, conflicts and uncertainty honestly. Prefer abstaining over guessing.
Answer ONLY with JSON:
{"agreements": ["..."], "conflicts": ["..."], "uncertainties": ["..."],
 "most_supported_hypothesis": "... or none", "confidence": 0.0-1.0}"""


# ------------------------------------------------------------ validation functions
def image_suggests_disease(image: dict):
    label = (image or {}).get("finding_label")
    if label in (None, "unclear"):
        return None                       # unknown
    return label != "normal"


def clinical_suggests_disease(clinical: dict, lab: dict):
    """True if symptoms (or labs) point to a condition that should be visible on the image."""
    if not clinical and not lab:
        return None
    if clinical and "expects_abnormal_image" in clinical:
        expects = bool(clinical["expects_abnormal_image"])
    else:
        expects = any(c.get("likelihood") == "high" for c in (clinical or {}).get("possible_conditions", []))
    return expects or bool((lab or {}).get("inflammation_markers_raised"))


def check_citations(research: dict) -> bool:
    returned = {a["pmid"] for a in (research or {}).get("articles", [])}
    return all(str(e.get("pmid")) in returned for e in (research or {}).get("evidence", []))


def check_lab_flags(state: dict) -> bool:
    """Recompute the flags and compare with what the lab agent reported."""
    lab = state.get("lab_result") or {}
    if not lab.get("table"):
        return True
    recomputed = flag_labs(state.get("labs") or [])["status"].tolist()
    return recomputed == [row["status"] for row in lab["table"]]


def automatic_checks(state: dict) -> dict:
    image, clinical, lab = state.get("image_result"), state.get("clinical_result"), state.get("lab_result")
    img_signal = image_suggests_disease(image)
    clin_signal = clinical_suggests_disease(clinical, lab)
    modalities = sum(bool(x) for x in (image, clinical, lab and lab.get("table")))
    research = state.get("research_result") or {}
    return {
        "modalities_analysed": modalities,
        "image_suggests_disease": img_signal,
        "clinical_suggests_disease": clin_signal,
        "image_symptom_conflict": img_signal is not None and clin_signal is not None and img_signal != clin_signal,
        "citations_valid": check_citations(research),
        "lab_flags_valid": check_lab_flags(state),
        "evidence_count": len(research.get("evidence", [])),
        "image_confidence": (image or {}).get("confidence"),
    }


def decide(checks: dict, second_look_done: bool, llm_confidence: float) -> str:
    if checks["image_symptom_conflict"] and not second_look_done and checks["image_suggests_disease"] is not None:
        return "second_look"
    if checks["modalities_analysed"] < 2:
        return "abstain"                                  # incomplete case
    if checks["image_symptom_conflict"]:
        return "abstain"                                  # conflict survived the second look
    if not (checks["citations_valid"] and checks["lab_flags_valid"]):
        return "abstain"
    if checks["evidence_count"] == 0 and llm_confidence < 0.5:
        return "abstain"                                  # no evidence and low confidence
    return "report"


# ------------------------------------------------------------ graph nodes
def run(state: dict) -> dict:
    started = time.time()
    checks = automatic_checks(state)
    errors = []
    payload = {k: state.get(k) for k in ("image_result", "clinical_result", "lab_result")}
    payload["evidence"] = (state.get("research_result") or {}).get("evidence")
    try:
        llm = call_llm("verifier", SYSTEM, f"AUTOMATIC CHECKS:\n{json.dumps(checks)}\n\n"
                                           f"AGENT OUTPUTS:\n{json.dumps(payload, default=str)[:7000]}")
    except Exception as exc:  # noqa: BLE001
        errors = error("verifier", exc)
        llm = {"uncertainties": ["Verifier LLM unavailable - automatic checks only"], "confidence": 0.4}

    confidence = float(llm.get("confidence", 0.5) or 0.5)
    decision = decide(checks, state.get("second_look_done", False), confidence)
    verification = {**llm, "checks": checks, "decision": decision}
    rounds = state.get("verify_rounds", 0) + 1
    return {"verification": verification, "verify_rounds": rounds, "errors": errors,
            "trace": step("verifier", f"round {rounds}: decision={decision}, "
                                      f"conflict={checks['image_symptom_conflict']}", started)}


def route_after_verify(state: dict) -> str:
    """CONDITIONAL EDGE: second_look (feedback loop) or report."""
    return "second_look" if state["verification"]["decision"] == "second_look" else "report"


def second_look(state: dict) -> dict:
    """Feedback loop node: second image analysis + targeted PubMed search."""
    started = time.time()
    clinical = state.get("clinical_result") or {}
    suspected = ", ".join(c.get("name", "") for c in clinical.get("possible_conditions", [])[:2])
    symptoms = ", ".join(clinical.get("symptoms", [])[:5])
    focus = f"Symptoms suggest: {suspected or 'unknown'} ({symptoms}). Re-check for subtle signs."

    image_result, errors = analyse(state["image_path"], focus=focus)
    image_result["second_look"] = True
    image_result["first_look_label"] = (state.get("image_result") or {}).get("finding_label")

    first_label = image_result["first_look_label"]
    targeted = f"{suspected.split(',')[0]} normal chest radiograph" if first_label == "normal" else \
               f"{first_label} imaging findings without symptoms"
    research, research_errors = gather_evidence({**state, "image_result": image_result}, extra_query=targeted)
    return {"image_result": image_result, "research_result": research, "second_look_done": True,
            "errors": errors + research_errors,
            "trace": step("second_look", f"re-analysed image -> {image_result.get('finding_label')}; "
                                         f"targeted search: '{targeted}'", started)}

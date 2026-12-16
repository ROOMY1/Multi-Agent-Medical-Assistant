"""
AGENT 2 - Laboratory analysis: flag values outside the reference ranges.

The FLAGGING is pure Python/Pandas (tools/lab_tool.py) -> always correct
and measurable. The LLM is only asked to describe the PATTERN
(e.g. "raised inflammatory markers").
"""
import json
import time

from agents.common import error, step
from llm import METRICS, call_llm
from tools.lab_tool import abnormal_only, flag_labs

SYSTEM = """You are the LABORATORY agent of an educational medical assistant.
You receive lab results that were ALREADY flagged by a calculator. Do not change the flags.
Describe the overall pattern in plain words.
Answer ONLY with JSON:
{"pattern": "one sentence", "inflammation_markers_raised": true/false, "notes": ["..."]}"""

INFLAMMATION_TESTS = {"wbc", "crp", "procalcitonin", "esr", "neutrophils"}


def run(state: dict) -> dict:
    started = time.time()
    try:
        flagged = flag_labs(state.get("labs") or [])
        METRICS.tool(True)
    except Exception as exc:  # noqa: BLE001
        METRICS.tool(False)
        return {"lab_result": {}, "errors": error("lab/calculator", exc),
                "trace": step("lab", "calculator failed", started, ok=False)}

    abnormal = abnormal_only(flagged)
    # deterministic signal, used by the verifier
    inflammation = any(a["test"].lower() in INFLAMMATION_TESTS and a["status"] == "HIGH" for a in abnormal)

    result = {"table": flagged.to_dict("records"), "abnormal": abnormal, "inflammation_markers_raised": inflammation}
    errors = []
    try:
        llm = call_llm("lab", SYSTEM, "FLAGGED LABS:\n" + json.dumps(flagged.to_dict("records"), default=str))
        result["pattern"] = llm.get("pattern", "")
        result["notes"] = llm.get("notes", [])
    except Exception as exc:  # noqa: BLE001  -> flags are still valid without the LLM
        result["pattern"] = f"{len(abnormal)} value(s) outside range"
        errors = error("lab", exc)

    summary = ", ".join(f"{a['test']} {a['status']}" for a in abnormal) or "all values in range"
    return {"lab_result": result, "errors": errors, "trace": step("lab", summary, started)}

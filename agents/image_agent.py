"""
AGENT 3 - Image analysis: interpret image findings.
Tools: Gemini Flash vision (tools/image_tool.py) and, if trained,
a local CNN with Grad-CAM. Fallback: if one fails, use the other.
"""
import time

from agents.common import error, step
from llm import METRICS
from tools.image_tool import gemini_vision, local_model


def analyse(image_path: str, focus: str = "") -> tuple[dict, list]:
    errors, result = [], {"sources": []}

    try:                                    # 1) multimodal LLM
        vision = gemini_vision(image_path, focus)
        METRICS.tool(True)
        result.update(vision)
        result["sources"].append("gemini-vision")
    except Exception as exc:  # noqa: BLE001
        METRICS.tool(False)
        errors += error("image/gemini", exc)

    try:                                    # 2) local CNN (optional)
        cnn = local_model(image_path)
        if cnn:
            METRICS.tool(True)
            result["cnn"] = cnn
            result["gradcam_path"] = cnn.get("gradcam_path")
            result["sources"].append("local-cnn")
            if "finding_label" not in result:       # Gemini failed -> CNN is the fallback
                result["finding_label"] = cnn["label"]
                result["confidence"] = cnn["confidence"]
                result["findings"] = [f"Local CNN predicts '{cnn['label']}'"]
    except Exception as exc:  # noqa: BLE001
        METRICS.tool(False)
        errors += error("image/cnn", exc)

    if not result["sources"]:
        result = {"finding_label": "unclear", "findings": [], "confidence": 0.0, "sources": [],
                  "note": "No image model available"}
    return result, errors


def run(state: dict) -> dict:
    started = time.time()
    result, errors = analyse(state["image_path"])
    label, conf = result.get("finding_label"), result.get("confidence")
    return {"image_result": result, "errors": errors,
            "trace": step("image", f"label={label} conf={conf} via {result['sources']}", started,
                          ok=bool(result["sources"]))}

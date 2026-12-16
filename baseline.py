"""
baseline.py - SINGLE-AGENT baseline (the brief asks us to compare against it).

One LLM call receives everything (image + symptoms + labs) and must do
all the work alone: no tools, no calculator, no PubMed, no verifier.
"""
import base64
import json
import mimetypes
import time
from pathlib import Path

import config
from llm import METRICS, call_llm

SYSTEM = """You are a single medical education assistant. Do everything yourself:
look at the image (if any), read the symptoms, flag lab values against normal adult ranges,
cite PubMed IDs if you know relevant papers, and say if you should abstain.
Answer ONLY with JSON:
{"image_label": "normal|pneumonia|benign|malignant|other|unclear|none",
 "lab_flags": {"<test name>": "LOW|HIGH|NORMAL"},
 "abstain": true/false,
 "assessment": "short educational assessment",
 "pmids": ["..."]}"""


def run_baseline(symptoms="", image_path=None, labs=None) -> dict:
    METRICS.reset()
    started = time.time()
    prompt = f"SYMPTOMS:\n{symptoms or '(none)'}\n\nLABS:\n{json.dumps(labs or [], default=str)}"
    image_b64, mime = None, "image/png"
    if image_path and config.VISION_PROVIDERS and not config.MOCK_LLM:
        image_b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
        mime = mimetypes.guess_type(image_path)[0] or "image/png"
    elif image_path:
        prompt += "\n\n(An image was supplied but this model cannot see images.)"
    try:
        answer = call_llm("baseline", SYSTEM, prompt, image_b64=image_b64, mime=mime)
    except Exception as exc:  # noqa: BLE001
        answer = {"error": str(exc), "abstain": True}
    answer["metrics"] = {**METRICS.as_dict(), "latency_s": round(time.time() - started, 2)}
    return answer

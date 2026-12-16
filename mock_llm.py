"""
mock_llm.py - FAKE LLM answers for offline testing (MOCK_LLM=1).

It lets you run the graph, the UI and the evaluation without internet
or API keys, to check that the plumbing works. The answers are simple
keyword rules, NOT real AI - never report these numbers as results.
"""
import json
import re


def _has(text, *words):
    return any(w in text for w in words)


def mock_image(image_path: str, second_look: bool) -> dict:
    name = (image_path or "").lower()
    if "pneumonia" in name or "opacity" in name or ("subtle" in name and second_look):
        return {"modality": "chest x-ray", "finding_label": "pneumonia",
                "findings": ["Patchy opacity in the right lower zone"], "image_quality": "good", "confidence": 0.74}
    if "malignant" in name:
        return {"modality": "histology", "finding_label": "malignant",
                "findings": ["Pleomorphic nuclei, disorganised architecture"], "image_quality": "good", "confidence": 0.7}
    return {"modality": "chest x-ray", "finding_label": "normal",
            "findings": ["Clear lung fields, no consolidation"], "image_quality": "good", "confidence": 0.66}


def mock_answer(task: str, user: str) -> dict:
    text = user.lower()

    if task == "orchestrator":
        return {"run_image": True, "run_clinical": True, "run_lab": True,
                "focus": "Is there evidence of an infection?", "notes": "mock plan"}

    if task == "clinical":
        respiratory = _has(text, "cough") and _has(text, "fever")
        conditions = [{"name": "Community-acquired pneumonia", "likelihood": "high", "why": "fever + cough"}] \
            if respiratory else [{"name": "Non-specific complaint", "likelihood": "low", "why": "few symptoms"}]
        return {"symptoms": re.findall(r"fever|cough|shortness of breath|chest pain|fatigue|tired", text),
                "duration": "unknown", "history": [], "red_flags": ["shortness of breath"] if "shortness" in text else [],
                "possible_conditions": conditions, "expects_abnormal_image": respiratory,
                "search_terms": "community acquired pneumonia chest radiograph" if respiratory else "fatigue evaluation"}

    if task == "lab":
        return {"pattern": "Raised inflammatory markers" if '"high"' in text else "No major abnormality",
                "notes": []}

    if task == "research":
        ids = re.findall(r'"pmid": "(\d+)"', user)
        return {"evidence": [{"pmid": i, "supports": "case findings"} for i in ids[:3]],
                "evidence_strength": "moderate" if ids else "none"}

    if task == "verifier":
        checks = json.loads(user.split("AUTOMATIC CHECKS:\n", 1)[1].split("\n\n", 1)[0])
        conflicts = ["Image and symptoms disagree"] if checks["image_symptom_conflict"] else []
        return {"agreements": [] if conflicts else ["Modalities are consistent"], "conflicts": conflicts,
                "uncertainties": ["Synthetic case", "Image and clinical data are not truly paired"],
                "most_supported_hypothesis": "see clinical agent", "confidence": 0.4 if conflicts else 0.72}

    if task == "report":
        return {"summary": "Mock summary: findings are consistent across modalities (offline test mode)."}

    if task == "baseline":
        respiratory = _has(text, "cough") and _has(text, "fever")
        return {"image_label": "pneumonia" if respiratory else "normal",
                "lab_flags": [], "abstain": False, "assessment": "mock single-agent answer", "pmids": []}

    return {}

"""
TOOL 4 - Medical image analysis.

  1st choice: Gemini Flash (multimodal LLM) describes the image.
  2nd       : local CNN + Grad-CAM (only if you trained it).
Both can run together; the image agent then compares them.
"""
import base64
import mimetypes
import tempfile
from pathlib import Path

import config
from llm import call_llm
from tools import local_cnn

VISION_SYSTEM = """You are a radiology/pathology teaching assistant for a university project.
Look at the medical image (chest X-ray or histology slide) and describe VISIBLE findings only.
Do not give a diagnosis to a patient. Be honest about image quality and uncertainty.
Answer ONLY with JSON:
{"modality": "chest x-ray | histology | other",
 "finding_label": "normal | pneumonia | benign | malignant | other | unclear",
 "findings": ["short visible finding", "..."],
 "image_quality": "good | limited | poor",
 "confidence": 0.0-1.0}"""


def encode_image(path: str):
    mime = mimetypes.guess_type(path)[0] or "image/png"
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return data, mime


def gemini_vision(path: str, focus: str = "") -> dict:
    if config.MOCK_LLM:                       # offline test mode
        from mock_llm import mock_image
        return mock_image(path, second_look=bool(focus))
    image_b64, mime = encode_image(path)
    prompt = "Analyse this medical image."
    if focus:
        prompt += f"\nSECOND LOOK requested by the verifier. Pay special attention to: {focus}"
    return call_llm("image", VISION_SYSTEM, prompt, image_b64=image_b64, mime=mime)


def local_model(path: str) -> dict | None:
    if not local_cnn.is_available():
        return None
    out = Path(tempfile.gettempdir()) / f"gradcam_{Path(path).stem}.png"
    return local_cnn.predict_with_gradcam(path, str(out))

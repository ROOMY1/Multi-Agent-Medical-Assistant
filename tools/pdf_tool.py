"""
TOOL 3 - Read a PDF lab / clinical report (pypdf, no LLM).
The text goes to the clinical agent; lab lines like
"CRP 48 mg/L" are also parsed into a lab table.
"""
import re

from pypdf import PdfReader

from tools.lab_tool import load_reference_table


def read_pdf_text(path: str, max_chars: int = 6000) -> str:
    reader = PdfReader(path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return text[:max_chars]


def extract_labs_from_text(text: str) -> list[dict]:
    """Find lines like 'WBC: 14.2 10^9/L' or 'CRP 48 mg/L' for tests we know."""
    ref = load_reference_table()
    names = []
    for _, row in ref.iterrows():
        names += [row["test"]] + [a for a in str(row["aliases"]).split("|") if a]
    names = sorted(set(names), key=len, reverse=True)       # longest first: "WBC count" before "WBC"

    labs, seen = [], set()
    for line in text.splitlines():
        for name in names:
            pattern = rf"\b{re.escape(name)}\b\s*[:=]?\s*(-?\d+(?:\.\d+)?)\s*([^\s\d,;]*)"
            match = re.search(pattern, line, flags=re.IGNORECASE)
            if match and name.lower() not in seen:
                labs.append({"test": name, "value": float(match.group(1)), "unit": match.group(2) or None,
                             "low": None, "high": None})
                seen.add(name.lower())
                break
    return labs

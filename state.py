"""
state.py - the SHARED STATE that every agent reads and writes.

Think of it as one Python dict that travels through the graph.
Each agent returns only the keys it changed; LangGraph merges them.
`trace` and `errors` use `operator.add`, so when 3 agents run in
parallel their lists are concatenated instead of overwriting each other.
"""
import operator
from typing import Annotated, Optional, TypedDict


class AssistantState(TypedDict, total=False):
    # ---------- inputs (from the UI) ----------
    symptoms: str
    image_path: Optional[str]
    labs: list            # [{"test","value","unit","low","high"}, ...]
    pdf_path: Optional[str]
    pdf_text: str

    # ---------- orchestrator ----------
    plan: dict            # {"run_image": bool, "run_clinical": bool, "run_lab": bool, "notes": str}

    # ---------- specialised agents ----------
    image_result: dict
    clinical_result: dict
    lab_result: dict
    research_result: dict
    verification: dict

    # ---------- control flow ----------
    second_look_done: bool
    verify_rounds: int

    # ---------- output ----------
    report_markdown: str
    decision: str         # "report" | "abstain"

    # ---------- logs (lists are ADDED together) ----------
    trace: Annotated[list, operator.add]
    errors: Annotated[list, operator.add]

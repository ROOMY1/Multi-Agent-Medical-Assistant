"""
AGENT 6 - Report: consolidate VERIFIED results into one educational report.

Python builds the fixed sections (tables, links, disclaimer) so nothing
important can be lost; the LLM only writes the short summary paragraph.
If the verifier said "abstain", the report says so and gives no hypothesis.
"""
import json
import time

import config
from agents.common import error, step
from llm import call_llm

SYSTEM = """You are the REPORT agent of an educational medical assistant (student project).
Write a short, clear summary (4-6 sentences) for a medical student, based ONLY on the verified data.
Mention uncertainty. Do not present it as a diagnosis. Do not add references.
Answer ONLY with JSON: {"summary": "..."}"""


def _lab_table(lab: dict) -> str:
    rows = lab.get("table") or []
    if not rows:
        return "_No laboratory values supplied._"
    icon = {"HIGH": "🔺 HIGH", "LOW": "🔻 LOW", "NORMAL": "✅ normal", "UNKNOWN": "❔ unknown"}
    lines = ["| Test | Value | Unit | Range | Flag |", "|---|---|---|---|---|"]
    for r in rows:
        rng = f"{r['low']} – {r['high']}" if r.get("low") is not None else "n/a"
        lines.append(f"| {r['test']} | {r['value']} | {r['unit'] or ''} | {rng} | {icon.get(r['status'], r['status'])} |")
    return "\n".join(lines)


def _evidence(research: dict) -> str:
    articles = {a["pmid"]: a for a in research.get("articles", [])}
    if not research.get("evidence"):
        return "_No supporting literature retrieved._"
    lines = []
    for e in research["evidence"]:
        a = articles.get(str(e["pmid"]), {})
        lines.append(f"- [{a.get('title', 'PMID ' + str(e['pmid']))}]({a.get('url', '')}) "
                     f"— {a.get('journal', '')} {a.get('year', '')} · _{e.get('supports', '')}_")
    return "\n".join(lines)


def run(state: dict) -> dict:
    started = time.time()
    verification = state.get("verification") or {"decision": "abstain",
                                                  "uncertainties": ["No analysable input was provided."]}
    decision = verification.get("decision", "abstain")
    image, clinical = state.get("image_result") or {}, state.get("clinical_result") or {}
    lab, research = state.get("lab_result") or {}, state.get("research_result") or {}
    errors = []

    if decision == "abstain":
        summary = ("**The system abstains from giving a preliminary assessment.** The available data is "
                   "incomplete or contradictory, so any conclusion would be a guess. More information "
                   "(e.g. imaging, lab tests or a clinician's examination) is needed.")
    else:
        verified = {"image": {k: image.get(k) for k in ("finding_label", "findings", "confidence")},
                    "clinical": clinical.get("possible_conditions"), "red_flags": clinical.get("red_flags"),
                    "lab_pattern": lab.get("pattern"), "abnormal_labs": lab.get("abnormal"),
                    "verifier": {k: verification.get(k) for k in
                                 ("agreements", "conflicts", "uncertainties", "most_supported_hypothesis", "confidence")}}
        try:
            summary = call_llm("report", SYSTEM, json.dumps(verified, default=str)).get("summary", "")
        except Exception as exc:  # noqa: BLE001
            errors = error("report", exc)
            summary = f"Most supported hypothesis: {verification.get('most_supported_hypothesis', 'n/a')}."

    findings = "\n".join(f"- {f}" for f in image.get("findings", [])) or "_No image analysed._"
    if image.get("second_look"):
        findings += (f"\n- 🔁 *Second look requested by the verifier "
                     f"(first look: {image.get('first_look_label')}, second: {image.get('finding_label')})*")
    if image.get("cnn"):
        findings += f"\n- Local CNN: **{image['cnn']['label']}** ({image['cnn']['confidence']:.0%})"

    conditions = "\n".join(f"- {c.get('name')} — likelihood *{c.get('likelihood')}*: {c.get('why', '')}"
                           for c in clinical.get("possible_conditions", [])) or "_No symptom text analysed._"
    red_flags = clinical.get("red_flags") or []
    uncertainty = "\n".join(f"- {u}" for u in (verification.get("uncertainties") or []) +
                            [f"⚠️ Conflict: {c}" for c in (verification.get("conflicts") or [])]) or "- none reported"
    confidence = verification.get("confidence")

    md = f"""# 🩺 Educational Assessment Report
> ⚠️ {config.DISCLAIMER}

**Decision:** {"✅ Preliminary assessment" if decision == "report" else "⛔ ABSTAIN"}
{f"· **Verifier confidence:** {float(confidence):.0%}" if isinstance(confidence, (int, float)) else ""}

## Summary
{summary}

## 🖼️ Image findings
{findings}

## 🗣️ Clinical analysis
{conditions}

{("**Red flags:** " + ", ".join(red_flags)) if red_flags else ""}

## 🧪 Laboratory flags
{lab.get('pattern', '')}

{_lab_table(lab)}

## 📚 Evidence (PubMed)
{_evidence(research)}

## ❓ Uncertainty
{uncertainty}
"""
    return {"report_markdown": md, "decision": decision, "errors": errors,
            "trace": step("report", f"decision={decision}", started)}

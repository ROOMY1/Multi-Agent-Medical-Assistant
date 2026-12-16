"""
app.py - Gradio UI (same style as Section 03: gr.Interface + launch()).

Run:  python app.py      -> opens http://127.0.0.1:7860
"""
import json
from pathlib import Path

import gradio as gr
import pandas as pd

import config
from graph import run_assistant
from report_pdf import markdown_to_pdf

ROOT = Path(__file__).resolve().parent
LAB_HEADERS = ["test", "value", "unit", "low", "high"]


def assess(symptoms, image_path, labs_df, pdf_file):
    """Called by Gradio when the user clicks Submit."""
    labs = []
    if isinstance(labs_df, pd.DataFrame):
        labs = labs_df.replace("", None).to_dict("records")

    state = run_assistant(symptoms=symptoms, image_path=image_path, labs=labs,
                          pdf_path=pdf_file if pdf_file else None)

    trace = pd.DataFrame(state.get("trace", []))
    gradcam = (state.get("image_result") or {}).get("gradcam_path")
    pdf_path = markdown_to_pdf(state["report_markdown"], gradcam)
    details = {"metrics": state["metrics"],
               "verification_checks": (state.get("verification") or {}).get("checks"),
               "errors": state.get("errors", [])}
    return state["report_markdown"], trace, gradcam, json.dumps(details, indent=2, default=str), pdf_path


def load_examples():
    """Turn data/synthetic_cases.json into clickable examples."""
    cases = json.loads((ROOT / "data" / "synthetic_cases.json").read_text(encoding="utf-8"))
    examples = []
    for c in cases:
        image = str(ROOT / c["image_file"]) if c.get("image_file") and (ROOT / c["image_file"]).exists() else None
        df = pd.DataFrame(c["labs"] or [{}], columns=LAB_HEADERS)
        examples.append([c["symptoms"], image, df, None])
    return examples


symptoms_input = gr.Textbox(label="Patient symptoms / history", lines=5,
                            info="Free text, e.g. 'fever and cough for 4 days, smoker'")
image_input = gr.Image(label="Medical image (chest X-ray or histology)", type="filepath")
labs_input = gr.Dataframe(label="Laboratory values (leave low/high empty to use the default ranges)",
                          headers=LAB_HEADERS, row_count=5, value=pd.DataFrame([[""] * 5] * 5, columns=LAB_HEADERS))
pdf_input = gr.File(label="Optional PDF report", file_types=[".pdf"], type="filepath")

report_output = gr.Markdown(label="Educational assessment")
trace_output = gr.Dataframe(label="Agent trace (who did what)")
gradcam_output = gr.Image(label="Grad-CAM heatmap (only if the local CNN is trained)")
details_output = gr.Code(label="Metrics, verification checks & errors", language="json")
pdf_output = gr.File(label="Download report (PDF)")

view = gr.Interface(
    fn=assess,
    title="🩺 Multi-Agent Intelligent Medical Assistant (educational)",
    description=f"**{config.DISCLAIMER}**  \nOrchestrator → image / clinical / lab agents → research (PubMed) → "
                "verifier (with second-look loop) → report.",
    inputs=[symptoms_input, image_input, labs_input, pdf_input],
    outputs=[report_output, trace_output, gradcam_output, details_output, pdf_output],
    examples=load_examples(),
    flagging_mode="never",
)

if __name__ == "__main__":
    import os
    import sys
    if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:   # on Colab: public link
        view.launch(share=True, debug=True)
    else:
        view.launch(inbrowser=True)

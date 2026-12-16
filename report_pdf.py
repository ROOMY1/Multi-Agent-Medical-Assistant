"""
report_pdf.py - turn the final report into a downloadable PDF (ReportLab).
We keep it simple: headings, paragraphs and bullet lines.
"""
import re
import tempfile
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer

EMOJI = re.compile(r"[\U0001F000-\U0001FFFF☀-➿️⭐⏳❓❔]")


def _clean(text: str) -> str:
    text = EMOJI.sub("", text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"_(.+?)_", r"<i>\1</i>", text)
    text = re.sub(r"\[(.+?)\]\((.+?)\)", r'<link href="\2" color="blue">\1</link>', text)
    return text.strip()


def markdown_to_pdf(markdown: str, gradcam_path: str | None = None) -> str:
    styles = getSampleStyleSheet()
    out = Path(tempfile.gettempdir()) / "medical_assistant_report.pdf"
    story = []
    for line in markdown.splitlines():
        if not line.strip() or set(line.strip()) <= set("|-"):
            continue
        if line.startswith("# "):
            story.append(Paragraph(_clean(line[2:]), styles["Title"]))
        elif line.startswith("## "):
            story.append(Spacer(1, 6))
            story.append(Paragraph(_clean(line[3:]), styles["Heading2"]))
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            story.append(Paragraph(_clean("   |   ".join(cells)), styles["Code"]))
        else:
            story.append(Paragraph(_clean(line.lstrip("> ")), styles["BodyText"]))
    if gradcam_path and Path(gradcam_path).exists():
        story += [Spacer(1, 8), Paragraph("Grad-CAM heatmap", styles["Heading2"]), Image(gradcam_path, 200, 200)]
    SimpleDocTemplate(str(out), pagesize=A4, title="Educational Assessment Report").build(story)
    return str(out)

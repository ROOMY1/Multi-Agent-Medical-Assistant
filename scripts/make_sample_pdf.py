"""Create a SYNTHETIC lab report PDF to test the PDF input (data/sample_lab_report.pdf)."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parent.parent / "data" / "sample_lab_report.pdf"

LINES = [
    "SYNTHETIC LABORATORY REPORT - for testing only (not a real patient)",
    "Patient: Test Patient 001     Age: 61     Sex: M",
    "Clinical notes: fever and cough for 5 days, shortness of breath.",
    "",
    "WBC: 16.3 10^9/L",
    "Neutrophils: 13.1 10^9/L",
    "CRP: 95 mg/L",
    "Procalcitonin: 1.4 ng/mL",
    "Hemoglobin: 13.8 g/dL",
    "Sodium: 132 mmol/L",
    "Creatinine: 1.1 mg/dL",
]

c = canvas.Canvas(str(OUT), pagesize=A4)
y = 800
for line in LINES:
    c.drawString(60, y, line)
    y -= 22
c.save()
print("saved", OUT)

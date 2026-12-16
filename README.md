# 🩺 Multi-Agent Intelligent Medical Assistant (Educational)

**Professional Training AI 2 — Project 01 (Agentic AI series)**
Student: Abdelrahman Islam · Reg. No. 231012862 · Arab Academy

> ⚠️ **Educational prototype — NOT a medical diagnosis.** Uses public (MedMNIST) and synthetic data only.
> Image and clinical datasets are **not paired**: every test case is an explicitly labelled *synthetic scenario*.

The assistant analyses **medical images, symptom text, lab values and PDF reports**, and produces a
preliminary *educational* assessment with **image findings, lab flags, PubMed evidence links and uncertainty**
(+ optional Grad-CAM heatmap). It **abstains** when the data is incomplete or contradictory.

---

## 1. Architecture

```mermaid
graph TD
  START([start]) --> O[Orchestrator]
  O -.->|image given| I[Image agent]
  O -.->|symptoms given| C[Clinical agent]
  O -.->|labs given| L[Lab agent]
  O -.->|nothing to analyse| R
  I --> RS[Research agent]
  C --> RS
  L --> RS
  RS --> V[Verifier]
  V -.->|image vs symptoms conflict| S[Second look: image again + targeted PubMed]
  S --> V
  V -.->|ok or abstain| R[Report agent]
  R --> END([end])
```

| Agent | Responsibility | Tools / models |
|---|---|---|
| **Orchestrator** | Plans tasks, routes agents, manages state | Groq GPT-OSS (LLM) + LangGraph · PDF reader tool |
| **Image** | Interprets image findings | Gemini Flash vision · optional local CNN + Grad-CAM (PyTorch) |
| **Clinical** | Extracts symptoms, history, red flags | LLM + local knowledge retrieval |
| **Lab** | Flags values outside the supplied reference ranges | Python/Pandas calculator (+ LLM for the pattern) |
| **Research** | Retrieves published evidence | PubMed E-utilities (cached) |
| **Verifier** | Resolves conflicts, flags uncertainty, decides to abstain | Validation functions + LLM |
| **Report** | Consolidates verified results | LLM + Markdown + ReportLab PDF |

**Requirement checklist**

| Requirement | Where |
|---|---|
| ≥ 4 specialised agents + orchestrator | 6 agents + orchestrator (`agents/`) |
| 3 data modalities | image, text (symptoms + PDF), tabular labs |
| ≥ 4 callable tools | lab calculator, PubMed, PDF reader, knowledge retrieval, Gemini vision, local CNN |
| Shared state | `state.py` (`AssistantState`, reducers for parallel agents) |
| Conditional routing | `route_after_plan`, `route_after_verify` in `graph.py` |
| Verification feedback loop | `verifier → second_look → verifier` |
| Retry & fallback | `llm.py` (retry with rate-limit back-off; Groq gpt-oss-120b → Gemini → Groq gpt-oss-20b → OpenRouter → Ollama), PubMed retry, CNN fallback for images |
| Interactive UI | `app.py` (Gradio) |
| Baseline comparison + metrics | `baseline.py`, `evaluate.py` |

Dynamic behaviour (from the brief): if the image disagrees with the symptoms, the verifier asks for a **second
image analysis** and a **targeted literature search**. If the conflict remains or evidence is insufficient,
the report **abstains**.

---

## 2. Run it

**Easiest: Google Colab** — open `Project01_Colab.ipynb`, add `GROQ_API_KEY` and `GEMINI_API_KEY` in Colab *Secrets*, run the cells in order. The last cell gives a public Gradio link.

**Locally (uv, like Section 02)**

```bash
uv venv --python 3.12
# Windows: .venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
uv pip install -r requirements.txt

copy .env.example .env        # (macOS/Linux: cp .env.example .env) then paste your free keys
python scripts/download_samples.py   # real labelled X-rays from MedMNIST
python scripts/train_cnn.py          # optional: local CNN + Grad-CAM (~ a few minutes on CPU)
python app.py                         # opens the Gradio UI
```

Free keys: [Groq](https://console.groq.com/keys) · [Google AI Studio](https://aistudio.google.com/apikey) ·
[OpenRouter](https://openrouter.ai/keys) · local runtime [Ollama](https://ollama.com/). **`.env` is in `.gitignore` — never commit keys.**

Offline test (no keys): `MOCK_LLM=1 python app.py` and `pytest -q`.

---

## 3. Evaluation

### Results (run on Google Colab T4, 16 Dec 2026 — Groq `gpt-oss-120b` / `gpt-oss-20b`, Gemini `gemini-3.5-flash-lite`)

| system | image F1 (cases) | lab flag accuracy | abstention accuracy | citation correctness | avg latency (s) | avg tokens | avg LLM calls | tool-call success |
|---|---|---|---|---|---|---|---|---|
| **multi-agent** | 0.444 | **1.00** | **0.90** | **1.00** | 18.45 | 5329 | 6.6 | 1.00 |
| single-agent baseline | 0.625 | 1.00 | 0.60 | 1.00 | 4.86 | 1008 | 1 | n/a |

- **Image agent macro-F1 on 20 labelled PneumoniaMNIST X-rays (Gemini vision):** 0.608
- **Local CNN (trained in Colab, 5 epochs) — PneumoniaMNIST test macro-F1:** 0.872
- Full per-case table: [`results/summary.md`](results/summary.md) · raw CSV: [`results/eval_cases.csv`](results/eval_cases.csv) · Grad-CAM example: [`results/gradcam_example.png`](results/gradcam_example.png)

**What the numbers say (honest reading)**

- ✅ **Abstention is the big win** (0.90 vs 0.60). The verifier + validation functions correctly refused the
  incomplete cases (text only, image only) and the contradictory "abnormal X-ray but healthy patient" case after a
  second look. The single agent answered confidently in all of them.
- ✅ Lab flags and citations are correct by construction (Pandas calculator, PMIDs only from the PubMed tool).
- ⚠️ **Image F1 is lower for the multi-agent system on the 10 cases.** The general vision LLM (Gemini lite) is weak on
  small 224×224 MedMNIST X-rays (F1 0.608), while the task-specific CNN reaches 0.872. The image agent currently trusts
  the LLM label first and the CNN only as a fallback — preferring the CNN for chest X-rays is the clear next improvement.
- ⚠️ Cost: the multi-agent system is ~4× slower and uses ~5× more tokens than the single agent (more calls + a
  verification loop). On free tiers this also means more rate-limit hits; the retry/fallback logic handled them
  (0 failed runs in the final evaluation).
- Only 10 synthetic scenarios → the numbers show behaviour, not clinical validity.

### Reproduce

```bash
python evaluate.py --images 20 --pause 20
```

Runs the 10 synthetic cases (`data/synthetic_cases.json`) through **both** the multi-agent system and the
**single-agent baseline** and writes `results/summary.md`:

- image classification macro-F1 (cases + labelled PneumoniaMNIST images)
- lab flag accuracy
- evidence citation correctness (cited PMIDs checked against PubMed)
- abstention accuracy on incomplete / contradictory cases
- latency, token usage, number of LLM calls, tool-call success rate

---

## 4. Project structure

```
app.py               Gradio UI
graph.py             LangGraph wiring (nodes, edges, conditional routing, loop)
state.py             shared state
llm.py               one LLM function: retry, fallback, JSON, metrics
config.py            keys, endpoints, models
baseline.py          single-agent baseline
evaluate.py          metrics + comparison
report_pdf.py        PDF export
mock_llm.py          fake answers for offline tests
agents/              orchestrator, image, clinical, lab, research, verifier(+second look), report
tools/               lab_tool, pubmed_tool, pdf_tool, knowledge_tool, image_tool, local_cnn
data/                reference ranges, knowledge base, synthetic cases, sample PDF
scripts/             download_samples.py, train_cnn.py, make_sample_pdf.py
tests/               offline pytest suite
```

## 5. References

- LangGraph docs — https://langchain-ai.github.io/langgraph/
- Groq OpenAI-compatible API — https://console.groq.com/docs/openai
- Gemini OpenAI compatibility — https://ai.google.dev/gemini-api/docs/openai
- NCBI E-utilities — https://www.ncbi.nlm.nih.gov/books/NBK25501/
- MedMNIST v2 (Yang et al., 2023, *Scientific Data*) — https://medmnist.com/
- Grad-CAM (Selvaraju et al., 2017) — https://arxiv.org/abs/1610.02391
- Gradio docs — https://www.gradio.app/docs

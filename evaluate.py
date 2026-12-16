"""
evaluate.py - Multi-agent system vs single-agent baseline.

Metrics required by the brief:
  * image classification F1 (on labelled images)
  * lab flag accuracy
  * evidence citation correctness  (do the cited PMIDs really exist?)
  * abstention on incomplete / contradictory cases
  * latency, token usage, tool-call success rate

Run:
  python evaluate.py               # synthetic cases, both systems
  python evaluate.py --images 20   # also image F1 on 20 labelled X-rays
Results -> results/eval_cases.csv and results/summary.md
"""
import argparse
import csv
import json
import time
from pathlib import Path

import pandas as pd
import requests

from baseline import run_baseline
from graph import run_assistant

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


# ---------------------------------------------------------------- metric helpers
def macro_f1(y_true, y_pred, classes=("normal", "pneumonia")):
    scores = []
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
    return round(sum(scores) / len(scores), 3) if y_true else None


def lab_accuracy(expected: dict, predicted: dict):
    if not expected:
        return None
    pred = {k.lower(): str(v).upper() for k, v in (predicted or {}).items()}
    hits = sum(pred.get(test.lower()) == status for test, status in expected.items())
    return hits / len(expected)


_pmid_cache = {}


def pmids_exist(pmids):
    """Citation correctness: fraction of cited PMIDs that PubMed really knows."""
    pmids = [str(p) for p in pmids if str(p).strip()]
    if not pmids:
        return None
    unknown = [p for p in pmids if p not in _pmid_cache]
    if unknown:
        try:
            data = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                                params={"db": "pubmed", "id": ",".join(unknown), "retmode": "json"},
                                timeout=15).json().get("result", {})
            for p in unknown:
                _pmid_cache[p] = p in data and "error" not in data[p]
        except Exception:  # noqa: BLE001
            return None
    return sum(_pmid_cache[p] for p in pmids) / len(pmids)


# ---------------------------------------------------------------- runs
def evaluate_cases(cases, pause=0.0):
    """pause = seconds to wait between cases, so free-tier rate limits (tokens/minute) can refill."""
    rows, error_log = [], []
    for i, case in enumerate(cases):
        if i and pause:
            time.sleep(pause)
        image = str(ROOT / case["image_file"]) if case.get("image_file") else None
        if image and not Path(image).exists():
            print(f"  ! missing {case['image_file']} - run scripts/download_samples.py; skipping image")
            image = None
        print(f"- {case['id']}")

        # multi-agent
        state = run_assistant(case["symptoms"], image, case["labs"])
        error_log += [{"case": case["id"], "system": "multi-agent", **e} for e in state.get("errors", [])]
        lab_table = (state.get("lab_result") or {}).get("table", [])
        evidence = (state.get("research_result") or {}).get("evidence", [])
        m = state["metrics"]
        rows.append({
            "case": case["id"], "system": "multi-agent",
            "image_true": case.get("image_label") if image else None,
            "image_pred": (state.get("image_result") or {}).get("finding_label") if image else None,
            "lab_acc": lab_accuracy(case["expected_flags"], {r["test"]: r["status"] for r in lab_table}),
            "abstain_expected": case["should_abstain"], "abstained": state.get("decision") == "abstain",
            "citation_correct": pmids_exist([e["pmid"] for e in evidence]),
            "second_look": bool(state.get("second_look_done")),
            "latency_s": m["latency_s"], "tokens": m["total_tokens"], "llm_calls": m["llm_calls"],
            "tool_success": m["tool_success_rate"], "errors": len(state.get("errors", [])),
        })

        # single-agent baseline
        base = run_baseline(case["symptoms"], image, case["labs"])
        if "error" in base:
            error_log.append({"case": case["id"], "system": "single-agent", "error": base["error"][:300]})
        bm = base["metrics"]
        rows.append({
            "case": case["id"], "system": "single-agent",
            "image_true": case.get("image_label") if image else None,
            "image_pred": base.get("image_label") if image else None,
            "lab_acc": lab_accuracy(case["expected_flags"], base.get("lab_flags")),
            "abstain_expected": case["should_abstain"], "abstained": bool(base.get("abstain")),
            "citation_correct": pmids_exist(base.get("pmids", [])),
            "second_look": False,
            "latency_s": bm["latency_s"], "tokens": bm["total_tokens"], "llm_calls": bm["llm_calls"],
            "tool_success": None, "errors": int("error" in base),
        })
    return pd.DataFrame(rows), error_log


def evaluate_images(n):
    """Image F1 on labelled X-rays: image agent (Gemini/CNN) only."""
    from agents.image_agent import analyse
    labels_file = ROOT / "data" / "labeled_images" / "labels.csv"
    if not labels_file.exists():
        print("No labelled images - run scripts/download_samples.py first")
        return None
    with open(labels_file) as f:
        rows = list(csv.DictReader(f))[:n]
    y_true, y_pred = [], []
    for r in rows:
        result, _ = analyse(str(labels_file.parent / r["file"]))
        y_true.append(r["label"])
        y_pred.append(result.get("finding_label", "unclear"))
    return macro_f1(y_true, y_pred), len(rows)


def summarise(df, image_f1=None):
    lines = ["# Evaluation summary", "", "> Synthetic, explicitly-labelled scenarios. Educational prototype.", ""]
    table = []
    for system, g in df.groupby("system", sort=False):
        imgs = g.dropna(subset=["image_true"])
        table.append({
            "system": system,
            "image F1 (cases)": macro_f1(list(imgs["image_true"]), list(imgs["image_pred"])),
            "lab flag accuracy": round(g["lab_acc"].dropna().mean(), 3),
            "abstention accuracy": round((g["abstain_expected"] == g["abstained"]).mean(), 3),
            "citation correctness": round(g["citation_correct"].dropna().mean(), 3)
            if g["citation_correct"].notna().any() else "n/a (no citations)",
            "avg latency (s)": round(g["latency_s"].mean(), 2),
            "avg tokens": int(g["tokens"].mean()),
            "avg LLM calls": round(g["llm_calls"].mean(), 1),
            "tool-call success": round(g["tool_success"].dropna().mean(), 3)
            if g["tool_success"].notna().any() else "n/a (no tools)",
        })
    lines.append(pd.DataFrame(table).to_markdown(index=False))
    if image_f1:
        lines += ["", f"**Image agent macro-F1 on {image_f1[1]} labelled PneumoniaMNIST X-rays:** {image_f1[0]}"]
    lines += ["", "## Per case", "", df.to_markdown(index=False)]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=0, help="also compute image F1 on N labelled images")
    parser.add_argument("--cases", default="data/synthetic_cases.json")
    parser.add_argument("--pause", type=float, default=20, help="seconds between cases (free-tier rate limits)")
    args = parser.parse_args()

    cases = json.loads((ROOT / args.cases).read_text(encoding="utf-8"))
    df, error_log = evaluate_cases(cases, pause=args.pause)
    image_f1 = evaluate_images(args.images) if args.images else None

    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "eval_cases.csv", index=False)
    (RESULTS / "errors.json").write_text(json.dumps(error_log, indent=1, default=str), encoding="utf-8")
    summary = summarise(df, image_f1)
    (RESULTS / "summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary.split("## Per case")[0])


if __name__ == "__main__":
    main()

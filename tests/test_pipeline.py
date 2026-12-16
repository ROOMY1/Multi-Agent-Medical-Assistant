"""
Offline tests (no internet, no keys): run with   pytest -q
They use MOCK_LLM and a fake PubMed, so they only test the PLUMBING
(routing, loop, abstention, lab flags), not the AI quality.
"""
import os
import sys
from pathlib import Path

os.environ["MOCK_LLM"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402
from PIL import Image  # noqa: E402

import agents.research_agent as research_agent  # noqa: E402
from graph import run_assistant  # noqa: E402
from tools.lab_tool import flag_labs  # noqa: E402

FAKE_ARTICLES = [{"pmid": "123", "title": "Fake CAP review", "journal": "Test J", "year": "2024",
                  "url": "https://pubmed.ncbi.nlm.nih.gov/123/"}]


@pytest.fixture(autouse=True)
def fake_pubmed(monkeypatch):
    monkeypatch.setattr(research_agent, "search_pubmed", lambda q, max_results=3: FAKE_ARTICLES)


@pytest.fixture
def make_image(tmp_path):
    def _make(name):
        path = tmp_path / name
        Image.new("L", (64, 64), 100).save(path)
        return str(path)
    return _make


def agents_called(state):
    return [t["agent"] for t in state["trace"]]


def test_lab_flags_default_and_supplied_ranges():
    df = flag_labs([{"test": "Hb", "value": 9}, {"test": "WBC", "value": 11.5, "low": 4.5, "high": 11.0},
                    {"test": "Unknown test", "value": 3}])
    assert df["status"].tolist() == ["LOW", "HIGH", "UNKNOWN"]
    assert df["range_source"].tolist() == ["local table", "supplied", "none"]


def test_consistent_case_reports(make_image):
    s = run_assistant("fever and cough for 4 days", make_image("pneumonia_x.png"),
                      [{"test": "WBC", "value": 15}, {"test": "CRP", "value": 80}])
    assert s["decision"] == "report"
    assert "second_look" not in agents_called(s)
    assert {"image", "clinical", "lab", "research", "verifier", "report"} <= set(agents_called(s))


def test_conflict_triggers_second_look_then_resolves(make_image):
    # "subtle" image: normal on first look, pneumonia on the second look (mock rule)
    s = run_assistant("fever and cough, chills", make_image("subtle_x.png"), [{"test": "CRP", "value": 90}])
    assert agents_called(s).count("verifier") == 2
    assert "second_look" in agents_called(s)
    assert s["decision"] == "report"


def test_conflict_that_persists_abstains(make_image):
    s = run_assistant("fever and cough", make_image("normal_x.png"), [{"test": "CRP", "value": 90}])
    assert "second_look" in agents_called(s)
    assert s["decision"] == "abstain"


def test_incomplete_case_abstains():
    s = run_assistant("I feel tired")
    assert s["decision"] == "abstain"
    assert "image" not in agents_called(s)


def test_empty_input_goes_straight_to_report():
    s = run_assistant("")
    assert agents_called(s) == ["orchestrator", "report"]
    assert s["decision"] == "abstain"


def test_pdf_input_adds_labs():
    pdf = Path(__file__).resolve().parent.parent / "data" / "sample_lab_report.pdf"
    s = run_assistant("", None, [], str(pdf))
    tests = [r["test"] for r in s["lab_result"]["table"]]
    assert "CRP" in tests and "WBC" in tests

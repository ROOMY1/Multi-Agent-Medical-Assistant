"""
graph.py - connects the agents with LangGraph.
Docs: https://langchain-ai.github.io/langgraph/

            ┌──────────────┐
  START ──► │ orchestrator │──(conditional: which inputs exist?)──┐
            └──────────────┘                                      │
        ┌──────────────┬──────────────┬───────────────────────────┘
        ▼              ▼              ▼            (run in PARALLEL)
     image         clinical          lab
        └──────────────┴──────┬───────┘
                              ▼
                          research ──► verifier ──(conflict?)──► second_look ─┐
                                          ▲                                   │
                                          └───────────────────────────────────┘
                                          │ (ok / abstain)
                                          ▼
                                        report ──► END
"""
import time

from langgraph.graph import END, START, StateGraph

from agents import (clinical_agent, image_agent, lab_agent, orchestrator, report_agent,
                    research_agent, verifier_agent)
from llm import METRICS
from state import AssistantState


def build_graph():
    g = StateGraph(AssistantState)

    # 1) nodes = agents
    g.add_node("orchestrator", orchestrator.run)
    g.add_node("image", image_agent.run)
    g.add_node("clinical", clinical_agent.run)
    g.add_node("lab", lab_agent.run)
    g.add_node("research", research_agent.run)
    g.add_node("verifier", verifier_agent.run)
    g.add_node("second_look", verifier_agent.second_look)
    g.add_node("report", report_agent.run)

    # 2) edges = who talks to whom
    g.add_edge(START, "orchestrator")
    g.add_conditional_edges("orchestrator", orchestrator.route_after_plan,
                            ["image", "clinical", "lab", "report"])
    for name in ("image", "clinical", "lab"):
        g.add_edge(name, "research")          # research waits for the agents that ran
    g.add_edge("research", "verifier")
    g.add_conditional_edges("verifier", verifier_agent.route_after_verify,
                            {"second_look": "second_look", "report": "report"})
    g.add_edge("second_look", "verifier")      # feedback loop
    g.add_edge("report", END)
    return g.compile()


GRAPH = build_graph()


def run_assistant(symptoms="", image_path=None, labs=None, pdf_path=None) -> dict:
    """Run the whole multi-agent pipeline once. Returns final state + metrics."""
    METRICS.reset()
    started = time.time()
    state = GRAPH.invoke({
        "symptoms": symptoms or "",
        "image_path": image_path,
        "labs": labs or [],
        "pdf_path": pdf_path,
        "trace": [],
        "errors": [],
    }, config={"recursion_limit": 25})
    state["metrics"] = {**METRICS.as_dict(), "latency_s": round(time.time() - started, 2)}
    return state


if __name__ == "__main__":
    # print the graph as a Mermaid diagram (paste it in https://mermaid.live)
    print(GRAPH.get_graph().draw_mermaid())

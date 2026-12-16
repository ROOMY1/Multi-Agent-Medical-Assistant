"""Small helpers shared by all agents."""
import time


def step(agent: str, summary: str, started: float, ok: bool = True) -> list[dict]:
    """One line in the 'agent trace' table shown in the UI."""
    return [{
        "agent": agent,
        "summary": summary,
        "seconds": round(time.time() - started, 2),
        "status": "ok" if ok else "failed",
    }]


def error(agent: str, exc: Exception) -> list[dict]:
    return [{"agent": agent, "error": f"{type(exc).__name__}: {exc}"}]

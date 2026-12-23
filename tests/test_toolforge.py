"""Tests for toolforge-agent-eval."""

from __future__ import annotations

from fastapi.testclient import TestClient

from toolforge.agent import ReActAgent
from toolforge.api import app
from toolforge.eval import run_benchmark
from toolforge.tools import safe_calc


def test_safe_calc_blocks_unsafe_code() -> None:
    assert safe_calc("(10 + 5) * 2")["result"] == 30.0
    try:
        safe_calc("__import__('os').system('echo hi')")
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_agent_self_correction_and_eval_ranking() -> None:
    agent = ReActAgent()
    res = agent.run("Check service latency for billing-api", mode="react_self_correct", inject_fault=True)
    assert res.recoveries == 1
    assert res.steps[0].recovered is True

    metrics = run_benchmark()
    assert metrics["react_self_correct"]["task_success_rate_pct"] >= metrics["react_no_recovery"]["task_success_rate_pct"]
    assert metrics["react_self_correct"]["task_success_rate_pct"] > metrics["single_shot"]["task_success_rate_pct"]


def test_api_contract() -> None:
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert len(client.get("/tools").json()) == 4
    r = client.post("/run", json={"query": "Convert 1000 USD to EUR"})
    assert r.status_code == 200
    assert "917.43" in r.json()["answer"]

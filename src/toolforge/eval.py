"""Automated trajectory evaluation harness comparing single-shot vs ReAct vs self-correcting agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from toolforge.agent import ReActAgent

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"

BENCHMARK_TASKS: list[dict[str, Any]] = [
    {"id": "t01", "query": "Compute paid revenue in APAC region", "expected_tools": ["sql_query"], "must_contain": "33500", "fault": False},
    {"id": "t02", "query": "What is total paid revenue across all regions?", "expected_tools": ["sql_query"], "must_contain": "85200", "fault": False},
    {"id": "t03", "query": "How many paid orders are there?", "expected_tools": ["sql_query"], "must_contain": "5", "fault": False},
    {"id": "t04", "query": "Which customer had a refunded order and check refund policy approval rule", "expected_tools": ["sql_query", "doc_lookup"], "must_contain": "Initech", "fault": False},
    {"id": "t05", "query": "Check all services latency and verify SLA compliance", "expected_tools": ["sql_query", "doc_lookup"], "must_contain": "billing-api", "fault": False},
    {"id": "t06", "query": "Which service breaches SEV-1 incident severity thresholds?", "expected_tools": ["sql_query", "doc_lookup"], "must_contain": "SEV-1", "fault": False},
    {"id": "t07", "query": "Check service error rates and oncall escalation policy", "expected_tools": ["sql_query", "doc_lookup"], "must_contain": "platform-sre", "fault": False},
    {"id": "t08", "query": "Convert 1000 USD to EUR", "expected_tools": ["convert_currency"], "must_contain": "917.43", "fault": False},
    {"id": "t09", "query": "Convert 500 GBP to INR", "expected_tools": ["convert_currency"], "must_contain": "52916.67", "fault": False},
    {"id": "t10", "query": "Calculate (12500 + 8400) * 0.18", "expected_tools": ["calculator"], "must_contain": "3762.0", "fault": False},
    {"id": "t11", "query": "Compute paid revenue in APAC and convert to EUR", "expected_tools": ["sql_query", "convert_currency"], "must_contain": "30733.94", "fault": False},
    {"id": "t12", "query": "Find total paid revenue and calculate 15% tax on it", "expected_tools": ["sql_query", "calculator"], "must_contain": "12780.0", "fault": False},
    {"id": "t13", "query": "Look up refund policy approval limit", "expected_tools": ["doc_lookup"], "must_contain": "15,000", "fault": True},
    {"id": "t14", "query": "Check service latency metrics for billing-api", "expected_tools": ["sql_query"], "must_contain": "billing-api", "fault": True},
    {"id": "t15", "query": "Get EMEA orders sum and convert to GBP", "expected_tools": ["sql_query", "convert_currency"], "must_contain": "14173.23", "fault": False},
    {"id": "t16", "query": "Compute what is 250 * 48 / 6", "expected_tools": ["calculator"], "must_contain": "2000.0", "fault": False},
]


def _tool_f1(pred: list[str], gold: list[str]) -> float:
    p, g = set(pred), set(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    inter = len(p & g)
    prec, rec = inter / len(p), inter / len(g)
    return 0.0 if (prec + rec) == 0 else (2 * prec * rec) / (prec + rec)


def evaluate_mode(agent: ReActAgent, mode: str) -> dict[str, Any]:
    success = 0
    f1s: list[float] = []
    steps: list[int] = []
    latencies: list[float] = []
    errors = 0
    recoveries = 0

    for task in BENCHMARK_TASKS:
        res = agent.run(task["query"], mode=mode, inject_fault=task["fault"])
        pred_tools = [s.tool for s in res.steps if s.ok]
        ok = (
            task["must_contain"].lower() in res.answer.lower()
            and all(t in pred_tools for t in task["expected_tools"])
        )
        if ok:
            success += 1
        f1s.append(_tool_f1(pred_tools, task["expected_tools"]))
        steps.append(res.total_steps)
        latencies.append(res.latency_ms)
        errors += res.tool_errors
        recoveries += res.recoveries

    n = len(BENCHMARK_TASKS)
    return {
        "tasks": n,
        "task_success_rate_pct": round(100.0 * success / n, 2),
        "mean_tool_f1": round(float(np.mean(f1s)), 4),
        "avg_steps": round(float(np.mean(steps)), 2),
        "tool_errors_triggered": errors,
        "self_corrections_recovered": recoveries,
        "recovery_rate_pct": round(100.0 * recoveries / errors, 2) if errors else 100.0,
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 3),
    }


def run_benchmark(output_dir: Path = ARTIFACT_DIR) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    agent = ReActAgent()
    results = {
        "single_shot": evaluate_mode(agent, "single_shot"),
        "react_no_recovery": evaluate_mode(agent, "react"),
        "react_self_correct": evaluate_mode(agent, "react_self_correct"),
    }
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))

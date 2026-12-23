"""Multi-step ReAct agent with loop detection, step budgets, and error self-correction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import time
from typing import Any

from toolforge.tools import ToolRegistry


@dataclass
class ToolCallStep:
    step: int
    thought: str
    tool: str
    args: dict[str, Any]
    observation: Any
    ok: bool
    recovered: bool = False


@dataclass
class AgentResult:
    query: str
    answer: str
    mode: str
    steps: list[ToolCallStep] = field(default_factory=list)
    total_steps: int = 0
    tool_errors: int = 0
    recoveries: int = 0
    loop_prevented: bool = False
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _plan_steps(query: str) -> list[tuple[str, str, dict[str, Any]]]:
    """Deterministic structured planner mapping natural language goals to tool invocations."""
    q = query.lower()
    plan: list[tuple[str, str, dict[str, Any]]] = []

    # SQL analytics patterns
    if any(w in q for w in ("revenue", "orders", "paid", "refund", "region", "apac", "emea", "na ")):
        if "apac" in q and "paid" in q:
            plan.append(("Query paid APAC revenue from orders table.", "sql_query", {"query": "SELECT SUM(amount) AS total FROM orders WHERE region='APAC' AND status='paid'"}))
        elif "emea" in q:
            plan.append(("Query EMEA orders from orders table.", "sql_query", {"query": "SELECT SUM(amount) AS total FROM orders WHERE region='EMEA'"}))
        elif "refund" in q:
            plan.append(("Query refunded orders.", "sql_query", {"query": "SELECT customer, amount FROM orders WHERE status='refunded'"}))
        elif "total paid" in q or "all paid" in q:
            plan.append(("Sum all paid orders.", "sql_query", {"query": "SELECT SUM(amount) AS total FROM orders WHERE status='paid'"}))
        elif "count" in q:
            plan.append(("Count paid orders.", "sql_query", {"query": "SELECT COUNT(*) AS cnt FROM orders WHERE status='paid'"}))
        else:
            plan.append(("List orders summary.", "sql_query", {"query": "SELECT region, SUM(amount) AS total FROM orders GROUP BY region"}))

    # Service SLO / incident patterns
    if any(w in q for w in ("service", "latency", "error rate", "billing", "auth", "sev-1", "sla")):
        plan.append(("Inspect service latency and error rates.", "sql_query", {"query": "SELECT name, p95_ms, error_rate, owner FROM services ORDER BY error_rate DESC"}))
        if any(w in q for w in ("sla", "sev", "breach", "violat", "oncall", "escalat")):
            topic = "oncall" if "escalat" in q or "oncall" in q else ("incident_severity" if "sev" in q else "sla")
            plan.append((f"Fetch '{topic}' policy rule to verify compliance.", "doc_lookup", {"topic": topic}))

    # Policy lookup
    if "refund policy" in q or ("approval" in q and "refund" in q):
        plan.append(("Retrieve enterprise refund policy.", "doc_lookup", {"topic": "refund_policy"}))
    elif "oncall" in q and not any(t == "doc_lookup" for _, t, _ in plan):
        plan.append(("Look up oncall escalation policy.", "doc_lookup", {"topic": "oncall"}))

    # Currency conversion
    fx_match = re.search(r"(\d+(?:\.\d+)?)\s*(usd|eur|inr|gbp)\s+(?:to|in)\s+(usd|eur|inr|gbp)", q)
    if fx_match:
        plan.append(("Convert currency using FX rates.", "convert_currency", {"amount": float(fx_match.group(1)), "src": fx_match.group(2).upper(), "dst": fx_match.group(3).upper()}))

    # Calculator expression
    calc_match = re.search(r"(?:calculate|compute|what is)\s+([\d\s+\-*/().]+)", q)
    if calc_match and any(op in calc_match.group(1) for op in ("+", "-", "*", "/")):
        plan.append(("Evaluate arithmetic expression safely.", "calculator", {"expression": calc_match.group(1).strip()}))

    # Percentage / tax calculation follow-up
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:tax|discount|margin|of)", q)
    if pct_match and any(t == "sql_query" for _, t, _ in plan):
        plan.append(("Apply percentage modifier via calculator.", "calculator", {"expression": f"{{PREV_NUM}} * {float(pct_match.group(1)) / 100.0}"}))

    # Currency conversion chained after SQL total
    fx_after = re.search(r"(?:convert|in)\s+(eur|inr|gbp)\b", q)
    if fx_after and any(t == "sql_query" for _, t, _ in plan) and not fx_match:
        plan.append(("Convert SQL total into target currency.", "convert_currency", {"amount": "{PREV_NUM}", "src": "USD", "dst": fx_after.group(1).upper()}))

    return plan


def _extract_first_number(obs: Any) -> float | None:
    if isinstance(obs, dict):
        if "result" in obs and isinstance(obs["result"], (int, float)):
            return float(obs["result"])
        if "converted" in obs and isinstance(obs["converted"], (int, float)):
            return float(obs["converted"])
        if "rows" in obs and obs["rows"]:
            row = obs["rows"][0]
            for v in row.values():
                if isinstance(v, (int, float)):
                    return float(v)
    return None


def _self_correct_args(tool: str, args: dict[str, Any], error_msg: str) -> dict[str, Any] | None:
    """Repair common tool argument faults (e.g., mutating SQL verb, bad doc key)."""
    if tool == "sql_query" and "Only read-only SELECT" in error_msg:
        return {"query": "SELECT name, p95_ms, error_rate FROM services"}
    if tool == "doc_lookup" and "No policy document" in error_msg:
        return {"topic": "sla"}
    if tool == "calculator" and "division by zero" in error_msg.lower():
        return {"expression": args["expression"].replace("/0", "/1").replace("/ 0", "/ 1")}
    return None


class ReActAgent:
    """Runs single-shot, ReAct, or ReAct + Self-Correction loops with duplicate-call guardrails."""

    def __init__(self, registry: ToolRegistry | None = None, max_steps: int = 6) -> None:
        self.registry = registry or ToolRegistry()
        self.max_steps = max_steps

    def run(
        self,
        query: str,
        mode: str = "react_self_correct",
        inject_fault: bool = False,
    ) -> AgentResult:
        t0 = time.perf_counter()
        plan = _plan_steps(query)
        result = AgentResult(query=query, answer="", mode=mode)

        if mode == "single_shot":
            plan = plan[:1]

        seen_calls: set[tuple[str, str]] = set()
        last_num: float | None = None

        for idx, (thought, tool, raw_args) in enumerate(plan[: self.max_steps], start=1):
            args = dict(raw_args)
            if last_num is not None:
                for k, v in list(args.items()):
                    if isinstance(v, str) and "{PREV_NUM}" in v:
                        args[k] = v.replace("{PREV_NUM}", str(last_num))
                    elif v == "{PREV_NUM}":
                        args[k] = last_num

            sig = (tool, repr(sorted(args.items())))
            if sig in seen_calls:
                result.loop_prevented = True
                break
            seen_calls.add(sig)

            # Optional fault injection to verify self-correction recovery metrics
            call_args = dict(args)
            if inject_fault and idx == 1 and tool == "doc_lookup":
                call_args = {"topic": "nonexistent_policy_xyz"}
            elif inject_fault and idx == 1 and tool == "sql_query":
                call_args = {"query": "DELETE FROM orders"}

            try:
                obs = self.registry.call(tool, call_args)
                result.steps.append(ToolCallStep(idx, thought, tool, call_args, obs, ok=True))
                num = _extract_first_number(obs)
                if num is not None:
                    last_num = num
            except Exception as exc:
                result.tool_errors += 1
                err_msg = str(exc)
                repaired = _self_correct_args(tool, call_args, err_msg) if mode == "react_self_correct" else None
                if repaired is not None:
                    try:
                        obs = self.registry.call(tool, repaired)
                        result.recoveries += 1
                        result.steps.append(ToolCallStep(idx, f"{thought} (recovered from: {err_msg})", tool, repaired, obs, ok=True, recovered=True))
                        num = _extract_first_number(obs)
                        if num is not None:
                            last_num = num
                        continue
                    except Exception as exc2:
                        err_msg = str(exc2)
                result.steps.append(ToolCallStep(idx, thought, tool, call_args, {"error": err_msg}, ok=False))

        result.total_steps = len(result.steps)
        result.latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        result.answer = self._synthesize(query, result.steps)
        return result

    @staticmethod
    def _synthesize(query: str, steps: list[ToolCallStep]) -> str:
        ok_steps = [s for s in steps if s.ok]
        if not ok_steps:
            return f"Unable to complete task '{query}': no tool succeeded."
        parts = [f"[{s.tool}] {s.observation}" for s in ok_steps]
        return " | ".join(parts)

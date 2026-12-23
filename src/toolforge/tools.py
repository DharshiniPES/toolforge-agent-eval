"""Sandboxed deterministic tools for the ToolForge multi-step agent."""

from __future__ import annotations

import ast
import operator
import sqlite3
from typing import Any, Callable

_SAFE_OPS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def safe_calc(expression: str) -> dict[str, Any]:
    """Safely evaluate arithmetic expressions via AST whitelist (no eval())."""
    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
                raise ZeroDivisionError("division by zero")
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("exponent too large")
            return _SAFE_OPS[type(node.op)](left, right)
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    tree = ast.parse(expression.strip(), mode="eval")
    val = _eval(tree.body)
    return {"expression": expression, "result": round(val, 4)}


def create_sandbox_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute("CREATE TABLE orders (id INT, customer TEXT, region TEXT, amount REAL, status TEXT)")
    cur.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
        [
            (1, "Acme Corp", "APAC", 12500.0, "paid"),
            (2, "Globex", "EMEA", 8400.0, "paid"),
            (3, "Initech", "APAC", 19200.0, "refunded"),
            (4, "Umbrella", "NA", 27500.0, "paid"),
            (5, "Stark Labs", "NA", 15800.0, "paid"),
            (6, "Wayne Ent", "EMEA", 9600.0, "pending"),
            (7, "Hooli", "APAC", 21000.0, "paid"),
        ],
    )
    conn.execute("CREATE TABLE services (name TEXT, p95_ms REAL, error_rate REAL, owner TEXT)")
    conn.executemany(
        "INSERT INTO services VALUES (?, ?, ?, ?)",
        [
            ("auth-api", 42.5, 0.002, "identity"),
            ("billing-api", 185.0, 0.048, "payments"),
            ("search-svc", 94.2, 0.009, "discovery"),
            ("recs-svc", 112.0, 0.015, "ml-platform"),
        ],
    )
    conn.commit()
    return conn


_DOCS: dict[str, str] = {
    "sla": "Production tier-1 APIs must maintain p95 latency <= 150 ms and error rate <= 1.0%.",
    "refund_policy": "Enterprise refunds are allowed within 30 days of payment with VP approval above $15,000.",
    "incident_severity": "SEV-1 triggers when any tier-1 service exceeds 4% error rate or 3x baseline latency.",
    "oncall": "Escalation order: service owner -> platform-sre -> VP engineering within 15 minutes.",
}

_FX_TO_USD: dict[str, float] = {"USD": 1.0, "EUR": 1.09, "INR": 0.012, "GBP": 1.27}


class ToolRegistry:
    """Registry exposing typed, validated, read-only tools to the agent."""

    def __init__(self) -> None:
        self.conn = create_sandbox_db()

    def close(self) -> None:
        self.conn.close()

    def sql_query(self, query: str) -> dict[str, Any]:
        q = query.strip().rstrip(";")
        if not q.lower().startswith("select"):
            raise ValueError("Only read-only SELECT queries are permitted.")
        if any(tok in q.lower() for tok in ("drop ", "delete ", "insert ", "update ", "alter ")):
            raise ValueError("Mutating SQL keyword rejected by sandbox.")
        cur = self.conn.execute(q)
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        return {"columns": cols, "rows": rows, "row_count": len(rows)}

    def doc_lookup(self, topic: str) -> dict[str, Any]:
        key = topic.lower().strip()
        for k, text in _DOCS.items():
            if k in key or any(w in text.lower() for w in key.split() if len(w) > 3):
                return {"topic": k, "content": text}
        raise KeyError(f"No policy document found matching '{topic}'. Valid keys: {list(_DOCS)}")

    def convert_currency(self, amount: float, src: str, dst: str) -> dict[str, Any]:
        s, d = src.upper(), dst.upper()
        if s not in _FX_TO_USD or d not in _FX_TO_USD:
            raise ValueError(f"Unsupported currency pair {s}->{d}. Supported: {list(_FX_TO_USD)}")
        usd = float(amount) * _FX_TO_USD[s]
        out = usd / _FX_TO_USD[d]
        return {"amount": amount, "src": s, "dst": d, "converted": round(out, 2)}

    def list_tools(self) -> list[dict[str, str]]:
        return [
            {"name": "calculator", "description": "Safe AST arithmetic evaluator"},
            {"name": "sql_query", "description": "Read-only SQLite query over orders & services tables"},
            {"name": "doc_lookup", "description": "Policy/SLA/oncall knowledge lookup"},
            {"name": "convert_currency", "description": "FX conversion across USD/EUR/INR/GBP"},
        ]

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "calculator":
            return safe_calc(str(args["expression"]))
        if name == "sql_query":
            return self.sql_query(str(args["query"]))
        if name == "doc_lookup":
            return self.doc_lookup(str(args["topic"]))
        if name == "convert_currency":
            return self.convert_currency(float(args["amount"]), str(args["src"]), str(args["dst"]))
        raise ValueError(f"Unknown tool '{name}'")

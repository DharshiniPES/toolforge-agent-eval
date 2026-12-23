"""FastAPI serving layer for ToolForge Agent Eval."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from toolforge.agent import ReActAgent
from toolforge.eval import run_benchmark

app = FastAPI(title="ToolForge Agent Eval API", version="1.0.0")
_agent = ReActAgent()


class RunRequest(BaseModel):
    query: str = Field(..., min_length=3)
    mode: str = Field("react_self_correct", pattern="^(single_shot|react|react_self_correct)$")
    inject_fault: bool = False


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/tools")
def list_tools() -> list[dict[str, str]]:
    return _agent.registry.list_tools()


@app.post("/run")
def run_task(req: RunRequest) -> dict[str, Any]:
    return _agent.run(req.query, mode=req.mode, inject_fault=req.inject_fault).to_dict()


@app.get("/eval")
def run_eval() -> dict[str, Any]:
    return run_benchmark()

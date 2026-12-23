# ToolForge Agent Eval

Multi-step **ReAct tool-calling AI agent** with sandboxed execution (safe AST calculator, read-only SQLite analytics, policy lookup, FX conversion), **duplicate-call loop prevention**, **error self-correction**, and an **automated trajectory evaluation harness** served via FastAPI.

## Verified Benchmark Results (16 Multi-Step Tasks)

| Agent Mode | Task Success Rate | Mean Tool F1 | Avg Steps | Fault Recovery Rate | Latency `p50` |
|---|---:|---:|---:|---:|---:|
| Single-Shot Baseline | 43.75% | 0.7292 | 1.00 | 0.0% | 0.036 ms |
| ReAct (no recovery) | 81.25% | 0.8958 | 1.38 | 0.0% | 0.030 ms |
| **ReAct + Self-Correction** | **87.50%** | **0.9375** | 1.38 | **100.0% (2/2)** | **0.032 ms** |

> **+43.75 percentage-point task success gain** over single-shot execution and **100% automatic recovery** on injected tool faults (`DELETE FROM orders` blocked by SQL sandbox → repaired to safe `SELECT`; invalid doc key → fallback lookup).

## Security & Safety Guardrails
- **AST-Whitelisted Calculator:** Blocks arbitrary code execution (no `eval()`).
- **Read-Only SQLite Sandbox:** Rejects `DROP`, `DELETE`, `INSERT`, `UPDATE`, `ALTER`.
- **Loop Prevention & Step Budget:** Deduplicates `(tool, args)` signatures and caps iterations (`max_steps=6`).

## Quickstart

```bash
pip install -r requirements.txt && pip install -e . --no-deps
python -m toolforge.eval       # Runs 16-task benchmark & writes artifacts/metrics.json
pytest -q                      # Tests AST sandbox, self-correction & API contract
uvicorn toolforge.api:app --reload
```

**Endpoints:** `GET /health` · `GET /tools` · `POST /run` · `GET /eval` · Swagger UI at `/docs`.

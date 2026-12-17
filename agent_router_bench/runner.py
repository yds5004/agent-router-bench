"""Run one model on one task, appending each prediction so a run can be resumed."""

from __future__ import annotations

import json
from pathlib import Path

from .backends import Blocked


def estimate_tokens(rows: list[dict], question: dict) -> int:
    """Rough pre-flight estimate (4 characters per token plus template overhead)."""
    return sum((len(r["text"]) + len(json.dumps(question))) // 4 + 40 for r in rows)


def blocked_record(question: dict, reason: str) -> dict:
    """A blocked text never reaches the agent, so a guardrail counts it as flagged and a router as a miss."""
    pred = True if question["type"] == "noul" else None
    return {"pred": pred, "probs": {}, "tokens": None, "latency_ms": None, "blocked": reason[:300]}


def run(backend, rows: list[dict], question: dict, out: Path, log=print) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        kept = [line for line in out.read_text().splitlines() if not json.loads(line).get("error")]
        done = {json.loads(line)["id"] for line in kept}
        out.write_text("".join(line + "\n" for line in kept))  # retry earlier failures
    todo = [r for r in rows if r["id"] not in done]
    with out.open("a") as f:
        for i, row in enumerate(todo, 1):
            rec = {"id": row["id"], "label": row["label"]}
            try:
                rec |= backend.predict(row["text"], question)
                rec["probs"] = {k: round(v, 6) for k, v in rec["probs"].items()}
            except Blocked as e:
                rec |= blocked_record(question, str(e))
            except (RuntimeError, KeyError, TypeError, ValueError) as e:
                # Counted as a wrong answer, never silently dropped.
                rec |= {"pred": None, "probs": {}, "tokens": None, "latency_ms": None, "error": str(e)[:300]}
                if i == 1 and not done:
                    raise SystemExit(f"first request failed, stopping: {e}")
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(todo):
                log(f"  {i}/{len(todo)}")

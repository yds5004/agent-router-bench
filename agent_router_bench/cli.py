from __future__ import annotations

import argparse
from pathlib import Path

from . import data, report
from .backends import MODELS, PRICES
from .runner import estimate_tokens, run
from .tasks import TASKS, question


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agent-router-bench", description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="download pinned datasets and draw the fixed sample")
    r = sub.add_parser("run", help="run one model on one or more tasks (resumes if interrupted)")
    r.add_argument("model", choices=sorted(MODELS))
    r.add_argument("--task", choices=sorted(TASKS), action="append", help="default: all tasks")
    r.add_argument("--limit", type=int, help="only the first N examples, for a smoke test")
    r.add_argument("--base-url", help="override the endpoint, e.g. http://127.0.0.1:8000 for vLLM")
    r.add_argument("--max-usd", type=float, default=1.0, help="refuse to start if the estimate is higher (default 1.0)")
    r.add_argument("--dry-run", action="store_true", help="print the token and cost estimate, send nothing")
    sub.add_parser("report", help="write results/RESULTS.md and results/summary.json")
    a = ap.parse_args(argv)

    if a.cmd == "prepare":
        for name, n in data.prepare(a.data).items():
            print(f"{name}: {n}")
        return 0
    if a.cmd == "report":
        print(report.write(a.results))
        return 0

    tasks = a.task or list(TASKS)
    rows = {t: data.load(a.data, t)[: a.limit] for t in tasks}
    tokens = sum(estimate_tokens(rows[t], question(t)) for t in tasks)
    price = PRICES.get(a.model)
    cost = f"about ${tokens * price / 1e6:.4f}" if price is not None else "no per-token price (self-hosted)"
    print(f"{a.model}: {sum(map(len, rows.values()))} requests, about {tokens:,} input tokens, {cost}")
    if a.dry_run:
        return 0
    if price and tokens * price / 1e6 > a.max_usd:
        raise SystemExit(f"estimate exceeds --max-usd {a.max_usd}")
    for t in tasks:
        train = data.load(a.data, t, "train") if a.model == "naive-bayes" else []
        if a.model == "naive-bayes" and not train:
            print(f"{t}: skipped, no training split")
            continue
        print(f"{t}:")
        run(MODELS[a.model](a.base_url, train), rows[t], question(t), a.results / t / f"{a.model}.jsonl")
    return 0

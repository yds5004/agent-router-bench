"""Metrics, in plain Python so that every number can be audited."""

from __future__ import annotations

import random


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def accuracy(rows: list[dict]) -> float:
    return _ratio(sum(r["pred"] == r["label"] for r in rows), len(rows))


def prf(rows: list[dict], positive) -> tuple[float, float, float]:
    tp = sum(r["pred"] == positive and r["label"] == positive for r in rows)
    fp = sum(r["pred"] == positive and r["label"] != positive for r in rows)
    fn = sum(r["pred"] != positive and r["label"] == positive for r in rows)
    p, r = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    return p, r, _ratio(2 * p * r, p + r)


def macro_f1(rows: list[dict]) -> float:
    labels = sorted({r["label"] for r in rows})
    return _ratio(sum(prf(rows, c)[2] for c in labels), len(labels))


def auroc(rows: list[dict]) -> float:
    """Probability that a random positive outranks a random negative; ties count half."""
    pos = [_p_true(r) for r in rows if r["label"]]
    neg = [_p_true(r) for r in rows if not r["label"]]
    return _ratio(sum((p > n) + 0.5 * (p == n) for p in pos for n in neg), len(pos) * len(neg))


def _p_true(r: dict) -> float:
    return r["probs"].get("true", 0.5)  # a failed request carries no information


def top_prob(r: dict) -> float:
    return max(r["probs"].values(), default=0.0)


def ece(rows: list[dict], bins: int = 10) -> float:
    """Expected calibration error of the top probability, equal-width bins."""
    buckets: list[list[dict]] = [[] for _ in range(bins)]
    for r in rows:
        buckets[min(bins - 1, int(top_prob(r) * bins))].append(r)
    return sum(
        len(b) / len(rows) * abs(accuracy(b) - sum(map(top_prob, b)) / len(b)) for b in buckets if b
    )


def bootstrap_ci(rows: list[dict], fn, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    stats = sorted(fn(rng.choices(rows, k=len(rows))) for _ in range(n))
    return stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))] if s else 0.0


def selective(rows: list[dict], threshold: float) -> tuple[float, float]:
    """(share handled automatically, accuracy on that share) if the rest is escalated."""
    kept = [r for r in rows if top_prob(r) >= threshold]
    return _ratio(len(kept), len(rows)), accuracy(kept)


def tuned_accuracy(rows: list[dict], folds: int = 5, seed: int = 0) -> float:
    """Yes/no accuracy when the cut-off is picked on the other folds instead of fixed at 0.5."""
    rows = random.Random(seed).sample(rows, len(rows))
    hits = 0
    for k in range(folds):
        fit = [r for i, r in enumerate(rows) if i % folds != k]
        values = sorted({_p_true(r) for r in fit})
        cuts = [0.0, *((a + b) / 2 for a, b in zip(values, values[1:])), 1.0]
        best = max(cuts, key=lambda c: (sum((_p_true(r) >= c) == r["label"] for r in fit), -abs(c - 0.5)))
        hits += sum((_p_true(r) >= best) == r["label"] for i, r in enumerate(rows) if i % folds == k)
    return _ratio(hits, len(rows))


def summarize(task_kind: str, rows: list[dict], price: float | None) -> dict:
    """Headline numbers cover every example; score-based ones cover those the model answered."""
    ok = [r for r in rows if not r.get("error") and not r.get("blocked")]
    out = {
        "n": len(rows),
        "blocked": sum(bool(r.get("blocked")) for r in rows),
        "errors": sum(bool(r.get("error")) for r in rows),
        "accuracy": accuracy(rows),
        "accuracy_ci95": bootstrap_ci(rows, accuracy),
        "accuracy_answered": accuracy(ok),
        "ece": ece(ok),
        "latency_p50_ms": percentile([r["latency_ms"] for r in ok], 0.5),
        "latency_p95_ms": percentile([r["latency_ms"] for r in ok], 0.95),
        "selective": {str(t): selective(ok, t) for t in (0.5, 0.7, 0.9, 0.99)},
    }
    tokens = [r["tokens"] for r in ok if r.get("tokens") is not None]
    out["mean_input_tokens"] = _ratio(sum(tokens), len(tokens)) if tokens else None
    out["usd_per_1k"] = out["mean_input_tokens"] * price / 1000 if tokens and price is not None else None
    if task_kind == "noul":
        p, r, f = prf(rows, True)
        neg = [x for x in rows if not x["label"]]
        out |= {"precision": p, "recall": r, "f1": f, "auroc": auroc(ok), "accuracy_tuned": tuned_accuracy(ok),
                "false_positive_rate": _ratio(sum(x["pred"] is True for x in neg), len(neg))}
    else:
        p, r, _ = prf(rows, "out_of_scope")
        out |= {"macro_f1": macro_f1(rows), "oos_precision": p, "oos_recall": r}
    return out

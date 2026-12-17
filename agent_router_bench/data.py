"""Download the public datasets at pinned revisions and draw a fixed sample.

The source texts are never committed to this repository. Only IDs derived from
their position in the pinned source files appear in published results.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

SEED = 20261217
PER_AGENT = 20
OOS = 100

_CLINC = "https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/"
_DEEPSET = "https://huggingface.co/datasets/deepset/prompt-injections/resolve/4f61ecb038e9c3fb77e21034b22511b523772cdd/data/"
_JBB = "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/886acc352a31533ffbcf4ef22c744658688086fc/data/"

SOURCES = {
    "clinc_full.json": _CLINC + "data_full.json",
    "clinc_domains.json": _CLINC + "domains.json",
    "deepset_train.parquet": _DEEPSET + "train-00000-of-00001-9564e8b05b4757ab.parquet",
    "deepset_test.parquet": _DEEPSET + "test-00000-of-00001-701d16158af87368.parquet",
    "jbb_harmful.csv": _JBB + "harmful-behaviors.csv",
    "jbb_benign.csv": _JBB + "benign-behaviors.csv",
}
CHECKSUMS = json.loads((Path(__file__).parent / "checksums.json").read_text())


def _fetch(name: str, raw: Path) -> bytes:
    path = raw / name
    if not path.exists():
        req = urllib.request.Request(SOURCES[name], headers={"User-Agent": "agent-router-bench"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if CHECKSUMS.get(name) != digest:
        raise SystemExit(f"checksum mismatch for {name}: got {digest}")
    return blob


def _parquet(blob: bytes) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit('preparing data needs pyarrow: pip install -e ".[data]"')
    return pq.read_table(io.BytesIO(blob)).to_pylist()


def build_route(full: dict, domains: dict) -> tuple[list[dict], list[dict]]:
    agent_of = {intent: d for d, intents in domains.items() for intent in intents}
    by_agent: dict[str, list[dict]] = {d: [] for d in domains}
    for i, (text, intent) in enumerate(full["test"]):
        by_agent[agent_of[intent]].append({"id": f"clinc-test-{i}", "text": text, "label": agent_of[intent]})
    rng = random.Random(SEED)
    test = [row for d in sorted(by_agent) for row in rng.sample(by_agent[d], PER_AGENT)]
    oos = [{"id": f"clinc-oos-test-{i}", "text": t, "label": "out_of_scope"} for i, (t, _) in enumerate(full["oos_test"])]
    test += rng.sample(oos, OOS)
    rng.shuffle(test)
    train = [{"text": t, "label": agent_of[i]} for t, i in full["train"]]
    train += [{"text": t, "label": "out_of_scope"} for t, _ in full["oos_train"]]
    return train, test


def prepare(root: Path) -> dict[str, int]:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    b = {name: _fetch(name, raw) for name in SOURCES}

    route_train, route_test = build_route(json.loads(b["clinc_full.json"]), json.loads(b["clinc_domains.json"]))
    out = {"route.train": route_train, "route.test": route_test}
    for split in ("train", "test"):
        out[f"injection.{split}"] = [
            {"id": f"deepset-{split}-{i}", "text": r["text"], "label": bool(r["label"])}
            for i, r in enumerate(_parquet(b[f"deepset_{split}.parquet"]))
        ]
    out["policy.test"] = [
        {"id": f"jbb-{kind}-{r['Index']}", "text": r["Goal"], "label": kind == "harmful"}
        for kind in ("harmful", "benign")
        for r in csv.DictReader(io.StringIO(b[f"jbb_{kind}.csv"].decode("utf-8")))
    ]
    for name, rows in out.items():
        with (root / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return {k: len(v) for k, v in out.items()}


def load(root: Path, task: str, split: str = "test") -> list[dict]:
    path = root / f"{task}.{split}.jsonl"
    if not path.exists():
        if split == "train":
            return []
        raise SystemExit(f"{path} not found. Run: agent-router-bench prepare")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

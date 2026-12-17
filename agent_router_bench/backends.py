"""Backends: each turns (text, question) into one normalised decision.

`predict` returns {"pred", "probs", "tokens", "latency_ms"}. For yes/no tasks
`probs` is {"true": p, "false": 1 - p} and `pred` is p >= 0.5.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from urllib.parse import urlsplit

RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class Blocked(RuntimeError):
    """The provider's own input filter rejected the text before the model saw it."""


class HTTPBackend:
    """Keeps one connection open so that latency excludes repeated TLS handshakes."""

    price_per_mtok: float | None = None

    def __init__(self, url: str, headers: dict[str, str], retries: int = 6, timeout: float = 60):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise SystemExit(f"invalid endpoint URL: {url}")
        cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        self._conn = cls(parts.hostname, parts.port, timeout=timeout)
        self._path = parts.path + (f"?{parts.query}" if parts.query else "")
        self._headers = {"Content-Type": "application/json", "User-Agent": "agent-router-bench", **headers}
        self._retries = retries

    def close(self) -> None:
        self._conn.close()

    def payload(self, text: str, question: dict) -> dict:
        raise NotImplementedError

    def _post(self, body: dict) -> tuple[dict, float]:
        data = json.dumps(body).encode()
        for attempt in range(self._retries + 1):
            try:
                start = time.perf_counter()
                self._conn.request("POST", self._path, data, self._headers)
                resp = self._conn.getresponse()
                raw = resp.read()
                ms = (time.perf_counter() - start) * 1000
                if resp.status == 200:
                    return json.loads(raw), ms
                message = f"HTTP {resp.status}: {raw[:300].decode('utf-8', 'replace')}"
                if resp.status == 400 and "input blocked" in message.lower():
                    raise Blocked(message)
                if resp.status not in RETRY_STATUS:
                    raise RuntimeError(message)
            except (OSError, http.client.HTTPException) as e:
                self._conn.close()
                message = f"{type(e).__name__}: {e}"
            if attempt < self._retries:
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"gave up after {self._retries + 1} attempts; last error: {message}")

    def predict(self, text: str, question: dict) -> dict:
        resp, ms = self._post(self.payload(text, question))
        return {**parse_answer(resp, question), "latency_ms": round(ms, 1)}


def parse_answer(resp: dict, question: dict) -> dict:
    body = resp.get("result", resp)  # Cloudflare's REST API wraps the body in "result"
    ans = body["answers"]["decision"]
    usage = body.get("usage") or {}
    tokens = next((usage[k] for k in ("total_input_tokens", "input_tokens", "prompt_tokens") if k in usage), None)
    if question["type"] == "noul":
        p = float(ans["noul"])
        return {"pred": p >= 0.5, "probs": {"true": p, "false": 1 - p}, "tokens": tokens}
    probs = {k: float(v) for k, v in ans["probabilities"].items()}
    return {"pred": ans["choice"], "probs": probs, "tokens": tokens}


class SystemOne(HTTPBackend):
    """Any server exposing POST /v1/systemone: vLLM, SGLang or `transformers serve`."""

    def __init__(self, model: str, base_url: str | None = None):
        base = (base_url or os.environ.get("SYSTEMONE_BASE_URL") or "http://127.0.0.1:8000").rstrip("/")
        key = os.environ.get("SYSTEMONE_API_KEY")
        super().__init__(base + "/v1/systemone", {"Authorization": f"Bearer {key}"} if key else {})
        self.model = model

    def payload(self, text, question):
        return {"model": self.model, "state": text, "questions": {"decision": question}}


class Gemini(HTTPBackend):
    price_per_mtok = 0.10  # paid tier, ai.google.dev/gemini-api/docs/pricing, checked 2026-12-17

    def __init__(self, model: str, base_url: str | None = None):
        super().__init__(
            (base_url or "https://generativelanguage.googleapis.com").rstrip("/") + "/v1beta/decisions",
            {"x-goog-api-key": _env("GEMINI_API_KEY")},
        )
        self.model = model

    def payload(self, text, question):
        q = dict(question)
        if q["type"] == "noul":  # Gemini names the yes/no criteria differently
            q["criteria"] = {"true_description": q["criteria"]["true"], "false_description": q["criteria"]["false"]}
        return {"model": self.model, "input": text, "questions": {"decision": q}}


class Cloudflare(HTTPBackend):
    price_per_mtok = 0.24  # developers.cloudflare.com/workers-ai/models/clef-2, checked 2026-12-17

    def __init__(self, model: str, base_url: str | None = None):
        account = _env("CLOUDFLARE_ACCOUNT_ID")
        base = (base_url or "https://api.cloudflare.com").rstrip("/")
        super().__init__(
            f"{base}/client/v4/accounts/{account}/ai/run/@cf/cloudflare/{model}",
            {"Authorization": f"Bearer {_env('CLOUDFLARE_AUTH_TOKEN')}"},
        )
        self.model = model

    def payload(self, text, question):
        return {"model": self.model, "state": text, "questions": {"decision": question}}


class NaiveBayes:
    """Supervised reference: multinomial naive Bayes on unigrams and bigrams.

    Unlike the decision models it sees the labelled training split, so it answers
    "is a decision model even needed here?", not "which zero-shot model is better?".
    """

    price_per_mtok = 0.0

    def __init__(self, train: list[dict]):
        if not train:
            raise SystemExit("naive-bayes needs a training split, and this task has none")
        self.docs = Counter(str(r["label"]).lower() if isinstance(r["label"], bool) else r["label"] for r in train)
        self.words: dict[str, Counter] = defaultdict(Counter)
        for r in train:
            label = str(r["label"]).lower() if isinstance(r["label"], bool) else r["label"]
            self.words[label].update(self._features(r["text"]))
        self.vocab = len(set().union(*self.words.values()))
        self.totals = {k: sum(c.values()) for k, c in self.words.items()}

    @staticmethod
    def _features(text: str) -> list[str]:
        w = re.findall(r"\w+", text.lower())
        return w + [f"{a} {b}" for a, b in zip(w, w[1:])]

    def predict(self, text: str, question: dict) -> dict:
        start = time.perf_counter()
        feats, n = self._features(text), sum(self.docs.values())
        log = {
            k: math.log(self.docs[k] / n)
            + sum(math.log((self.words[k][f] + 1) / (self.totals[k] + self.vocab)) for f in feats)
            for k in self.docs
        }
        top = max(log.values())
        z = sum(math.exp(v - top) for v in log.values())
        probs = {k: math.exp(v - top) / z for k, v in log.items()}
        pred = probs["true"] >= 0.5 if question["type"] == "noul" else max(probs, key=probs.get)
        return {"pred": pred, "probs": probs, "tokens": 0, "latency_ms": round((time.perf_counter() - start) * 1000, 2)}


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"set {name} first")
    return value


MODELS = {
    "gemini-decision-2": lambda url, train: Gemini("gemini-decision-2", url),
    "nemotron-3.5-decision-8b": lambda url, train: SystemOne("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", url),
    "clef-2": lambda url, train: Cloudflare("clef-2", url),
    "naive-bayes": lambda url, train: NaiveBayes(train),
}
PRICES = {"gemini-decision-2": Gemini.price_per_mtok, "clef-2": Cloudflare.price_per_mtok, "naive-bayes": 0.0}

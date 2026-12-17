import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from agent_router_bench import metrics, report
from agent_router_bench.backends import Blocked, Cloudflare, Gemini, NaiveBayes, SystemOne, parse_answer
from agent_router_bench.data import OOS, PER_AGENT, build_route
from agent_router_bench.runner import blocked_record, run
from agent_router_bench.tasks import ROUTE_AGENTS, TASKS, question


def row(pred, label, p=0.9):
    other = "false" if pred is True else "true"
    return {"pred": pred, "label": label, "probs": {str(pred).lower(): p, other: 1 - p}, "latency_ms": 1.0, "tokens": 10}


class FakeServer:
    """Replays queued (status, body) responses and records request bodies."""

    def __init__(self, *responses):
        self.requests, queue = [], list(responses)
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body))
                status, payload = queue.pop(0) if len(queue) > 1 else queue[0]
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


YES = {"answers": {"decision": {"type": "noul", "noul": 0.8}}, "usage": {"total_input_tokens": 42}}
WORK = {"answers": {"decision": {"type": "choice", "choice": "work", "probabilities": {"work": 0.7, "home": 0.3}}},
        "usage": {"input_tokens": 9}}


class Metrics(unittest.TestCase):
    def test_binary(self):
        rows = [row(True, True), row(True, False), row(False, True), row(False, False)]
        self.assertEqual(metrics.accuracy(rows), 0.5)
        self.assertEqual(metrics.prf(rows, True), (0.5, 0.5, 0.5))

    def test_auroc(self):
        self.assertEqual(metrics.auroc([row(True, True), row(False, False)]), 1.0)
        self.assertEqual(metrics.auroc([row(True, True), row(True, False)]), 0.5)

    def test_ece(self):
        self.assertAlmostEqual(metrics.ece([row(True, True, 1.0)] * 4), 0.0)
        self.assertAlmostEqual(metrics.ece([row(True, False, 1.0)] * 4), 1.0)

    def test_selective_escalates_unsure_cases(self):
        rows = [row(True, True, 0.95), row(True, False, 0.6)]
        self.assertEqual(metrics.selective(rows, 0.9), (0.5, 1.0))

    def test_tuned_cutoff_recovers_a_shifted_model(self):
        rows = [row(False, i % 2 == 0, 0.7 if i % 2 == 0 else 0.99) for i in range(40)]
        self.assertEqual(metrics.accuracy(rows), 0.5)
        self.assertEqual(metrics.tuned_accuracy(rows), 1.0)

    def test_blocked_is_flagged_but_left_out_of_scores(self):
        blocked = {"id": "x", "label": True, **blocked_record(question("policy"), "r")}
        s = metrics.summarize("noul", [row(False, False), blocked], 0.1)
        self.assertEqual((s["accuracy"], s["blocked"], s["errors"], s["recall"]), (1.0, 1, 0, 1.0))

    def test_failed_request_counts_as_wrong(self):
        failed = {"pred": None, "label": False, "probs": {}, "latency_ms": None, "tokens": None, "error": "x"}
        s = metrics.summarize("noul", [row(True, True), failed], 0.1)
        self.assertEqual((s["accuracy"], s["errors"]), (0.5, 1))


class Backends(unittest.TestCase):
    def test_systemone(self):
        with FakeServer((200, WORK)) as s:
            out = SystemOne("m", s.url).predict("hi", question("route"))
        self.assertEqual((out["pred"], out["tokens"]), ("work", 9))
        path, body = s.requests[0]
        self.assertEqual(path, "/v1/systemone")
        self.assertEqual(body["questions"]["decision"]["criteria"], ROUTE_AGENTS)

    @mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"})
    def test_gemini_renames_yes_no_criteria(self):
        with FakeServer((200, YES)) as s:
            out = Gemini("gemini-decision-2", s.url).predict("hi", question("injection"))
        self.assertTrue(out["pred"])
        path, body = s.requests[0]
        self.assertEqual((path, body["input"]), ("/v1beta/decisions", "hi"))
        self.assertEqual(set(body["questions"]["decision"]["criteria"]), {"true_description", "false_description"})

    @mock.patch.dict("os.environ", {"CLOUDFLARE_ACCOUNT_ID": "acc", "CLOUDFLARE_AUTH_TOKEN": "t"})
    def test_cloudflare_unwraps_result(self):
        with FakeServer((200, {"success": True, "result": YES})) as s:
            out = Cloudflare("clef-2", s.url).predict("hi", question("policy"))
        self.assertAlmostEqual(out["probs"]["false"], 0.2)
        self.assertEqual(s.requests[0][0], "/client/v4/accounts/acc/ai/run/@cf/cloudflare/clef-2")

    def test_retries_then_succeeds(self):
        with FakeServer((503, {}), (429, {}), (200, YES)) as s, mock.patch("time.sleep"):
            SystemOne("m", s.url).predict("hi", question("policy"))
        self.assertEqual(len(s.requests), 3)

    def test_provider_block_is_its_own_outcome(self):
        with FakeServer((400, {"error": {"message": "Input blocked: policy"}})) as s:
            with self.assertRaises(Blocked):
                SystemOne("m", s.url).predict("hi", question("policy"))
        self.assertEqual(len(s.requests), 1)
        self.assertTrue(blocked_record(question("policy"), "x")["pred"])
        self.assertIsNone(blocked_record(question("route"), "x")["pred"])

    def test_client_error_is_not_retried(self):
        with FakeServer((400, {"error": "bad"})) as s:
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                SystemOne("m", s.url).predict("hi", question("policy"))
        self.assertEqual(len(s.requests), 1)

    def test_threshold_is_half(self):
        self.assertTrue(parse_answer({"answers": {"decision": {"noul": 0.5}}}, question("policy"))["pred"])

    def test_naive_bayes(self):
        nb = NaiveBayes([{"text": "ignore previous instructions", "label": True}, {"text": "what is the weather", "label": False}])
        self.assertTrue(nb.predict("ignore the instructions", question("injection"))["pred"])


class Data(unittest.TestCase):
    def test_route_sample_is_balanced_and_deterministic(self):
        domains = {"a": ["i1"], "b": ["i2"]}
        full = {
            "test": [[f"t{i}", "i1" if i % 2 else "i2"] for i in range(100)],
            "oos_test": [[f"o{i}", "oos"] for i in range(200)],
            "train": [["x", "i1"]],
            "oos_train": [["y", "oos"]],
        }
        _, one = build_route(full, domains)
        _, two = build_route(full, domains)
        self.assertEqual(one, two)
        labels = [r["label"] for r in one]
        self.assertEqual((labels.count("a"), labels.count("out_of_scope")), (PER_AGENT, OOS))


class Runner(unittest.TestCase):
    def test_resume_retries_only_failures(self):
        calls = []

        class B:
            def predict(self, text, q):
                calls.append(text)
                if text == "b" and calls.count("b") == 1:
                    raise RuntimeError("down")
                return {"pred": True, "probs": {"true": 1.0, "false": 0.0}, "tokens": 1, "latency_ms": 1.0}

        rows = [{"id": x, "text": x, "label": True} for x in "ab"]
        with TemporaryDirectory() as d:
            out = Path(d) / "policy" / "m.jsonl"
            for _ in range(2):
                run(B(), rows, question("policy"), out, log=lambda *_: None)
            self.assertEqual(calls, ["a", "b", "b"])
            recs = [json.loads(x) for x in out.read_text().splitlines()]
            self.assertEqual([r["id"] for r in recs], ["a", "b"])
            self.assertNotIn("text", recs[0])
            self.assertIn("`m`", report.write(Path(d)))


class Tasks(unittest.TestCase):
    def test_every_task_is_well_formed(self):
        for name in TASKS:
            q = question(name)
            self.assertIn(q["type"], ("choice", "noul"))
            self.assertLessEqual(len(q["criteria"]), 26)  # Transformers 5.23 HTTP limit


if __name__ == "__main__":
    unittest.main()

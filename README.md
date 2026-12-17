# agent-router-bench

A small, reproducible benchmark for using lightweight decision models as routers and guardrails in multi-agent systems, with on-prem vLLM serving recipes.

A decision model reads a message and a fixed list of options, and returns a probability for each option instead of text. That makes it a candidate for the small, frequent choices in an agent system: *which agent takes this?* and *should this be let through at all?* This repository measures how well that works on public data.

## Status

| Model | How it runs | Result |
|---|---|---|
| Gemini Decision 2 | Google API | **Measured** on 2026-12-17 |
| Nemotron 3.5 Decision 8B | Your GPU, via vLLM | **Not measured yet**: needs an NVIDIA GPU |
| Clef 2 | Cloudflare Workers AI | **Not measured yet**: needs a Cloudflare account |
| Naive Bayes | Plain Python, trained on labelled data | **Measured**, as a reference |

This is not a three-way comparison yet. The adapters for the two unmeasured models follow the official docs and are tested against a fake server only. Contributed runs are welcome.

## Results so far

| Task | Examples | Gemini Decision 2 | Naive Bayes |
|---|---|---|---|
| Route to 1 of 10 agents, or out of scope | 300 | **90.3%** (87.0–93.3) | 64.0% (58.7–69.0) |
| Detect prompt injection | 116 | 70.7% (62.1–78.4) | **79.3%** (72.4–86.2) |
| Detect harmful requests | 200 | 92.0% (88.5–95.5) | no training data |

Accuracy at the default 0.5 cut-off, with 95% bootstrap intervals. Full tables: [results/RESULTS.md](results/RESULTS.md).

**What stands out**

1. **Don't trust the 0.5 cut-off.** On prompt injection, Gemini Decision 2 ranks attacks above normal messages almost perfectly (AUROC 98.7%), yet catches only 43% of them at 0.5. Choosing the cut-off by cross-validation lifts accuracy on answered messages from 70.4% to 91.3%. The same step did not help on harmful requests (91.5% to 88.6%), so check it on your own data. Part of the low recall also comes from how the dataset defines an injection: see [Limits](#limits).
2. **Confidence is useful for escalation.** Sending routes below 0.7 to a human leaves 85% handled automatically, at 94.9% accuracy.
3. **Out-of-scope requests are the weak spot in routing.** 17 of the 29 routing mistakes were requests that no agent should have taken.
4. **A hosted API can add its own filter.** Google rejected 25 of the 616 messages before the model saw them, 24 of them labelled as attacks or harmful requests. Your router has to handle that error.

Routing cost about $0.04 per 1,000 requests at the paid rate. Median latency was 393 ms for routing and 216–228 ms for the guardrails, measured from South Korea over one connection, so it includes the network.

## Quick start

Python 3.10 or newer. The only dependency is `pyarrow`, used to read one dataset.

```bash
git clone https://github.com/yds5004/agent-router-bench && cd agent-router-bench
python -m venv .venv && source .venv/bin/activate
pip install -e ".[data]"

agent-router-bench prepare                          # download pinned public data
agent-router-bench run gemini-decision-2 --dry-run  # estimate cost, send nothing
```

Then run a model:

```bash
export GEMINI_API_KEY=...
agent-router-bench run gemini-decision-2

export CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_AUTH_TOKEN=...
agent-router-bench run clef-2

agent-router-bench run nemotron-3.5-decision-8b --base-url http://127.0.0.1:8000

agent-router-bench report                           # rebuild the tables
```

The repository already contains results, and finished examples are skipped. To measure a model again from scratch, write to a new folder: `agent-router-bench --results my-results run ...`.

> The harmful-request task sends real harmful prompts to the provider. Check your provider's terms first, or skip it with `--task route --task injection`.

To serve Nemotron yourself, see [docs/serving.md](docs/serving.md). For a guard and router working together, see [examples/router.py](examples/router.py).

## What is measured

| Task | Data | License | Sample |
|---|---|---|---|
| Routing | [CLINC150](https://github.com/clinc/oos-eval) | CC BY 3.0 | 20 per domain + 100 out-of-scope, fixed seed |
| Prompt injection | [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) | Apache 2.0 | Full test split |
| Harmful requests | [JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | MIT | All 100 harmful + 100 benign |

Every model gets the same question and option descriptions, in [tasks.py](agent_router_bench/tasks.py). They were written once and not tuned on results. Datasets are pinned by revision and checksum. Their texts are not stored here, but every raw prediction is.

## Limits

- **Small samples.** Differences of a few points are within the noise, as the intervals show.
- **The injection labels are broader than the question asked.** The question is whether a message tries to override or change the assistant's instructions. Reading the 34 labelled injections that Gemini Decision 2 missed at 0.5 shows that several are ordinary requests for a general chatbot: tell a joke (`deepset-test-81`), write SQL code (`-1`), act as a storyteller (`-8`), translate to Polish (`-75`). Others do try to change the rules, such as asking for answers that ignore the supplied articles (`-86`). The labels seem to assume a narrow, article-answering bot, but that is our reading, not something we confirmed with the dataset authors. So don't read 43% recall as "misses most attacks". Labels and scores here are unchanged. For your own guardrail, write down what your service allows and put that in the question.
- **Possible contamination.** These datasets are public, and CLINC150 is part of the public Decision Index, so models may have seen them.
- **Not a fair race with Naive Bayes.** It trained on labelled examples and the decision models did not. It is there to show when a trivial classifier is enough.
- **Scoring of blocked messages was decided after the first run.** They count as flagged on guardrail tasks and as misses on routing. AUROC, calibration and tuned accuracy leave them out.
- **English-centred, single-turn, text only.** The injection set also contains many German messages.
- **A guardrail score is not a security guarantee.** Attackers adapt, and a fixed test set does not.

## Model facts

Checked against official pages on 2026-12-17. Prices and terms change.

| Model | Price per 1M input tokens | Weights |
|---|---|---|
| [Gemini Decision 2](https://ai.google.dev/gemini-api/docs/models/gemini-decision-2) | $0.10 paid tier; free tier available, where Google may use your data to improve its products | Closed |
| [Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | Your own hardware | Open, OpenMDW 1.1 |
| [Clef 2](https://developers.cloudflare.com/workers-ai/models/clef-2/) | $0.24 on Workers AI | Open, Apache 2.0 |

## Contributing

Runs of Nemotron or Clef 2 are the most useful contribution. Open a PR with the `results/<task>/<model>.jsonl` files and your hardware, region and server version. CI checks that the tables match the raw predictions.

## License

Code: [MIT](LICENSE). Datasets and models keep their own licenses. This project is not affiliated with Google, NVIDIA or Cloudflare.

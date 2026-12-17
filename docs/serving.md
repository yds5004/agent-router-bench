# Serving decision models on your own hardware

> **Status: not yet run by this repository's author.** These recipes follow the official model cards as of 2026-12-17. The client side is covered by tests against a fake server. If you run them on a real GPU, please open an issue or a PR with your numbers.

## What can be self-hosted?

| Model | Weights | License | vLLM | Other servers |
|---|---|---|---|---|
| Nemotron 3.5 Decision 8B | [Open](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | OpenMDW 1.1 | Yes, with a dedicated image | SGLang, `transformers serve` |
| Clef 2 | [Open](https://huggingface.co/Cloudflare/clef-2) | Apache 2.0 | Not documented on the model card | Transformers; SGLang "coming soon" |
| Gemini Decision 2 | Closed | Google API terms | No | No |

## Nemotron 3.5 Decision 8B on vLLM

You need Linux, Docker with the NVIDIA Container Toolkit, and an Ampere or newer GPU with room for about 17 GB of BF16 weights plus overhead.

```bash
docker compose -f recipes/vllm/compose.yml up
```

Check that it answers:

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
       "state": "The service is down.",
       "questions": {"urgent": {"type": "noul", "instructions": "Does this need urgent attention?"}}}'
```

Then run the benchmark:

```bash
agent-router-bench run nemotron-3.5-decision-8b --base-url http://127.0.0.1:8000
agent-router-bench report
```

Set `SYSTEMONE_API_KEY` if your server sits behind a gateway that expects a bearer token.

### Settings that change your results

- **Attention layout.** The default reads each question separately. `--hf-overrides.decision_attention_layout state_sees_no_questions` answers several questions in one pass, which is faster but can change predictions. This benchmark asks one question per request, so use the default.
- **Batch invariance.** `VLLM_BATCH_INVARIANT=1` keeps scores identical across batch sizes. It is on in the recipe, for reproducibility, and can cost throughput.
- **Precision.** The NVFP4 checkpoint is a separate model for Blackwell GPUs. Report it separately from BF16.

### SGLang instead

```bash
docker run --rm --gpus all --shm-size=1g -p 127.0.0.1:30000:30000 \
  lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d \
  sglang serve --model-path nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
  --host 0.0.0.0 --port 30000 --context-length 32768 --max-prefill-tokens 32768
```

The endpoint has the same shape, so only `--base-url http://127.0.0.1:30000` changes.

## Fine-tuning on your own routes

NVIDIA publishes a [LoRA recipe in NeMo AutoModel](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/nemotron-3-5-decision). It reports about 18 GiB of peak memory on one GPU for short prompts. Never train on this benchmark's test split.

## License notes

This is a summary, not legal advice. [OpenMDW 1.1](https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1) allows use, modification and redistribution, including commercially. If you redistribute any of the model materials, keep the license text and the notices of origin. It places no restrictions on outputs. NVIDIA's card also points to the licenses of the upstream models, so check those before you ship fine-tuned weights.

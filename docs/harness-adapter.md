# The Hermes harness adapter for Qwen4-35B-A3B

**Status: solved upstream, and shipped.** An earlier sweep of 50 harness-hub repositories concluded
nothing existed for this model. That was wrong: `harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview`
exists and declares base `Qwen/Qwen4-35B-A3B`. The lesson is in `references/hermes-harness-adapters.json`
— search the **org** (`author=harness-hub`), not description phrases, and sort by recency as well as
downloads, because a preview with 0 downloads does not surface under any relevance sort.

What we now use:

```bash
# fetch + verify lineage + convert to GGUF, in one step
scripts/harness-adapter/fetch-harness-adapter
# then prove it is attached - the log will not tell you
curl -s localhost:8095/lora-adapters
```

`train-harness-lora.py` below is retained as the fallback path: use it when a future base has no
upstream adapter, or when you want behaviour upstream does not cover.

## Why the adapter already on disk cannot be used

`~/Models/adapters/Qwen4-35B-A3B/harness-opencode` contains a real 169 MB LoRA plus a converted
GGUF, and its `adapter_config.json` names the base as **`MouseWurX/Qwen4-35B-A3B-Uncensored`** — an
abliterated sibling of the official model. Tensor shapes match, so it loads without a single
warning, and it silently serves a distribution the base was never trained on. This is the same trap
as an MTP head from the wrong lineage: **check the base name in `adapter_config.json` before
trusting any adapter, and verify a head by hash before trusting any measurement.**

## What is built

| Piece | Path | State |
|---|---|---|
| Dataset builder (real traces → SFT rows) | `scripts/harness-adapter/build-dataset.py` | works, exercised |
| Trainer (LoRA over Qwen4 MoE, both layer types) | `scripts/harness-adapter/train-harness-lora.py` | verified to config-load, awaiting weights |
| Loop-adapter toggle | `scripts/turbofit-loop` | on / off / status exercised |

Dataset harvest on this profile: **314 messages → 124 assistant turns carrying `tool_calls` → 124
unique SFT rows, 1.07 M chars, 13 distinct tools.** Two traps found while measuring that:

- The protocol lives in the `tool_calls` **column**, not in message text. A text heuristic returned
  2 rows out of 314 and would have looked like "there is no data".
- Requiring a `user` turn inside the sliding window discarded 104 of 124 real tool-call turns.
  A tool loop's context is system prompt + tool results; lead every row with the session's first
  system message instead.

## Corpus gap, stated plainly

124 rows trains a LoRA and teaches nothing: a harness adapter needs thousands of distinct tool
trajectories. The path is synthesis against Hermes' real tool schemas rather than more harvesting.

## Toolchain: three traps that cost real time

1. **torchvision must match torch's CUDA major.** `torch 2.11.0+cu128` with the default
   `torchvision` (built for CUDA 13.0) fails inside `transformers` at `image_utils`, and the error
   surfaces as `ModuleNotFoundError: BloomPreTrainedModel` from peft — a completely misleading
   symptom. Install torchvision from the same cu128 index:
   `uv pip install --index-url https://download.pytorch.org/whl/cu128 --reinstall torchvision`.
2. **`qwen4_moe` is not in any released transformers.** 5.17.0 ships only `qwen4_exp`; the
   `Qwen4MoeForCausalLM` arch landed afterwards. Install from main:
   `uv pip install --upgrade "transformers @ git+https://github.com/huggingface/transformers@main"`
   → 5.28.0.dev0 resolves `AutoConfig.for_model("qwen4_moe")` to `Qwen4MoeConfig`.
3. **Use peft, not unsloth, for a first adapter.** unsloth hand-patches per architecture; a model
   released days ago has no patch. peft's generic LoRA works today.

Verified environment (`~/Models/adapters/envs/train`, python 3.11): torch 2.11.0+cu128, torchvision
0.26.0+cu128, transformers 5.28.0.dev0, peft 0.22.0, trl 1.15.0, CUDA sees 2 devices.

## Training targets: do not use q/k/v only

`qwen4_moe` is hybrid — 30 of 40 layers are **Gated DeltaNet** (linear attention) and only 10 are
GQA. A `q_proj/k_proj/v_proj/o_proj`-only LoRA leaves three quarters of the model untouched. The
trainer targets `q,k,v,o,gate,up,down` plus the linear-attention families `in_proj_a, in_proj_b,
in_proj_qkv, in_proj_z, out_proj, conv1d`. All of those families were confirmed present in
`modeling_qwen4_moe.py`.

## Run it

```bash
python3 scripts/harness-adapter/build-dataset.py                 # → datasets/harness.jsonl
~/Models/adapters/envs/train/bin/python scripts/harness-adapter/train-harness-lora.py --dry-run
~/Models/adapters/envs/train/bin/python scripts/harness-adapter/train-harness-lora.py \
    --data datasets/harness.jsonl --out ~/Models/adapters/Qwen4-35B-A3B/harness-qwen4
```

Then serve it as a second `-md` (a LoRA GGUF) so the harness adapter and the MTP head can both be
attached without touching the base file.

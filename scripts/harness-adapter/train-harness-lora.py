#!/usr/bin/env python3
"""train-harness-lora — train the Hermes harness adapter for Qwen4-35B-A3B.

Why peft and not unsloth: qwen4_moe is days old (config commit 2026-12-07) and unsloth ships
hand-patched kernels per architecture. Using peft's generic LoRA over the model's own Linear
modules works for any architecture today, at some speed cost, which is the right trade for a first
adapter. Swap in unsloth later once it ships a qwen4_moe patch.

Base model MUST be Qwen/Qwen4-35B-A3B. The adapters already on disk were trained against
MouseWurX/Qwen4-35B-A3B-Uncensored (an abliterated sibling): same tensor shapes, wrong
distribution, and nothing errors when you serve them against the official base.

  train-harness-lora.py --data ~/turbofit/datasets/harness.jsonl \
      --out ~/Models/adapters/Qwen4-35B-A3B/harness-qwen4 \
      [--base Qwen/Qwen4-35B-A3B] [--epochs 3] [--max-len 4096]

Nothing is downloaded unless it is missing from the HF cache. Needs the venv at
~/Models/adapters/envs/train (torch cu128 + peft + trl + datasets + bitsandbytes).
"""
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--data", default=os.path.expanduser("~/turbofit/datasets/harness.jsonl"))
    ap.add_argument("--out", default=os.path.expanduser("~/Models/adapters/Qwen4-35B-A3B/harness-qwen4"))
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="validate data + config, load no weights")
    args = ap.parse_args()

    # ---- data check before anything expensive ----
    if not os.path.exists(args.data):
        sys.exit(f"dataset missing: {args.data}\n  build it: scripts/harness-adapter/build-dataset.py")
    rows, chars, tool_names = 0, 0, set()
    with open(args.data) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rows += 1
            for m in r["messages"]:
                chars += len(str(m.get("content") or ""))
                for c in m.get("tool_calls") or []:
                    tool_names.add(c["function"]["name"])
    print(f"dataset: {rows} rows, {chars} chars, {len(tool_names)} distinct tools")
    if rows < 500:
        print(f"WARNING: {rows} rows is two orders short of a usable harness LoRA. This will train,\n"
              f"         and it will not teach the protocol. Synthesize trajectories first.")

    import torch
    print(f"torch {torch.__version__} cuda={torch.cuda.is_available()} devs={torch.cuda.device_count()}")
    if not torch.cuda.is_available() and not args.dry_run:
        sys.exit("no CUDA device visible - export CUDA_VISIBLE_DEVICES first")

    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    # Qwen4 is hybrid: 30 of 40 layers are linear attention (Gated DeltaNet), 10 are GQA.
    # Target every projection family so both layer types get trained - a q/k/v-only adapter
    # would leave 75% of the model untouched.
    targets = ["q_proj", "k_proj", "v_proj", "o_proj",
               "gate_proj", "up_proj", "down_proj",
               "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z", "out_proj", "conv1d"]
    cfg = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
                     bias="none", task_type="CAUSAL_LM", target_modules=targets)

    if args.dry_run:
        print("dry run ok - data readable, targets:", ",".join(targets))
        return

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, trust_remote_code=True, torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16),
        device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    ds = load_dataset("json", data_files=args.data, split="train")

    def render(row):
        return {"text": tok.apply_chat_template(row["messages"], tokenize=False,
                                                add_generation_prompt=False)}

    ds = ds.map(render, remove_columns=ds.column_names)
    sft = SFTConfig(output_dir=args.out, num_train_epochs=args.epochs, max_length=args.max_len,
                    per_device_train_batch_size=1, gradient_accumulation_steps=8,
                    learning_rate=args.lr, bf16=True, logging_steps=1, save_strategy="epoch",
                    gradient_checkpointing=True, report_to=[])
    trainer = SFTTrainer(model=model, args=sft, train_dataset=ds)
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"adapter saved -> {args.out}")
    print("next: convert for llama.cpp with -md, or merge + serve on the vLLM lane")


if __name__ == "__main__":
    main()

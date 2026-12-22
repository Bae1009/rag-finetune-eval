"""LoRA fine-tuning with TRL's SFTTrainer.

    python -m rft.train_lora --config configs/qwen3-8b-lora.json

Steps
  1. refuse to start if the leakage check finds train/eval overlap
  2. turn each example into chat messages with `target_answer` as the assistant turn
  3. train LoRA on all linear layers (loss on the assistant turn only)
  4. merge the adapter into the base weights so any server (vLLM, or a non-GPU
     accelerator stack that cannot load adapters) can serve it as a plain model
"""
from __future__ import annotations

import argparse
import json
import sys

from .evaluate import load_jsonl
from .format import build_messages, target_answer
from .leakage import find_leaks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config, encoding="utf-8"))

    train, evals = load_jsonl(cfg["train_file"]), load_jsonl(cfg["eval_file"])
    leaks = find_leaks(train, evals, cfg.get("leak_threshold", 0.8))
    if leaks:
        print(f"blocked: {len(leaks)} eval questions overlap with training data", file=sys.stderr)
        for l in leaks[:10]:
            print("  ", l, file=sys.stderr)
        sys.exit(1)

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    rows = [{"messages": build_messages(ex["question"], ex["docs"], target_answer(ex))} for ex in train]
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], torch_dtype=torch.bfloat16, device_map="auto")

    lora = LoraConfig(r=cfg.get("r", 16), lora_alpha=cfg.get("alpha", 32), lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    args = SFTConfig(
        output_dir=cfg["output_dir"], num_train_epochs=cfg.get("epochs", 3),
        per_device_train_batch_size=cfg.get("batch_size", 2), gradient_accumulation_steps=cfg.get("grad_accum", 8),
        learning_rate=cfg.get("lr", 1e-4), lr_scheduler_type="cosine", warmup_ratio=0.05,
        bf16=True, logging_steps=10, save_strategy="epoch", report_to=[],
        assistant_only_loss=True, max_length=cfg.get("max_len", 4096),
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(rows),
                         processing_class=tok, peft_config=lora)
    trainer.train()

    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(cfg["output_dir"] + "/merged", safe_serialization=True)
    tok.save_pretrained(cfg["output_dir"] + "/merged")
    print("saved merged model to", cfg["output_dir"] + "/merged")


if __name__ == "__main__":
    main()

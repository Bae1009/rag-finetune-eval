"""Train/eval leakage check.

If evaluation questions (or near-copies) are in the training set, a fine-tuned
model looks great for the wrong reason. Before every run we check:
  - exact duplicates after normalisation
  - near duplicates by character n-gram Jaccard similarity (Korean-friendly,
    no tokenizer needed)
The run is blocked if anything crosses the threshold.
"""
from __future__ import annotations

import re
import unicodedata


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\s\W_]+", "", text)


def ngrams(text: str, n: int = 3) -> set[str]:
    t = normalize(text)
    return {t[i:i + n] for i in range(max(len(t) - n + 1, 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def find_leaks(train: list[dict], evals: list[dict], threshold: float = 0.8, n: int = 3) -> list[dict]:
    train_grams = [(t["id"], ngrams(t["question"], n), normalize(t["question"])) for t in train]
    leaks = []
    for e in evals:
        eg, en = ngrams(e["question"], n), normalize(e["question"])
        for tid, tg, tn in train_grams:
            sim = 1.0 if en == tn else jaccard(eg, tg)
            if sim >= threshold:
                leaks.append({"eval_id": e["id"], "train_id": tid, "similarity": round(sim, 3)})
    return leaks

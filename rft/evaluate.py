"""Run an eval set against any OpenAI-compatible endpoint (base model or the
merged LoRA model served by vLLM) and grade it.

    python -m rft.evaluate --data data/sample/eval.jsonl --base-url http://localhost:8000/v1 \
        --model my-merged-lora --out results/lora.json

`--outputs file.jsonl` grades saved outputs instead of calling a server.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .format import build_messages
from .metrics import grade, summarize, to_rows


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def generate(examples: list[dict], base_url: str, model: str, api_key: str) -> dict[str, str]:
    import httpx
    outs = {}
    with httpx.Client(timeout=300) as c:
        for ex in examples:
            r = c.post(f"{base_url.rstrip('/')}/chat/completions",
                       headers={"Authorization": f"Bearer {api_key}"},
                       json={"model": model, "messages": build_messages(ex["question"], ex["docs"]),
                             "temperature": 0.0, "max_tokens": 512})
            r.raise_for_status()
            outs[ex["id"]] = r.json()["choices"][0]["message"]["content"]
    return outs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--outputs", help="jsonl of {id, output} to grade offline")
    ap.add_argument("--out", default="results/eval.json")
    a = ap.parse_args()

    examples = load_jsonl(a.data)
    if a.outputs:
        outs = {r["id"]: r["output"] for r in load_jsonl(a.outputs)}
    else:
        outs = generate(examples, a.base_url, a.model, a.api_key)
    grades = [grade(ex, outs.get(ex["id"], "")) for ex in examples]
    summary = summarize(grades)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": to_rows(grades), "outputs": outs},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
